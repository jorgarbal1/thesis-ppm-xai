"""Evaluates the trained checkpoints on the test split of their processed datasets and compares the metrics with the
reference results of the repository (trained_models/<sweep>/results.csv and results_by_length.csv): accuracy for next_activity,
mean absolute error in days for remaining_time, overall and for every prefix length (with its number of test prefixes).

Reads processed_datasets/<sweep>/<dataset>_<task>/ and trained_models/<sweep>/<dataset>_<task>/{lstm,transformer}.keras,
the folders that train_full_sweep_v2.py writes and scripts/fetch_artifacts.py downloads. Nothing is trained or written.

Usage:
    python scripts/evaluate_checkpoints.py                                         # 6 datasets x 2 tasks x 2 architectures
    python scripts/evaluate_checkpoints.py --datasets bpic12_a --tasks next_activity
    python scripts/evaluate_checkpoints.py --datasets bpic12_a bpic20_rfp --archs lstm --tol 1e-4

Exit status 0 when every checkpoint reproduces its reference metrics, 1 otherwise (including missing files).
"""
import argparse
import contextlib
import csv
import gc
import importlib.util
import io
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from keras.models import load_model

from preprocessing.task import Task
from preprocessing import loader_v2 as loader
from models import lstm, transformer  # noqa: F401  (importing them registers the custom layers needed by load_model)

ARCHITECTURES = ["lstm", "transformer"]


def load_training_module():
    """scripts/train_full_sweep_v2.py has the dataset list and evaluate_by_length; importing it does not train anything."""
    spec = importlib.util.spec_from_file_location("train_full_sweep_v2", os.path.join(REPO, "scripts", "train_full_sweep_v2.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_reference(results_dir):
    """({(dataset, task, arch): metric}, {(dataset, task, arch): {length: (metric, n_test)}})"""
    overall, by_length = {}, {}
    with open(os.path.join(results_dir, "results.csv"), newline = "") as f:
        for r in csv.DictReader(f):
            overall[(r["dataset"], r["task"], r["architecture"])] = float(r["metric_value"])
    with open(os.path.join(results_dir, "results_by_length.csv"), newline = "") as f:
        for r in csv.DictReader(f):
            by_length.setdefault((r["dataset"], r["task"], r["architecture"]), {})[int(r["prefix_length"])] = (
                float(r["metric_value"]), int(r["n_test"]))
    return overall, by_length


def main():
    parser = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs = "+", help = "default: all (bpic12_complete, bpic12_a, bpic12_wc, bpic17_complete, bpic20_rfp, bpic20_permit)")
    parser.add_argument("--tasks", nargs = "+", choices = [t.value for t in Task], help = "default: both")
    parser.add_argument("--archs", nargs = "+", choices = ARCHITECTURES, help = "default: both")
    parser.add_argument("--sweep", default = "full", help = "folder name under processed_datasets/ and trained_models/")
    parser.add_argument("--tol", type = float, default = 1e-5, help = "largest accepted difference with the reference (default 1e-5)")
    args = parser.parse_args()

    train = load_training_module()
    datasets = args.datasets or list(train.DATASETS)
    unknown = [d for d in datasets if d not in train.DATASETS]
    if unknown:
        parser.error(f"unknown dataset(s) {unknown}; choose from {list(train.DATASETS)}")
    tasks = [Task(t) for t in (args.tasks or [t.value for t in Task])]
    archs = args.archs or ARCHITECTURES

    processed_root = os.path.join(REPO, "processed_datasets", args.sweep)
    models_root = os.path.join(REPO, "trained_models", args.sweep)
    try:
        overall_ref, by_length_ref = read_reference(models_root)
    except FileNotFoundError as error:
        sys.exit(f"Reference results not found ({error.filename}). They are versioned with the repository (trained_models/{args.sweep}/).")

    n_ok, n_bad, missing = 0, 0, set()
    for dataset in datasets:
        for task in tasks:
            name = f"{dataset}_{task.value}"
            processed_dir = os.path.join(processed_root, name)
            checkpoints = {a: os.path.join(models_root, name, f"{a}.keras") for a in archs}
            lacks_processed = not train.processed_dir_ready(processed_dir, task)
            lacks_models = any(not os.path.exists(p) for p in checkpoints.values())
            if lacks_processed or lacks_models:
                if lacks_processed:
                    missing.add(("processed", dataset))
                if lacks_models:
                    missing.add(("models", dataset))
                print(f"--  {name}: files missing, skipped")
                continue

            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):  # the loader prints notes about unseen values
                data = loader.load_next_activity(processed_dir) if task == Task.NEXT_ACTIVITY else loader.load_remaining_time(processed_dir)
            for arch, path in checkpoints.items():
                key = (dataset, task.value, arch)
                if key not in overall_ref:
                    print(f"--  {dataset:16s} {task.value:15s} {arch:11s} no reference row in results.csv, skipped")
                    continue
                model = load_model(path)
                metric, value, lengths = train.evaluate_by_length(model, data, task)
                reference = by_length_ref.get(key, {})
                different = [length for length in set(lengths) | set(reference)
                             if length not in lengths or length not in reference
                             or abs(lengths[length][0] - reference[length][0]) > args.tol or lengths[length][1] != reference[length][1]]
                ok = abs(value - overall_ref[key]) <= args.tol and not different
                n_ok += ok
                n_bad += not ok
                print(f"{'OK ' if ok else 'BAD'} {dataset:16s} {task.value:15s} {arch:11s} {metric}: computed={value:.6f} "
                      f"reference={overall_ref[key]:.6f} | prefix lengths: {len(lengths)} compared, {len(different)} different", flush = True)
                del model
                gc.collect()
            del data
            gc.collect()
            print(f"    ({time.time() - t0:.0f}s for {name})", flush = True)

    if missing:
        for item in ("processed", "models"):
            wanted = sorted({d for kind, d in missing if kind == item})
            if wanted:
                print(f"\nMissing {item} for {', '.join(wanted)}.")
        names = sorted({d for _, d in missing})
        print(f"Download them with:\n    python scripts/fetch_artifacts.py --items processed models --datasets {' '.join(names)}")
    print(f"\nResult: {n_ok} checkpoint(s) reproduce the reference, {n_bad} differ, {len(missing)} missing group(s).")
    return 0 if n_ok > 0 and n_bad == 0 and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
