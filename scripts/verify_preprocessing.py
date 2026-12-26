"""Checks that the processed datasets are what preprocessing/processor_v2.py produces from the raw CSVs in data/.

Each dataset x task is processed again into a temporary folder and compared with processed_datasets/<sweep>/<dataset>_<task>/:
the train and test CSVs byte by byte, metadata.json and preprocessing_report.json as JSON, and the arrays that
preprocessing/loader_v2.py builds from them (X_train, y_train, X_test, y_test) by hash. Nothing of the repository is written.

Reads data/ (scripts/fetch_artifacts.py --items raw) and processed_datasets/<sweep>/ (--items processed). Processing BPIC17 takes
a few minutes; the other datasets, seconds.

Usage:
    python scripts/verify_preprocessing.py                                        # 6 datasets x 2 tasks
    python scripts/verify_preprocessing.py --datasets bpic12_a
    python scripts/verify_preprocessing.py --datasets bpic20_rfp --tasks next_activity --no-loader

Exit status 0 when everything is identical, 1 otherwise (including missing files).
"""
import argparse
import contextlib
import filecmp
import gc
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from preprocessing.processor_v2 import MultiLogsDataProcessor
from preprocessing.task import Task
from preprocessing import loader_v2 as loader


def load_training_module():
    """scripts/train_full_sweep_v2.py holds the configuration of each dataset; importing it does not train anything."""
    spec = importlib.util.spec_from_file_location("train_full_sweep_v2", os.path.join(REPO, "scripts", "train_full_sweep_v2.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def input_csv(train, cfg, work_dir):
    """The log the dataset is processed from: the filtered CSV, or the raw one filtered into work_dir (as the training script does)."""
    filtered = os.path.join(train.DATA_DIR, cfg["filtered"])
    if os.path.exists(filtered):
        return filtered
    if "raw" in cfg and os.path.exists(os.path.join(train.DATA_DIR, cfg["raw"])):
        df = pd.read_csv(os.path.join(train.DATA_DIR, cfg["raw"]), low_memory = False)
        path = os.path.join(work_dir, cfg["filtered"])
        df[df[cfg["filter_col"]] == cfg["filter_val"]].copy().to_csv(path, index = False)
        return path
    return None


def array_hashes(directory, task):
    with contextlib.redirect_stdout(io.StringIO()):  # the loader prints notes about unseen values
        data = loader.load_next_activity(directory) if task == Task.NEXT_ACTIVITY else loader.load_remaining_time(directory)
    hashes = {k: hashlib.sha256(np.ascontiguousarray(data[k])).hexdigest() for k in ["X_train", "y_train", "X_test", "y_test"]}
    shapes = {k: data[k].shape for k in hashes}
    del data
    gc.collect()
    return hashes, shapes


def compare_folders(reference_dir, new_dir):
    problems = []
    for name in sorted(os.listdir(reference_dir)):
        reference, new = os.path.join(reference_dir, name), os.path.join(new_dir, name)
        if not os.path.exists(new):
            problems.append(f"{name} was not produced")
        elif name.endswith(".json"):
            with open(reference) as f1, open(new) as f2:
                if json.load(f1) != json.load(f2):
                    problems.append(f"{name} differs")
        elif not filecmp.cmp(reference, new, shallow = False):
            problems.append(f"{name} differs")
    extra = sorted(set(os.listdir(new_dir)) - set(os.listdir(reference_dir)))
    if extra:
        problems.append(f"extra files produced: {extra}")
    return problems


def main():
    parser = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs = "+", help = "default: all (bpic12_complete, bpic12_a, bpic12_wc, bpic17_complete, bpic20_rfp, bpic20_permit)")
    parser.add_argument("--tasks", nargs = "+", choices = [t.value for t in Task], help = "default: both")
    parser.add_argument("--sweep", default = "full", help = "folder name under processed_datasets/")
    parser.add_argument("--workers", type = int, default = 4, help = "processes used by the processor (as in the training script)")
    parser.add_argument("--no-loader", action = "store_true", help = "skip the comparison of the loader arrays (compares the files only)")
    parser.add_argument("--keep", action = "store_true", help = "keep the temporary folder with the reprocessed files")
    args = parser.parse_args()

    train = load_training_module()
    datasets = args.datasets or list(train.DATASETS)
    unknown = [d for d in datasets if d not in train.DATASETS]
    if unknown:
        parser.error(f"unknown dataset(s) {unknown}; choose from {list(train.DATASETS)}")
    tasks = [Task(t) for t in (args.tasks or [t.value for t in Task])]

    processed_root = os.path.join(REPO, "processed_datasets", args.sweep)
    work_dir = tempfile.mkdtemp(prefix = "verify_preprocessing_")
    n_ok, n_bad, missing = 0, 0, set()
    try:
        for dataset in datasets:
            cfg = train.DATASETS[dataset]
            source = input_csv(train, cfg, work_dir)
            for task in tasks:
                name = f"{dataset}_{task.value}"
                reference_dir = os.path.join(processed_root, name)
                lacks_processed = not train.processed_dir_ready(reference_dir, task)
                if source is None:
                    missing.add(("raw", dataset))
                if lacks_processed:
                    missing.add(("processed", dataset))
                if source is None or lacks_processed:
                    print(f"--  {name}: files missing, skipped")
                    continue

                t0 = time.time()
                with contextlib.redirect_stdout(io.StringIO()):  # the processor prints its report
                    MultiLogsDataProcessor(
                        name = name, filepath = source, core_columns = train.CORE_COLUMNS,
                        extra_cat_columns = cfg["extra_cat"], extra_num_columns = cfg["extra_num"],
                        case_cat_columns = cfg["case_cat"], case_num_columns = cfg["case_num"],
                        dir_path = work_dir, pool = args.workers,
                    ).process_logs(task = task, end_month = cfg["end_month"], max_days = cfg["max_days"])
                new_dir = os.path.join(work_dir, name)

                problems = compare_folders(reference_dir, new_dir)
                shape_note = ""
                if not args.no_loader:
                    reference_hashes, shapes = array_hashes(reference_dir, task)
                    new_hashes, _ = array_hashes(new_dir, task)
                    problems += [f"loader {k} differs" for k in reference_hashes if reference_hashes[k] != new_hashes[k]]
                    shape_note = f"X_train={shapes['X_train']} X_test={shapes['X_test']} "
                ok = not problems
                n_ok += ok
                n_bad += not ok
                print(f"{'OK ' if ok else 'BAD'} {name:34s} {shape_note}{'' if ok else problems} ({time.time() - t0:.0f}s)", flush = True)
                if not args.keep:
                    shutil.rmtree(os.path.join(work_dir, name), ignore_errors = True)
    finally:
        if args.keep:
            print(f"\nReprocessed files kept in {work_dir}")
        else:
            shutil.rmtree(work_dir, ignore_errors = True)

    if missing:
        for item, label in (("raw", "raw CSVs in data/"), ("processed", "processed datasets")):
            wanted = sorted({d for kind, d in missing if kind == item})
            if wanted:
                print(f"\nMissing {label} for {', '.join(wanted)}.")
        names = sorted({d for _, d in missing})
        print(f"Download them with:\n    python scripts/fetch_artifacts.py --items raw processed --datasets {' '.join(names)}")
    print(f"\nResult: {n_ok} identical, {n_bad} different, {len(missing)} missing group(s).")
    return 0 if n_ok > 0 and n_bad == 0 and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
