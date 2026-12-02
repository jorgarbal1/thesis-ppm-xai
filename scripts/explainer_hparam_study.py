"""Explainer hyperparameter study: for every dataset x task x architecture, explains fixed batches of real test prefixes
(one batch per representative length: short, medium, long) with each explainer over a grid of its sampling
hyperparameter and several seeds, and records seed stability, completeness and time, prefix by prefix.

Resumable: the unit of work is (dataset, task, architecture, explainer, value, length) with all its seeds; a unit whose
CSV already exists is skipped. Units can be split across processes with the filters below (each one writes its own files).

Outputs, under experiments/hparam_study/runs/<dataset>/<task>/:
    prefixes.json                                   the sampled test rows per length (reused on every run)
    <arch>/<explainer>/<param>_<value>_L<length>.csv  per-prefix metrics and context (written last: the "done" marker)
    <arch>/<explainer>/<param>_<value>_L<length>.npz  raw units (n_seeds, batch, n_units), completeness, batch times
scripts/summarize_hparam_study.py aggregates them and picks the parameters.

A unit that fails (e.g. out of memory) is logged with its traceback and skipped; rerunning retries only those. The exit
code is 1 if any unit failed. Never run two processes on the same dataset/task/architecture/explainer (they would
clash on the temporary files): split by --datasets, or by --archs / --explainers.

Usage:
    python scripts/explainer_hparam_study.py [--datasets bpic12_a ...] [--tasks next_activity ...]
        [--archs lstm ...] [--explainers ig eg shap lime] [--threads N] [--study-dir DIR] [--plan]
"""
import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from keras.models import load_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_full_sweep import DATASETS, EXPERIMENTS_ROOT, PROCESSED_ROOT, REPO  # also puts the repo on sys.path

from preprocessing import loader
from preprocessing.processor import Task
from models import lstm as lstm_model
from models import transformer as transformer_model
from explainability.utils import (build_central_baseline, build_column_blocks, build_length_pools,
                                  build_units_layout, explained_classes, explained_model, output_scale)
from explainability.ig_explainer import explain_ig
from explainability.eg_explainer import explain_eg
from explainability.shap_kernel_explainer import explain_shap
from explainability.lime_explainer import explain_lime

STUDY_DIR = os.path.join(REPO, "experiments", "hparam_study")

BATCH = 50                                                  # real test prefixes of the same length per batch
LENGTH_QUANTILES = {"short": 0.25, "medium": 0.50, "long": 0.90}
MIN_TRAIN_POOL = 20                                         # EG / LIME need same-length train prefixes
SELECTION_SEED = 0
SEEDS = [0, 1, 2]
TOP_K = 5

# explainer -> (hyperparameter name, grid); IG is deterministic and runs once per value
GRIDS = {
    "ig": ("steps", [25, 50, 100, 200, 400]),
    "eg": ("nsamples", [100, 200, 500, 1000, 2000]),
    "shap": ("nsamples", [500, 1000, 2000, 4000, 8000]),
    "lime": ("num_samples", [500, 1000, 2000, 5000]),
}
RANDOM_EXPLAINERS = {"eg", "shap", "lime"}
TASKS = {"next_activity": (Task.NEXT_ACTIVITY, loader.load_next_activity),
         "remaining_time": (Task.REMAINING_TIME, loader.load_remaining_time)}
ARCHS = {"lstm": lstm_model, "transformer": transformer_model}


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush = True)


def memory_gb():
    """Resident memory of this process (Linux), to watch it over long runs."""
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("VmRSS")) / 2**20


def select_batches(d, path):
    """One batch of BATCH real test rows per length stratum (distinct lengths), saved to path and reused from it."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    max_len = d["max_len"]
    test_len = d["test_k"] + 1
    real = test_len <= max_len
    n_test = Counter(test_len[real].tolist())
    n_train = Counter((d["train_k"] + 1).tolist())
    candidates = sorted(L for L, n in n_test.items() if n >= BATCH and n_train.get(L, 0) >= MIN_TRAIN_POOL)
    if not candidates:
        raise ValueError(f"no length with {BATCH} test and {MIN_TRAIN_POOL} train prefixes")
    rng = np.random.default_rng(SELECTION_SEED)
    batches, used = {}, set()
    for stratum, q in LENGTH_QUANTILES.items():
        target = float(np.quantile(test_len[real], q))
        free = [L for L in candidates if L not in used]
        if not free:
            break
        length = min(free, key = lambda L: (abs(L - target), L))
        used.add(length)
        rows = np.sort(rng.choice(np.where(real & (test_len == length))[0], BATCH, replace = False))
        batches[stratum] = {"quantile": q, "target_length": target, "length": int(length),
                            "n_test_at_length": n_test[length], "n_train_at_length": n_train[length],
                            "test_rows": rows.tolist()}
    os.makedirs(os.path.dirname(path), exist_ok = True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(batches, f, indent = 1)
    os.replace(tmp, path)
    return batches


def prefix_context(model, module, task, d, rows, length, central, pools):
    """Per prefix: prediction info and the explained gap to the central baseline (IG, KernelSHAP) and to the pool mean (EG)."""
    embed = module.build_embed_model(model)
    target = explained_model(model, module, task)
    x = d["X_test"][rows]
    out_x = target.predict(embed.predict(x, verbose = 0), verbose = 0)
    out_b = target.predict(central(length)[None, ...], verbose = 0)[0]
    out_pool = target.predict(embed.predict(pools(length), verbose = 0, batch_size = 4096), verbose = 0,
                              batch_size = 4096).mean(axis = 0)
    col = explained_classes(out_x, task)
    f_x = out_x[np.arange(len(rows)), col]
    scale = output_scale(task, d.get("y_minmax"))
    ctx = {"test_row": rows}
    if task == Task.REMAINING_TIME:
        y_min, y_max = d["y_minmax"]
        to_days = lambda v: (np.asarray(v) * (y_max - y_min) + y_min) / 86400.0
        ctx.update(output_unit = "days", y_true = to_days(d["y_test"][rows]), prediction = to_days(f_x))
        ctx["abs_error_days"] = np.abs(ctx["prediction"] - ctx["y_true"])
    else:
        probs = model.predict(x, verbose = 0)
        top2 = np.sort(probs, axis = 1)[:, -2:]
        ctx.update(output_unit = "logit", y_true = d["y_test"][rows].argmax(axis = 1), prediction = col,
                   pred_confidence = top2[:, 1], pred_margin = top2[:, 1] - top2[:, 0])
        ctx["correct"] = (ctx["prediction"] == ctx["y_true"]).astype(int)
    ctx["gap_central"] = (f_x - out_b[col]) * scale
    ctx["gap_background"] = (f_x - out_pool[col]) * scale
    return ctx


def seed_stability(units):
    """units: (n_seeds, n_units) of one prefix -> (mean, max) over ordered seed pairs of ||e_i - e_j|| / ||e_i||."""
    norms = np.linalg.norm(units, axis = 1)
    rel = [np.linalg.norm(units[i] - units[j]) / norms[i]
           for i in range(len(units)) for j in range(len(units)) if i != j and norms[i] > 0]
    return (float(np.mean(rel)), float(np.max(rel))) if rel else (np.nan, np.nan)


def topk_agreement(units, k):
    """units: (n_seeds, n_units) of one prefix -> (mean, min) over seed pairs of the shared fraction of the top-k by |value|."""
    tops = [set(np.argsort(-np.abs(u))[:k].tolist()) for u in units]
    agree = [len(tops[i] & tops[j]) / k for i in range(len(tops)) for j in range(i + 1, len(tops))]
    return (float(np.mean(agree)), float(np.min(agree))) if agree else (np.nan, np.nan)


def run_explainer(explainer, value, seed, model, module, task, x, length, central, pools, cb, d):
    """One explainer call on the whole batch -> (units (B, n_units), completeness_error_pct (B,) or NaN)."""
    fn, ci, cat, ym = d["feature_names"], d["columns_info"], d["categorical_columns"], d.get("y_minmax")
    if explainer == "ig":
        return explain_ig(model, module, task, x, length, central, cb, fn, ci, y_minmax = ym, steps = value)
    if explainer == "eg":
        units, err, _ = explain_eg(model, module, task, x, length, pools, cb, fn, ci, y_minmax = ym,
                                   nsamples = value, seed = seed)
        return units, err
    if explainer == "shap":
        return explain_shap(model, module, task, x, length, central, cb, fn, ci, y_minmax = ym, nsamples = value,
                            seed = seed)
    units = explain_lime(model, module, task, x, length, pools, cat, fn, ci, y_minmax = ym, num_samples = value,
                         seed = seed)
    return units, np.full(len(x), np.nan)


def run_unit(meta, explainer, value, stratum, batch, model, module, task, d, central, pools, cb, ctx, out_base):
    """Runs every seed of one unit of work and writes its npz (raw) and CSV (per-prefix metrics, written last)."""
    length, rows = batch["length"], np.array(batch["test_rows"])
    x = d["X_test"][rows]
    seeds = SEEDS if explainer in RANDOM_EXPLAINERS else [0]
    units, errs, secs = [], [], []
    for seed in seeds:
        t0 = time.perf_counter()
        u, e = run_explainer(explainer, value, seed, model, module, task, x, length, central, pools, cb, d)
        secs.append(time.perf_counter() - t0)
        units.append(np.asarray(u, dtype = np.float32))
        errs.append(np.asarray(e, dtype = np.float64))
    units, errs, secs = np.stack(units), np.stack(errs), np.array(secs)
    unit_names = build_units_layout(d["feature_names"], d["columns_info"])(length)[1]

    tmp = out_base + ".tmp.npz"
    np.savez_compressed(tmp, units = units, completeness_error_pct = errs, seeds = np.array(seeds),
                        batch_seconds = secs, test_rows = rows, unit_names = np.array(unit_names), length = length)
    os.replace(tmp, out_base + ".npz")

    gap = ctx["gap_central"] if explainer in ("ig", "shap") else ctx["gap_background"]
    k = min(TOP_K, units.shape[2])
    records = []
    for b in range(len(rows)):
        stab_mean, stab_max = seed_stability(units[:, b].astype(np.float64)) if len(seeds) > 1 else (np.nan, np.nan)
        agree_mean, agree_min = topk_agreement(units[:, b], k) if len(seeds) > 1 else (np.nan, np.nan)
        err_b = errs[:, b]
        rec = dict(meta, explainer = explainer, param_name = GRIDS[explainer][0], param_value = value,
                   stratum = stratum, length = length, n_units = units.shape[2], n_seeds = len(seeds),
                   stability_rel_mean = stab_mean, stability_rel_max = stab_max, top_k = k,
                   topk_agreement_mean = agree_mean, topk_agreement_min = agree_min,
                   completeness_pct_mean = float(np.nanmean(err_b)) if np.isfinite(err_b).any() else np.nan,
                   completeness_pct_max = float(np.nanmax(err_b)) if np.isfinite(err_b).any() else np.nan,
                   batch_seconds_mean = float(secs.mean()), batch_seconds_std = float(secs.std()),
                   seconds_per_prefix = float(secs.mean() / len(rows)),
                   timestamp = datetime.now().isoformat(timespec = "seconds"))
        rec["completeness_abs_mean"] = rec["completeness_pct_mean"] / 100 * abs(gap[b])
        rec["completeness_abs_max"] = rec["completeness_pct_max"] / 100 * abs(gap[b])
        rec.update({key: (val[b] if isinstance(val, np.ndarray) else val) for key, val in ctx.items()})
        records.append(rec)
    tmp = out_base + ".tmp.csv"
    pd.DataFrame(records).to_csv(tmp, index = False)
    os.replace(tmp, out_base + ".csv")
    return secs


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs = "+", default = list(DATASETS))
    parser.add_argument("--tasks", nargs = "+", default = list(TASKS))
    parser.add_argument("--archs", nargs = "+", default = list(ARCHS))
    parser.add_argument("--explainers", nargs = "+", default = list(GRIDS))
    parser.add_argument("--threads", type = int, default = 0, help = "TensorFlow intra-op threads (0 = all)")
    parser.add_argument("--study-dir", default = STUDY_DIR, help = "results go to <study-dir>/runs")
    parser.add_argument("--plan", action = "store_true", help = "only select the batches and list pending units")
    args = parser.parse_args()
    if args.threads:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)

    failed = []
    for ds in args.datasets:
        for task_name in args.tasks:
            task, load = TASKS[task_name]
            d = pools = model = central = contexts = None   # free the previous dataset before loading the next
            try:
                d = load(os.path.join(PROCESSED_ROOT, f"{ds}_{task_name}", "processed_multi"))
                run_dir = os.path.join(args.study_dir, "runs", ds, task_name)
                batches = select_batches(d, os.path.join(run_dir, "prefixes.json"))
                log(f"{ds}/{task_name}: " + ", ".join(f"{s} L={b['length']}" for s, b in batches.items()))
                pools = build_length_pools(d["X_train"], d["train_k"])
            except Exception:
                log(f"{ds}/{task_name}: DATA FAILED, skipped\n{traceback.format_exc()}")
                failed.append(f"{ds}/{task_name}: data")
                continue

            for arch in args.archs:
                module = ARCHS[arch]
                pending = [(ex, v, s) for ex in args.explainers for v in GRIDS[ex][1] for s in batches
                           if not os.path.exists(os.path.join(run_dir, arch, ex,
                                                              f"{GRIDS[ex][0]}_{v}_L{batches[s]['length']}.csv"))]
                log(f"  {arch}: {len(pending)} units pending")
                if args.plan or not pending:
                    continue
                try:
                    ckpt = os.path.join(EXPERIMENTS_ROOT, f"{ds}_{task_name}", f"{task_name}_{arch}", "model",
                                        f"best_model_{task_name}.keras")
                    model = load_model(ckpt)
                    cb = build_column_blocks(module, d["categorical_columns"], d["numerical_columns"], d["vocab_sizes"],
                                             d["feature_names"])
                    central = build_central_baseline(model, module, d["X_train"], d["train_k"], d["max_len"], cb,
                                                     d["categorical_columns"], d["columns_info"])
                    contexts = {s: prefix_context(model, module, task, d, np.array(b["test_rows"]), b["length"], central,
                                                  pools) for s, b in batches.items()}
                except Exception:
                    log(f"  {arch}: SETUP FAILED, skipped\n{traceback.format_exc()}")
                    failed.append(f"{ds}/{task_name}/{arch}: setup")
                    continue
                meta = dict(dataset = ds, task = task_name, architecture = arch)
                for ex, value, stratum in pending:
                    out_dir = os.path.join(run_dir, arch, ex)
                    os.makedirs(out_dir, exist_ok = True)
                    length = batches[stratum]["length"]
                    out_base = os.path.join(out_dir, f"{GRIDS[ex][0]}_{value}_L{length}")
                    try:
                        secs = run_unit(meta, ex, value, stratum, batches[stratum], model, module, task, d, central,
                                        pools, cb, contexts[stratum], out_base)
                    except Exception:
                        log(f"    {arch} {ex} {GRIDS[ex][0]}={value} {stratum} L={length}: FAILED, skipped\n"
                            f"{traceback.format_exc()}")
                        failed.append(f"{ds}/{task_name}/{arch}/{ex}/{GRIDS[ex][0]}_{value}_L{length}")
                        continue
                    log(f"    {arch} {ex} {GRIDS[ex][0]}={value} {stratum} L={length}: "
                        f"{secs.mean():.1f} s/batch x {len(secs)} seeds | memory {memory_gb():.1f} GB")
    if failed:
        log(f"done with {len(failed)} failed units (rerun the same command to retry them):\n  " + "\n  ".join(failed))
        sys.exit(1)
    log("done")


if __name__ == "__main__":
    main()
