"""Summarizes scripts/explainer_hparam_study.py: concatenates every per-prefix CSV, aggregates by length stratum and
in total, and picks, for each dataset x task x architecture x explainer, the cheapest value that meets the thresholds
below in every stratum (or the largest value tried, flagged, if none does).

Outputs (experiments/hparam_study/): per_prefix.csv, summary.csv, chosen_params.json

Usage:
    python scripts/summarize_hparam_study.py [--study-dir DIR]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY_DIR = os.path.join(REPO, "experiments", "hparam_study")

# provisional thresholds: review them once the results are in
STABILITY_P90_MAX = 0.05          # p90 over prefixes of the mean relative seed-to-seed difference
COMPLETENESS_P90_MAX_PCT = 5.0    # p90 over prefixes of the completeness error (%), where |gap| >= the floor
GAP_FLOOR_FRAC = 0.05             # relative completeness only where |gap| >= this fraction of the median |gap|

RANDOM_EXPLAINERS = {"eg", "shap", "lime"}
COMPLETENESS_EXPLAINERS = {"ig", "eg"}   # KernelSHAP enforces it by construction; LIME has none
KEYS = ["dataset", "task", "architecture", "explainer"]


def p90(s):
    return s.quantile(0.9)


def load_per_prefix(study_dir):
    files = [f for f in glob.glob(os.path.join(study_dir, "runs", "**", "*.csv"), recursive = True)
             if not f.endswith(".tmp.csv")]
    if not files:
        raise SystemExit(f"no results under {study_dir}/runs")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index = True)
    # relative completeness only where the explained gap is not negligible for that combination
    df["gap_explained"] = np.where(df["explainer"].isin(["ig", "shap"]), df["gap_central"], df["gap_background"])
    floor = df.groupby(KEYS + ["param_value"])["gap_explained"].transform(lambda g: GAP_FLOOR_FRAC * g.abs().median())
    df["completeness_pct_filtered"] = df["completeness_pct_mean"].where(df["gap_explained"].abs() >= floor)
    return df


def summarize(df):
    agg = dict(n_prefixes = ("test_row", "size"), length = ("length", "first"), n_units = ("n_units", "first"),
               stability_median = ("stability_rel_mean", "median"), stability_p90 = ("stability_rel_mean", p90),
               topk_agreement_median = ("topk_agreement_mean", "median"),
               completeness_pct_median = ("completeness_pct_filtered", "median"),
               completeness_pct_p90 = ("completeness_pct_filtered", p90),
               completeness_abs_median = ("completeness_abs_mean", "median"),
               completeness_abs_p90 = ("completeness_abs_mean", p90),
               batch_seconds = ("batch_seconds_mean", "mean"), seconds_per_prefix = ("seconds_per_prefix", "mean"))
    by_length = df.groupby(KEYS + ["param_name", "param_value", "stratum"]).agg(**agg).reset_index()
    total = df.assign(stratum = "all").groupby(KEYS + ["param_name", "param_value", "stratum"]).agg(**agg).reset_index()
    total["length"] = np.nan
    total["n_units"] = np.nan
    # total time = one batch of every stratum
    per_stratum = df.groupby(KEYS + ["param_value", "stratum"], as_index = False)["batch_seconds_mean"].first()
    summed = per_stratum.groupby(KEYS + ["param_value"], as_index = False)["batch_seconds_mean"].sum()
    total = total.drop(columns = "batch_seconds").merge(summed.rename(columns = {"batch_seconds_mean": "batch_seconds"}),
                                                        on = KEYS + ["param_value"])
    return pd.concat([by_length, total], ignore_index = True).sort_values(KEYS + ["param_value", "stratum"])


def meets(rows, explainer):
    ok = np.ones(len(rows), dtype = bool)
    if explainer in RANDOM_EXPLAINERS:
        ok &= (rows["stability_p90"] <= STABILITY_P90_MAX).to_numpy()
    if explainer in COMPLETENESS_EXPLAINERS:
        ok &= (rows["completeness_pct_p90"].fillna(0) <= COMPLETENESS_P90_MAX_PCT).to_numpy()
    return bool(ok.all())


def number(x):
    return None if pd.isna(x) else float(x)   # NaN is not valid JSON


def choose(summary):
    chosen = {}
    strata = summary[summary["stratum"] != "all"]
    for (ds, task, arch, ex), g in strata.groupby(KEYS):
        n_strata = g.groupby("param_value").size()
        values = sorted(n_strata[n_strata == n_strata.max()].index)   # only values already run on every stratum
        pick, status = values[-1], "thresholds not met: largest value tried"
        for v in values:
            if meets(g[g["param_value"] == v], ex):
                pick, status = v, "met"
                break
        rows = g[g["param_value"] == pick]
        chosen.setdefault(ds, {}).setdefault(task, {}).setdefault(arch, {})[ex] = {
            "param": rows["param_name"].iloc[0], "value": int(pick), "status": status,
            "batch_seconds_by_stratum": {r.stratum: round(float(r.batch_seconds), 2) for r in rows.itertuples()},
            "stability_p90_by_stratum": {r.stratum: number(r.stability_p90) for r in rows.itertuples()},
            "completeness_pct_p90_by_stratum": {r.stratum: number(r.completeness_pct_p90) for r in rows.itertuples()},
        }
    return chosen


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study-dir", default = STUDY_DIR, help = "reads <study-dir>/runs, writes the outputs there")
    study_dir = parser.parse_args().study_dir
    df = load_per_prefix(study_dir)
    summary = summarize(df)
    chosen = choose(summary)
    df.to_csv(os.path.join(study_dir, "per_prefix.csv"), index = False)
    summary.to_csv(os.path.join(study_dir, "summary.csv"), index = False)
    with open(os.path.join(study_dir, "chosen_params.json"), "w") as f:
        json.dump({"thresholds": {"stability_p90_max": STABILITY_P90_MAX,
                                  "completeness_p90_max_pct": COMPLETENESS_P90_MAX_PCT,
                                  "gap_floor_frac": GAP_FLOOR_FRAC},
                   "params": chosen}, f, indent = 1)
    print(f"{len(df)} per-prefix rows -> per_prefix.csv, summary.csv, chosen_params.json in {study_dir}")


if __name__ == "__main__":
    main()
