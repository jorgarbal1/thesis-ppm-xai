# thesis-ppm-xai

Comparison of explanation sensitivity (LSTM and Transformer models) for predictive process monitoring (PPM) on next-activity and remaining-time prediction, using five explainers: Integrated Gradients, Expected Gradients, Gradient Saliency, KernelSHAP and LIME.

## Setup

**Prerequisites:** Python 3.12, a virtual/conda environment.

**Installation:**
```bash
conda create -n tfm-ppm python=3.12
conda activate tfm-ppm
pip install -r requirements.txt
```

## Usage

### Data and trained models (Figshare)

The event logs, the processed datasets and the trained models are not stored in Git. They are published on Figshare as three items, and `scripts/fetch_artifacts.py` downloads them and puts them where the code reads them (it checks the size and md5 of every file and skips what is already in place):

| Item | Content | Goes to |
|---|---|---|
| Raw event logs | CSV conversions of BPIC 2012, 2017 and 2020 | `data/` |
| Processed datasets | output of `preprocessing/processor_v2.py` for 6 logs x 2 tasks | `processed_datasets/full/` |
| Trained models | LSTM and Transformer checkpoints, 6 logs x 2 tasks | `trained_models/full/` |

DOIs:

- Raw event logs: [10.6084/m9.figshare.35483941](https://doi.org/10.6084/m9.figshare.35483941)
- Processed datasets: [10.6084/m9.figshare.35484118](https://doi.org/10.6084/m9.figshare.35484118)
- Trained models: [10.6084/m9.figshare.35484133](https://doi.org/10.6084/m9.figshare.35484133)

```bash
python scripts/fetch_artifacts.py                                          # everything (about 550 MB)
python scripts/fetch_artifacts.py --items processed models --datasets bpic12_a   # only BPIC12 A (small)
python scripts/fetch_artifacts.py --dry-run                                # lists what would be downloaded
```

Datasets: `bpic12_complete`, `bpic12_a`, `bpic12_wc`, `bpic17_complete`, `bpic20_rfp`, `bpic20_permit`. Tasks: `next_activity`, `remaining_time` (`--tasks` filters them).

### Checking the published data

Two scripts check that what is downloaded is what the code produces. Both accept `--datasets` and `--tasks`, print one line per check and exit with status 0 only if everything matches.

```bash
# the trained models reproduce the metrics of trained_models/full/results.csv (overall and for every prefix length)
python scripts/fetch_artifacts.py --items processed models --datasets bpic12_a
python scripts/evaluate_checkpoints.py --datasets bpic12_a

# processing the raw logs again gives exactly the published processed datasets
python scripts/fetch_artifacts.py --items raw processed --datasets bpic12_a
python scripts/verify_preprocessing.py --datasets bpic12_a
```

Without `--datasets` they check the 24 checkpoints and the 12 processed datasets (BPIC17 takes a few minutes to process). If something is missing, the scripts print the `fetch_artifacts.py` command that downloads it. The evaluation compares with a tolerance of `1e-5` (`--tol`), because a different CPU or TensorFlow build can change the last decimals.

`results.csv` also records the best epoch of each model. A few Transformer models for remaining time reach their best validation loss in the first epochs (`best_epoch` of 1 to 5): the predictors are the object explained in this work, and tuning them was not its goal.

### Running the full pipeline

Preprocessing, training and test evaluation (overall and by prefix length) for all dataset x task x architecture combinations run with a single resumable script. It needs the raw logs in `data/` (`python scripts/fetch_artifacts.py --items raw`):

```bash
python scripts/train_full_sweep_v2.py
```

This writes the processed datasets to `processed_datasets/full/` and the checkpoints and metrics to `trained_models/full/`. Re-running it skips any dataset, model or result already produced, so with the downloaded models it trains nothing; to train again, move `trained_models/full/` away first.

### Data structure

```
data/                                      raw logs (bpic2012*.csv, bpic2017*.csv, bpic20_*.csv)
processed_datasets/full/<dataset>_<task>/
    <task>_train.csv
    <task>_test.csv
    metadata.json
    preprocessing_report.json
trained_models/full/
    results.csv
    results_by_length.csv
    <dataset>_<task>/lstm.keras
    <dataset>_<task>/transformer.keras
```

### Origin and terms of use of the data

The logs are the BPI Challenge event logs by Boudewijn van Dongen (Eindhoven University of Technology). The Figshare items contain data derived from these logs and are published under CC BY 4.0 (Figshare does not offer a non-commercial licence). The terms of the original logs, listed below, still apply to the derived data: please keep the acknowledgement of the original authors and cite the original datasets:

- BPI Challenge 2012: https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f
- BPI Challenge 2017: https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b
- BPI Challenge 2020, Request For Payment: https://doi.org/10.4121/uuid:895b26fb-6f25-46eb-9e48-0dca26fcd030
- BPI Challenge 2020, Travel Permit Data: https://doi.org/10.4121/uuid:ea03d361-a7cd-4f5e-83d8-5fbdf0362550

BPIC 2012 and 2017 are under the 4TU General Terms of Use, BPIC 2020 under CC BY-NC 4.0.

### Explainability

Each explainer in `explainability/` takes a trained model plus a prefix (or a batch of prefixes of the same length) and returns a flat vector of attribution units: one per (event variable, position), then one per case variable (`utils.build_units_layout`; `utils.units_to_tables` turns it into an events table plus a case series). The shared references are built once: `utils.build_central_baseline` (IG, KernelSHAP) and `utils.build_length_pools` (EG, LIME).

**Integrated Gradients** (`ig_explainer.py`):
```python
from explainability.ig_explainer import explain_ig
explain_ig(model, model_module, task, prefix, length, baseline_builder, column_blocks, feature_names, columns_info)
```

**Expected Gradients** (`eg_explainer.py`, via `shap.GradientExplainer`):
```python
from explainability.eg_explainer import explain_eg
explain_eg(model, model_module, task, prefix, length, background_builder, column_blocks, feature_names, columns_info)
```

**Gradient Saliency** (`gradient_saliency_explainer.py`):
```python
from explainability.gradient_saliency_explainer import explain_gradient_saliency
explain_gradient_saliency(model, model_module, task, prefix, length, column_blocks, feature_names, columns_info)
```

**KernelSHAP** (`shap_kernel_explainer.py`):
```python
from explainability.shap_kernel_explainer import explain_shap
explain_shap(model, model_module, task, prefix, length, baseline_builder, column_blocks, feature_names, columns_info)
```

**LIME** (`lime_explainer.py`):
```python
from explainability.lime_explainer import explain_lime
explain_lime(model, model_module, task, prefix, length, background_builder, categorical_columns, feature_names,
             columns_info)
```

### Explainer hyperparameter study

Picks the sampling hyperparameter of each explainer (IG `steps`, EG and KernelSHAP `nsamples`, LIME `num_samples`) per dataset x task x architecture, trading run time against completeness and seed-to-seed stability. Each dataset x task gets three batches of 50 real test prefixes of the same length (short, medium, long); every explainer explains them over a grid of values and 3 seeds (IG once: it is deterministic). Resumable, and splittable across processes with `--datasets/--tasks/--archs/--explainers`:

```bash
python scripts/explainer_hparam_study.py --plan    # selects the batches and lists the pending work only
python scripts/explainer_hparam_study.py
python scripts/summarize_hparam_study.py           # per_prefix.csv, summary.csv, chosen_params.json
```

Per-prefix metrics and raw attributions are written under `experiments/hparam_study/runs/<dataset>/<task>/<architecture>/<explainer>/`.

`--study-dir DIR` (in both scripts) moves the results to `DIR/runs` (default `experiments/hparam_study`). A unit that fails is logged and skipped, and rerunning the same command retries only those.

To use all cores, run `scripts/launch_hparam_study.sh`: it starts 4 processes (4 TensorFlow threads each, ~7 GB of memory each) over disjoint datasets, with one log per process in `experiments/hparam_study/logs/`. Never run two processes on the same dataset/task/architecture/explainer: they would clash on the temporary files.

### Sensitivity evaluation

`sensitivity_evaluation/` aims to compute explanation-stability metrics (Relative Input/Output Stability, Feature Agreement, Rank Agreement) over perturbed prefixes.
