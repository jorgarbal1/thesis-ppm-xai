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

### Data

Raw event logs are not included in this repository. Download the BPI Challenge logs from [4TU.ResearchData](https://data.4tu.nl/) and place the CSVs under `data/`:
- BPIC12 (complete, A, W complete)
- BPIC17 (complete)
- BPIC20 (Request for Payment, Permit log)

### Running the full pipeline

Preprocessing, training and test evaluation (overall and by prefix length) for all dataset x task x architecture combinations are run with a single resumable script:

```bash
python scripts/train_full_sweep.py
```

This writes processed datasets to `processed_datasets/full_sweep/`, trained model checkpoints and metrics to `experiments/full_sweep/`. Re-running the script skips any dataset, model or result already produced.

### Data structure

```
data/                                   
processed_datasets/full_sweep/<name>/processed_multi/
    metadata.json
    <task>_train.csv
    <task>_test.csv
experiments/full_sweep/
    results.csv                         
    results_by_length.csv               
    <name>/<task>_<architecture>/model/best_model_<task>.keras
```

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
