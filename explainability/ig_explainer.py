import numpy as np
from alibi.explainers import IntegratedGradients

from explainability.utils import check_length, explained_classes, explained_model, output_scale, to_units
from preprocessing.processor import Task


def explain_ig(model, model_module, task, prefix, length, baseline_builder, column_blocks, feature_names,
               columns_info, class_idx = None, y_minmax = None, steps = 100, method = "gausslegendre"):
    """Integrated Gradients of the regression output (in days) or of the classification logit.
    prefix: (max_len, F) or a (B, max_len, F) batch of the same length. baseline_builder: function
    length -> (max_len, E) baseline (utils.build_central_baseline). class_idx: fixed class, or None for each row's
    predicted class.
    Returns (units, completeness_error_pct), units in build_units_layout order."""
    batched = prefix.ndim == 3
    prefix_batch = prefix if batched else prefix[None, ...]
    nb_samples = prefix_batch.shape[0]
    max_len = prefix_batch.shape[1]
    check_length(length, max_len)
    start = max_len - length

    z_x = model_module.build_embed_model(model).predict(prefix_batch, verbose = 0)
    z_b = baseline_builder(length)

    target_model = explained_model(model, model_module, task)
    out_x = target_model.predict(z_x, verbose = 0)
    out_b = target_model.predict(z_b[None, ...], verbose = 0)[0]
    classes = explained_classes(out_x, task, class_idx)
    gap = out_x[np.arange(nb_samples), classes] - out_b[classes]

    explainer = IntegratedGradients(target_model, n_steps = steps, method = method, internal_batch_size = 500)
    target = None if task == Task.REMAINING_TIME else classes      # alibi: no target for a single-output model
    explanation = explainer.explain(z_x, baselines = np.broadcast_to(z_b, z_x.shape), target = target)
    attrs_raw = explanation.data["attributions"]
    ig = np.asarray(attrs_raw[0] if isinstance(attrs_raw, list) else attrs_raw)

    sum_ig = ig.sum(axis = (1, 2))
    abs_err = np.abs(gap - sum_ig)
    with np.errstate(divide = "ignore", invalid = "ignore"):
        completeness_error_pct = np.where(gap != 0, abs_err / np.abs(gap) * 100, np.nan)

    matrix = np.stack([ig[:, start:, column_blocks[fname]].sum(axis = -1) for fname in feature_names], axis = -1)
    units = to_units(matrix, feature_names, columns_info) * output_scale(task, y_minmax)

    if not batched:
        return units[0], float(completeness_error_pct[0])
    return units, completeness_error_pct
