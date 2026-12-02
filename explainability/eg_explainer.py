import numpy as np
import shap

from explainability.utils import check_length, explained_classes, explained_model, output_scale, to_units
from preprocessing.processor import Task


def explain_eg(model, model_module, task, prefix, length, background_builder, column_blocks, feature_names,
               columns_info, class_idx = None, y_minmax = None, nsamples = 200, seed = 0):
    """Expected Gradients of the regression output (in days) or of the classification logit, against the train
    prefixes of the same length. prefix: (max_len, F) or a (B, max_len, F) batch of the same length.
    background_builder: utils.build_length_pools. class_idx: fixed class, or None for each row's predicted class.
    Returns (units, completeness_error_pct, pool_size), units in build_units_layout order."""
    batched = prefix.ndim == 3
    prefix_batch = prefix if batched else prefix[None, ...]
    nb_samples = prefix_batch.shape[0]
    max_len = prefix_batch.shape[1]
    check_length(length, max_len)
    start = max_len - length

    embed_model = model_module.build_embed_model(model)
    z_x = embed_model.predict(prefix_batch, verbose = 0)

    background_raw = background_builder(length)
    if background_raw.shape[0] == 0:
        raise ValueError(f"empty background pool at length {length}: no real train prefixes of that length")
    z_background = embed_model.predict(background_raw, verbose = 0, batch_size = 4096)

    target_model = explained_model(model, model_module, task)
    out_x = target_model.predict(z_x, verbose = 0)
    out_background_mean = target_model.predict(z_background, verbose = 0, batch_size = 4096).mean(axis = 0)
    classes = explained_classes(out_x, task, class_idx)
    gap = out_x[np.arange(nb_samples), classes] - out_background_mean[classes]

    # shap explains one prefix at a time: batch_size = nsamples puts all its samples in a single model call
    explainer = shap.GradientExplainer(target_model, z_background, batch_size = nsamples, local_smoothing = 0)
    if task == Task.REMAINING_TIME:
        phi = explainer.shap_values(z_x, nsamples = nsamples, rseed = seed)
    else:
        phi, _ = explainer.shap_values(z_x, nsamples = nsamples, rseed = seed, ranked_outputs = classes[:, None],
                                       output_rank_order = "custom")
    eg = phi[..., 0]   # shap stacks the outputs on the last axis

    matrix = np.stack([eg[:, start:, column_blocks[name]].sum(axis = -1) for name in feature_names], axis = -1)

    sum_eg = matrix.sum(axis = (1, 2))
    abs_err = np.abs(gap - sum_eg)
    with np.errstate(divide = "ignore", invalid = "ignore"):
        completeness_error_pct = np.where(gap != 0, abs_err / np.abs(gap) * 100, np.nan)

    units = to_units(matrix, feature_names, columns_info) * output_scale(task, y_minmax)

    if not batched:
        return units[0], float(completeness_error_pct[0]), int(background_raw.shape[0])
    return units, completeness_error_pct, int(background_raw.shape[0])
