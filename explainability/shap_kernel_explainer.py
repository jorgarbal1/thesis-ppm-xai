import numpy as np
import shap

from explainability.utils import build_units_layout, check_length, explained_classes, explained_model, output_scale


def _unit_embedding_cells(layout, column_blocks, length, max_len, width):
    """(n_units, max_len, E) 0/1 table of the embedding cells each unit owns: its whole block of embedding columns,
    in one row for an event unit and in every real row for a case unit."""
    owns = np.zeros((len(layout), max_len, width), dtype = np.float32)
    start = max_len - length
    for i, (kind, name, t) in enumerate(layout):
        rows = slice(start + t, start + t + 1) if kind == "event" else slice(start, max_len)
        owns[i, rows, column_blocks[name]] = 1.0
    return owns


def _coalitions_to_z(coalitions, owns, z_x, z_b):
    """(n, n_units) 0/1 coalitions -> (n, max_len, E) model inputs: the cells of present units take z_x, those of
    absent units z_b (every real cell belongs to exactly one unit, so a block always switches as a whole)."""
    present = np.tensordot(coalitions.astype(np.float32), owns, axes = 1) > 0.5
    return np.where(present, z_x, z_b)


def explain_shap(model, model_module, task, prefix, length, baseline_builder, column_blocks, feature_names,
                 columns_info, class_idx = None, y_minmax = None, nsamples = 8000, l1_reg = 0, seed = 0):
    """KernelSHAP of the regression output (in days) or of the classification logit, one player per unit, in
    embedding space: an absent unit takes its block from the baseline (the same reference as IG).
    prefix: (max_len, F) or a (B, max_len, F) batch of the same length. baseline_builder:
    utils.build_central_baseline. class_idx: fixed class, or None for each row's predicted class.
    Returns (units, completeness_error_pct), units in build_units_layout order."""
    if prefix.ndim == 3:
        out = [explain_shap(model, model_module, task, prefix[b], length, baseline_builder, column_blocks,
                            feature_names, columns_info, class_idx = class_idx, y_minmax = y_minmax,
                            nsamples = nsamples, l1_reg = l1_reg, seed = seed)
               for b in range(prefix.shape[0])]
        return np.stack([units for units, _ in out], axis = 0), np.array([err for _, err in out])

    max_len = prefix.shape[0]
    check_length(length, max_len)
    layout, unit_names = build_units_layout(feature_names, columns_info)(length)
    n_units = len(layout)

    z_x = model_module.build_embed_model(model).predict(prefix[None, ...], verbose = 0)[0]
    z_b = baseline_builder(length)
    owns = _unit_embedding_cells(layout, column_blocks, length, max_len, z_x.shape[-1])

    target_model = explained_model(model, model_module, task)
    pick_col = int(explained_classes(target_model.predict(z_x[None, ...], verbose = 0), task, class_idx)[0])

    def f(coalitions):
        z = _coalitions_to_z(coalitions, owns, z_x, z_b)
        return target_model.predict(z, verbose = 0, batch_size = 4096)[:, pick_col]

    gap = float(f(np.ones((1, n_units)))[0] - f(np.zeros((1, n_units)))[0])

    # shap's KernelExplainer samples coalitions with numpy's global RNG and ignores any seed argument
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        explainer = shap.KernelExplainer(f, np.zeros((1, n_units)), feature_names = unit_names)
        phi = explainer.shap_values(np.ones((1, n_units)), nsamples = nsamples, l1_reg = l1_reg, silent = True)
    finally:
        np.random.set_state(rng_state)
    units = np.asarray(phi, dtype = np.float64).reshape(-1)

    completeness_error_pct = abs(gap - units.sum()) / abs(gap) * 100 if gap != 0 else np.nan
    return units * output_scale(task, y_minmax), float(completeness_error_pct)
