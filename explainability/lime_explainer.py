import numpy as np
from lime.lime_tabular import LimeTabularExplainer

from explainability.utils import build_units_layout, check_length, explained_classes, explained_model, output_scale


def _unit_raw_cells(layout, feature_names, length, max_len):
    """(rows, cols) of each unit's cell in the raw (max_len, F) prefix; a case unit points at the first real row."""
    start = max_len - length
    rows = np.array([start + t if kind == "event" else start for kind, _, t in layout])
    cols = np.array([feature_names.index(name) for _, name, _ in layout])
    return rows, cols


def _units_to_prefixes(flat_rows, rows, cols, case_units, length, max_len, n_features):
    """(n, n_units) LIME samples -> (n, max_len, F) raw prefixes, zero-padded, each case variable repeated at
    every real row."""
    batch = np.zeros((flat_rows.shape[0], max_len, n_features), dtype = np.float32)
    batch[:, rows, cols] = flat_rows
    for i in case_units:
        batch[:, max_len - length:, cols[i]] = flat_rows[:, i:i + 1]
    return batch


def explain_lime(model, model_module, task, prefix, length, background_builder, categorical_columns, feature_names,
                 columns_info, class_idx = None, y_minmax = None, num_samples = 1000, seed = 0):
    """LIME (tabular, regression mode) of the regression output (in days) or of the classification logit, one
    player per unit, learning its sampling marginals from the train prefixes of the same length.
    prefix: (max_len, F) or a (B, max_len, F) batch of the same length. background_builder:
    utils.build_length_pools. class_idx: fixed class, or None for each row's predicted class.
    Returns units in build_units_layout order."""
    if prefix.ndim == 3:
        return np.stack([explain_lime(model, model_module, task, prefix[b], length, background_builder,
                                      categorical_columns, feature_names, columns_info, class_idx = class_idx,
                                      y_minmax = y_minmax, num_samples = num_samples, seed = seed)
                         for b in range(prefix.shape[0])], axis = 0)

    max_len, n_features = prefix.shape
    check_length(length, max_len)
    layout, unit_names = build_units_layout(feature_names, columns_info)(length)
    rows, cols = _unit_raw_cells(layout, feature_names, length, max_len)
    case_units = [i for i, (kind, _, _) in enumerate(layout) if kind == "case"]
    categorical_units = [i for i, (_, name, _) in enumerate(layout) if name in categorical_columns]

    background_raw = background_builder(length)
    if background_raw.shape[0] == 0:
        raise ValueError(f"empty LIME training pool at length {length}: no real train prefixes of that length")
    training_data = background_raw[:, rows, cols]
    instance = prefix[rows, cols]

    target_model = explained_model(model, model_module, task, raw = True)
    pick_col = int(explained_classes(target_model.predict(prefix[None, ...], verbose = 0), task, class_idx)[0])

    def predict_fn(flat_rows):
        batch = _units_to_prefixes(flat_rows, rows, cols, case_units, length, max_len, n_features)
        return target_model.predict(batch, verbose = 0, batch_size = 4096)[:, pick_col]

    explainer = LimeTabularExplainer(training_data, feature_names = unit_names,
                                     categorical_features = categorical_units, discretize_continuous = True,
                                     mode = "regression", random_state = seed)
    explanation = explainer.explain_instance(instance, predict_fn, num_features = len(unit_names),
                                             num_samples = num_samples)
    coef = dict(explanation.local_exp[1])
    return np.array([coef.get(i, 0.0) for i in range(len(layout))]) * output_scale(task, y_minmax)
