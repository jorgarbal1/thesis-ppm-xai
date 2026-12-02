"""Shared helpers used by more than one explainability method."""
import numpy as np
import pandas as pd

from preprocessing.processor import Task


def explained_model(model, model_module, task, raw = False):
    """Submodel the explainers explain: the regression output or the classification logits, taking embeddings (raw
    prefixes if raw)."""
    if task == Task.REMAINING_TIME:
        return model if raw else model_module.build_explain_model(model)
    return model_module.build_raw_logits_model(model) if raw else model_module.build_logits_model(model)


def explained_classes(outputs, task, class_idx = None):
    """Column of explained_model's (B, n_outputs) outputs explained per row: 0 for regression, class_idx if given,
    else each row's predicted class."""
    if task == Task.REMAINING_TIME:
        return np.zeros(outputs.shape[0], dtype = int)
    if class_idx is not None:
        return np.full(outputs.shape[0], class_idx, dtype = int)
    return np.argmax(outputs, axis = 1)


def output_scale(task, y_minmax):
    """Factor from the model's output to the explained unit: days for regression (target min-max scaled in seconds),
    1 for classification logits."""
    if task == Task.REMAINING_TIME:
        y_min, y_max = y_minmax
        return (y_max - y_min) / 86400.0
    return 1.0


def build_length_pools(X_train, train_k):
    """Groups X_train by exact prefix length once (one prefix per case): the background of EG and LIME.
    Returns get_background_raw(length) -> (n, max_len, F) raw train prefixes of that length (empty if none)."""
    train_len = train_k + 1
    pools = {int(length): X_train[train_len == length] for length in np.unique(train_len)}

    def get_background_raw(length):
        return pools.get(int(length), X_train[:0])

    return get_background_raw


def build_central_baseline(model, model_module, X_train, train_k, max_len, column_blocks, categorical_columns,
                           columns_info):
    """Central baseline in embedding space, the reference of IG and KernelSHAP: mean for categoricals, median for
    numericals, each train case counted once. Event variables get one value per position t (over the cases
    reaching t); case variables one global value, the same at every position.
    Returns build_baseline_raw(prefix_len) -> (max_len, E) array, 0 at padding positions."""
    train_len = train_k + 1
    embed_model = model_module.build_embed_model(model)
    # only each train prefix's last row is used: embed in chunks and keep it, never the whole (n, max_len, E) tensor
    z_last = np.concatenate([embed_model.predict(X_train[s:s + 4096], verbose = 0, batch_size = 4096)[:, max_len - 1]
                             for s in range(0, X_train.shape[0], 4096)])
    width = z_last.shape[-1]

    event_blocks = {name: s for name, s in column_blocks.items() if columns_info[name] == "event"}
    case_blocks = {name: s for name, s in column_blocks.items() if columns_info[name] == "case"}
    aggregate = lambda name: np.mean if name in categorical_columns else np.median

    # a case's prefix of length e+1 ends at its event e: one row per case reaching e, so long cases do not weigh more
    stat = np.zeros((max_len, width), dtype = np.float32)
    for e in range(max_len):
        vals = z_last[train_len == e + 1]
        if vals.shape[0] == 0:
            continue
        for name, col_slice in event_blocks.items():
            stat[e, col_slice] = aggregate(name)(vals[:, col_slice], axis = 0)

    case_vals = z_last[train_len == 1]
    if case_blocks and case_vals.shape[0] == 0:
        raise ValueError("no length-1 train prefixes to compute the case-variable baseline from")
    for name, col_slice in case_blocks.items():
        stat[:, col_slice] = aggregate(name)(case_vals[:, col_slice], axis = 0)

    def build_baseline_raw(prefix_len):
        baseline = np.zeros((max_len, width), dtype = np.float32)
        baseline[max_len - prefix_len:] = stat[:prefix_len]
        return baseline

    return build_baseline_raw


def check_length(length, max_len):
    """Prefixes longer than max_len were truncated by the loader: pass min(test_k + 1, max_len) as their length."""
    if not 1 <= length <= max_len:
        raise ValueError(f"length {length} outside 1..max_len ({max_len}); for prefixes the loader truncated, "
                         f"use min(test_k + 1, max_len)")


def split_event_case_vars(feature_names, columns_info):
    """(event_vars, case_vars), each in feature_names order. columns_info: name -> "event" or "case"."""
    event_vars = [name for name in feature_names if columns_info[name] == "event"]
    case_vars = [name for name in feature_names if columns_info[name] == "case"]
    return event_vars, case_vars


def build_units_layout(feature_names, columns_info):
    """Shared order of the attribution units: one per (event variable, t), then one per case variable.
    Returns get_layout(length) -> (layout, unit_names), layout items being (kind, name, t), t = None for case."""
    event_vars, case_vars = split_event_case_vars(feature_names, columns_info)

    def get_layout(length):
        layout = [("event", name, t) for t in range(length) for name in event_vars]
        layout += [("case", name, None) for name in case_vars]
        unit_names = [f"{name}_t{t}" if kind == "event" else name for kind, name, t in layout]
        return layout, unit_names

    return get_layout


def to_units(matrix, feature_names, columns_info):
    """(length, F) or (B, length, F) attributions -> units vector in build_units_layout order, case variables
    summed over their positions."""
    matrix = np.asarray(matrix)
    event_vars, case_vars = split_event_case_vars(feature_names, columns_info)
    event_idx = [feature_names.index(name) for name in event_vars]
    case_idx = [feature_names.index(name) for name in case_vars]

    event_part = matrix[..., event_idx]
    event_part = event_part.reshape(*event_part.shape[:-2], -1)
    case_part = matrix[..., case_idx].sum(axis = -2)
    return np.concatenate([event_part, case_part], axis = -1)


def units_to_tables(units, feature_names, columns_info):
    """One prefix's units vector -> (events DataFrame: rows t0..t{L-1} x event variables, case Series), for
    inspection. The length is inferred from the vector size."""
    event_vars, case_vars = split_event_case_vars(feature_names, columns_info)
    units = np.asarray(units)
    n_event = units.shape[0] - len(case_vars)
    if units.ndim != 1 or n_event < 0 or n_event % len(event_vars):
        raise ValueError(f"expected one prefix's units vector (L * {len(event_vars)} + {len(case_vars)}), "
                         f"got shape {units.shape}")
    length = n_event // len(event_vars)
    events = pd.DataFrame(units[:n_event].reshape(length, len(event_vars)), columns = event_vars,
                          index = [f"t{t}" for t in range(length)])
    case = pd.Series(units[n_event:], index = case_vars, dtype = float)
    return events, case


def build_column_blocks(model_module, categorical_columns, numerical_columns, vocab_sizes, feature_names):
    """{variable name: its column slice in build_embed_model's output}. The model concatenates all categorical
    embeddings first and then the numericals, so slices are not in feature_names order."""
    column_blocks, cum = {}, 0
    for name, col in categorical_columns.items():
        d = model_module.embed_dim_for(vocab_sizes[name] - 2)
        column_blocks[name] = slice(cum, cum + d)
        cum += d
    for col in numerical_columns:
        column_blocks[feature_names[col]] = slice(cum, cum + 1)
        cum += 1
    return column_blocks
