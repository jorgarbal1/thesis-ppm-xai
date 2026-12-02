import numpy as np
import tensorflow as tf

from explainability.utils import check_length, explained_classes, explained_model, output_scale, to_units


def explain_gradient_saliency(model, model_module, task, prefix, length, column_blocks, feature_names,
                              columns_info, class_idx = None, y_minmax = None):
    """Gradient x Input of the regression output (in days) or of the classification logit, in embedding space.
    prefix: (max_len, F) or a (B, max_len, F) batch of the same length. class_idx: fixed class, or None for each
    row's predicted class.
    Returns units in build_units_layout order."""
    batched = prefix.ndim == 3
    prefix_batch = prefix if batched else prefix[None, ...]
    max_len = prefix_batch.shape[1]
    check_length(length, max_len)

    z_x = model_module.build_embed_model(model).predict(prefix_batch, verbose = 0)
    xs = tf.convert_to_tensor(z_x, dtype = tf.float32)

    target_model = explained_model(model, model_module, task)
    classes = explained_classes(target_model.predict(z_x, verbose = 0), task, class_idx)
    with tf.GradientTape() as tape:
        tape.watch(xs)
        picked = tf.gather(target_model(xs, training = False), classes, axis = 1, batch_dims = 1)
    grad_x_input = tape.gradient(picked, xs).numpy() * z_x

    start = max_len - length
    matrix = np.stack([grad_x_input[:, start:, column_blocks[name]].sum(axis = -1) for name in feature_names],
                      axis = -1)
    units = to_units(matrix, feature_names, columns_info) * output_scale(task, y_minmax)

    if not batched:
        return units[0]
    return units
