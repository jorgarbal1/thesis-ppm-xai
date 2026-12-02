import functools
import os
import weakref

from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.layers import Input
from keras.models import Model


def embed_dim_for(n_categories):
    """Embedding size for a categorical variable with this many categories."""
    return min(600, round(1.6 * n_categories ** 0.56))


_submodels = weakref.WeakKeyDictionary()     # model -> {builder name: submodel}


def _cached(builder):
    """Builds each submodel once per model and reuses it: a new Model on every call makes TensorFlow retrace it."""
    @functools.wraps(builder)
    def wrapper(model):
        per_model = _submodels.setdefault(model, {})
        if builder.__name__ not in per_model:
            per_model[builder.__name__] = builder(model)
        return per_model[builder.__name__]
    return wrapper


@_cached
def build_embed_model(model):
    """Submodel: raw prefix -> concatenated embeddings + numericals."""
    return Model(model.input, model.get_layer("concat_features").output)


def _head_model(model, last_layer = None):
    """Re-applies the layers after concat_features (up to last_layer, if given) on a new embeddings input."""
    concat_layer = model.get_layer("concat_features")
    new_input = Input(shape = concat_layer.output.shape[1:])
    x = new_input
    after_concat = False
    for layer in model.layers:
        if layer is concat_layer:
            after_concat = True
        elif after_concat:
            x = layer(x)
            if layer is last_layer:
                break
    return Model(new_input, x)


@_cached
def build_explain_model(model):
    """Submodel: concatenated embeddings -> model's prediction."""
    return _head_model(model)


@_cached
def build_logits_model(model):
    """Submodel: concatenated embeddings -> pre-softmax logits (classification only)."""
    return _head_model(model, model.get_layer("logits"))


@_cached
def build_raw_logits_model(model):
    """Submodel: raw prefix -> pre-softmax logits (classification only)."""
    embed_model = build_embed_model(model)
    logits_model = build_logits_model(model)
    return Model(embed_model.input, logits_model(embed_model.output))


def train_model(model, X_train, y_train, num_epochs = 500, batch_size = 32, checkpoint_path = None, verbose = 1,
                early_stopping_patience = 42, reduce_lr_patience = 10):
    """Trains with early stopping and reduce-lr-on-plateau, saving the best epoch to checkpoint_path."""
    callbacks = [
        EarlyStopping(patience = early_stopping_patience),
        ReduceLROnPlateau(monitor = "val_loss", factor = 0.5, patience = reduce_lr_patience, min_delta = 0.0001),
    ]
    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok = True)
        callbacks.append(ModelCheckpoint(checkpoint_path, monitor = "val_loss", save_best_only = True))
    return model.fit(X_train, y_train, validation_split = 0.2, callbacks = callbacks,
                     epochs = num_epochs, batch_size = batch_size, verbose = verbose)
