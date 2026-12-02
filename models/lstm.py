import re

from keras.layers import LSTM, BatchNormalization, Dense, Activation, Input, Concatenate, Lambda
from keras.models import Model

# re-exported: explainers and scripts call these through the model module
from models.common import (embed_dim_for, build_embed_model, build_explain_model, build_logits_model,
                            build_raw_logits_model, train_model)
from models.layers import CategoricalEmbedding, gather_columns
from preprocessing.processor import Task


def build_model(max_len, vocab_sizes, categorical_columns, numerical_columns,
                 n_neurons = 100, n_layers = 8, output_dim = 1, task = Task.REMAINING_TIME, model_name = None):
    """Builds the stacked-LSTM model from the loader's vocab/column info."""
    width = max(list(categorical_columns.values()) + numerical_columns) + 1
    inputs = Input(shape = (max_len, width), name = "prefix")

    embeds = [CategoricalEmbedding(col, vocab_sizes[name], embed_dim_for(vocab_sizes[name] - 2),
                                    name = f"cat_embed_{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}")(inputs)
              for name, col in categorical_columns.items()]
    numeric = Lambda(gather_columns, arguments = {"columns": numerical_columns},
                      output_shape = (max_len, len(numerical_columns)),
                      name = "numerical_slice")(inputs)

    x = Concatenate(axis = -1, name = "concat_features")(embeds + [numeric])

    for i in range(n_layers):
        x = LSTM(n_neurons, implementation = 2, recurrent_dropout = 0.2, return_sequences = i < n_layers - 1)(x)
        x = BatchNormalization()(x)

    if task == Task.REMAINING_TIME:
        outputs = Dense(1)(x)
        loss, metrics = "mae", ["mean_squared_error", "mae"]
    elif task == Task.NEXT_ACTIVITY:
        outputs = Activation("softmax")(Dense(output_dim, name = "logits")(x))
        loss, metrics = "categorical_crossentropy", ["accuracy"]
    else:
        raise ValueError(f"unknown task: {task}")
    model = Model(inputs, outputs, name = model_name)
    model.compile(loss = loss, optimizer = "Nadam", metrics = metrics)
    return model
