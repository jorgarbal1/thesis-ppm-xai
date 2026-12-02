import tensorflow as tf
from keras.layers import Embedding, Layer
from keras.saving import register_keras_serializable


@register_keras_serializable(package = "ppm_xai")
def gather_columns(t, columns):
    """Picks the given columns from the last axis of t."""
    return tf.gather(t, columns, axis = -1)


@register_keras_serializable(package = "ppm_xai")
class CategoricalEmbedding(Layer):
    """Embeds one categorical variable, zeroing out the embedding at padding positions."""
    def __init__(self, col_index, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.col_index = col_index
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.embedding = Embedding(vocab_size, embed_dim, name = (kwargs.get("name") or "cat") + "_table")

    def build(self, input_shape):
        self.embedding.build(input_shape[:-1])
        super().build(input_shape)

    def call(self, inputs):
        idx_int = tf.cast(inputs[:, :, self.col_index], "int32")
        emb = self.embedding(idx_int)
        mask = tf.cast(tf.not_equal(idx_int, 0), "float32")[:, :, None]
        return emb * mask

    def compute_output_shape(self, input_shape):
        return input_shape[:-1] + (self.embed_dim,)

    def get_config(self):
        config = super().get_config()
        config.update({"col_index": self.col_index, "vocab_size": self.vocab_size, "embed_dim": self.embed_dim})
        return config
