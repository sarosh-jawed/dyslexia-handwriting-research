"""Inherited CNN and the single crop-free translation intervention."""

import hashlib
import tensorflow as tf
from tensorflow.keras import layers, models


@tf.keras.utils.register_keras_serializable(package="Pass2")
class CropFreeTranslation(layers.Layer):
    """Training-only integer shifts that retain every nonzero input pixel."""

    def __init__(self, max_shift=2, seed=10042, **kwargs):
        super().__init__(**kwargs)
        self.max_shift, self.seed = (max_shift, seed)
        self.generator = tf.random.Generator.from_seed(seed)

    def call(self, x, training=None):
        if not training:
            return x
        positive = tf.reduce_any(x > 0, axis=3)
        ry, rx = (tf.reduce_any(positive, axis=2), tf.reduce_any(positive, axis=1))
        h, w, batch = (tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[0])
        yy, xx = (tf.range(h)[None, :], tf.range(w)[None, :])
        min_y = tf.reduce_min(tf.where(ry, yy, h), axis=1)
        max_y = tf.reduce_max(tf.where(ry, yy, -1), axis=1)
        min_x = tf.reduce_min(tf.where(rx, xx, w), axis=1)
        max_x = tf.reduce_max(tf.where(rx, xx, -1), axis=1)
        lo_y, hi_y = (
            tf.maximum(-self.max_shift, -min_y),
            tf.minimum(self.max_shift, h - 1 - max_y),
        )
        lo_x, hi_x = (
            tf.maximum(-self.max_shift, -min_x),
            tf.minimum(self.max_shift, w - 1 - max_x),
        )
        draws = self.generator.uniform((batch, 2))
        dy = lo_y + tf.cast(
            tf.floor(draws[:, 0] * tf.cast(hi_y - lo_y + 1, tf.float32)), tf.int32
        )
        dx = lo_x + tf.cast(
            tf.floor(draws[:, 1] * tf.cast(hi_x - lo_x + 1, tf.float32)), tf.int32
        )
        sy = tf.broadcast_to(
            tf.range(h)[None, :, None] - dy[:, None, None], (batch, h, w)
        )
        sx = tf.broadcast_to(
            tf.range(w)[None, None, :] - dx[:, None, None], (batch, h, w)
        )
        bi = tf.broadcast_to(tf.range(batch)[:, None, None], (batch, h, w))
        valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
        values = tf.gather_nd(
            x,
            tf.stack(
                [bi, tf.clip_by_value(sy, 0, h - 1), tf.clip_by_value(sx, 0, w - 1)],
                axis=-1,
            ),
        )
        return tf.where(valid[..., None], values, tf.zeros_like(values))

    def get_config(self):
        return {**super().get_config(), "max_shift": self.max_shift, "seed": self.seed}


def build_model(candidate=False, seed=42):
    """Build matching core weights before adding the optional training layer."""
    tf.keras.utils.set_random_seed(seed)
    core = models.Sequential([layers.Input((64, 64, 1))])
    for filters in [32, 64, 128, 128]:
        core.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
        core.add(layers.BatchNormalization())
        core.add(layers.ReLU())
        core.add(layers.MaxPooling2D())
    core.add(layers.Flatten())
    core.add(layers.Dense(256, activation="relu"))
    core.add(layers.Dropout(0.5))
    core.add(layers.Dense(3, activation="softmax"))
    core.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    identity = hashlib.sha256(
        b"".join(a.tobytes() for a in core.get_weights())
    ).hexdigest()
    if core.count_params() != 766627:
        raise ValueError("CNN parameter count changed")
    if not candidate:
        return core, identity
    inputs = layers.Input((64, 64, 1))
    shifted = CropFreeTranslation(
        max_shift=2, seed=10000 + seed, name="crop_free_translation"
    )(inputs)
    model = models.Model(inputs, core(shifted))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, identity
