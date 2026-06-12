"""models module for zeolite PXRD classification."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from ._config import TTH_GRID, TTH_MIN, TTH_MAX, STEP, N_GRID, L2_REG


@tf.keras.utils.register_keras_serializable(package="ZeoliteCNN")
class LowAngleMasking(tf.keras.layers.Layer):
    def __init__(self, mask_prob=0.7, low_deg=5.0, high_deg=15.0, step=0.05, tth_min=5.0, **kwargs):
        super().__init__(**kwargs)
        self.mask_prob = mask_prob
        self.step = step
        self.tth_min = tth_min
        self.low_idx = int(round((low_deg - tth_min) / step))
        self.high_idx = int(round((high_deg - tth_min) / step)) + 1

    def call(self, inputs, training=False):
        if not training:
            return inputs
        batch_size = tf.shape(inputs)[0]
        seq_len = tf.shape(inputs)[1]
        indices = tf.range(seq_len, dtype=tf.int32)
        region_mask = tf.cast((indices >= self.low_idx) & (indices < self.high_idx), tf.float32)
        region_mask = tf.reshape(region_mask, [1, seq_len, 1])
        sample_mask = tf.cast(tf.random.uniform([batch_size, 1, 1]) < self.mask_prob, tf.float32)
        return inputs * (1.0 - (sample_mask * region_mask))

    def get_config(self):
        config = super().get_config()
        config.update({"mask_prob": self.mask_prob, "low_deg": 5.0, "high_deg": 15.0,
                       "step": self.step, "tth_min": self.tth_min})
        return config


def _ms_block(x, filters, name, dr=0.08):
    reg = regularizers.l2(L2_REG)
    branches = []
    for k in (3, 7, 15, 31):
        b = layers.Conv1D(filters, k, padding="same", kernel_regularizer=reg, name=f"{name}_k{k}")(x)
        b = layers.LayerNormalization(name=f"{name}_ln{k}")(b)
        b = layers.Activation("relu", name=f"{name}_relu{k}")(b)
        branches.append(b)
    y = layers.Concatenate(name=f"{name}_cat")(branches)
    y = layers.Conv1D(filters*2, 1, padding="same", kernel_regularizer=reg, name=f"{name}_mix")(y)
    y = layers.LayerNormalization(name=f"{name}_mix_ln")(y)
    skip = x if int(x.shape[-1]) == filters*2 else layers.Conv1D(
        filters*2, 1, padding="same", kernel_regularizer=reg, name=f"{name}_skip")(x)
    y = layers.Add(name=f"{name}_add")([skip, y])
    y = layers.Activation("relu", name=f"{name}_out_relu")(y)
    y = layers.SpatialDropout1D(dr, name=f"{name}_drop")(y)
    return y


def _multiscale_block(x, filters, name, dropout_rate=0.08):
    reg = regularizers.l2(L2_REG)
    branches = []
    for k in (3, 7, 15, 31):
        b = layers.Conv1D(filters, k, padding="same",
                          kernel_regularizer=reg, name=f"{name}_k{k}")(x)
        b = layers.LayerNormalization(name=f"{name}_ln{k}")(b)
        b = layers.Activation("relu", name=f"{name}_relu{k}")(b)
        branches.append(b)
    y = layers.Concatenate(name=f"{name}_concat")(branches)
    y = layers.Conv1D(filters*2, 1, padding="same",
                      kernel_regularizer=reg, name=f"{name}_mix")(y)
    y = layers.LayerNormalization(name=f"{name}_mix_ln")(y)
    skip = x if int(x.shape[-1]) == filters*2 else \
           layers.Conv1D(filters*2, 1, padding="same",
                         kernel_regularizer=reg, name=f"{name}_skip")(x)
    y = layers.Add(name=f"{name}_add")([skip, y])
    y = layers.Activation("relu", name=f"{name}_out_relu")(y)
    y = layers.SpatialDropout1D(dropout_rate, name=f"{name}_drop")(y)
    return y


def build_multiscale_cnn(n_cls, input_len=N_GRID):
    reg = regularizers.l2(L2_REG)
    inp = layers.Input(shape=(input_len, 1))
    x = layers.Conv1D(32, 7, padding="same", kernel_regularizer=reg, name="stem_conv")(inp)
    x = layers.LayerNormalization(name="stem_ln")(x)
    x = layers.Activation("relu", name="stem_relu")(x)
    x = _ms_block(x, 24, "ms1", dr=0.05)
    x = _ms_block(x, 32, "ms2", dr=0.07)
    x = _ms_block(x, 48, "ms3", dr=0.10)
    x = layers.Conv1D(192, 3, padding="same", kernel_regularizer=reg, name="cam_conv")(x)
    x = layers.BatchNormalization(name="cam_bn")(x)
    x = layers.Activation("relu", name="cam_relu")(x)
    x = layers.Dropout(0.25, name="cam_drop")(x)
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="emb_dense")(x)
    x = layers.Dropout(0.25, name="emb_drop")(x)
    emb = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1), name="l2_emb")(x)
    logits = layers.Dense(n_cls, use_bias=False, kernel_regularizer=reg, name="cos_logits")(emb)
    logits = layers.Lambda(lambda t: 18.0 * t, name="logit_scale")(logits)
    out = layers.Activation("softmax", name="class_probs")(logits)
    m = models.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(3e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def build_multiscale_metric_acnn(n_classes, input_len=N_GRID, use_low_angle_mask=False):
    reg = regularizers.l2(L2_REG)
    inp = layers.Input(shape=(input_len, 1))
    x = LowAngleMasking(mask_prob=0.7, name="low_angle_mask")(inp) if use_low_angle_mask else inp
    x = layers.Conv1D(32, 7, padding="same", kernel_regularizer=reg, name="stem_conv")(x)
    x = layers.LayerNormalization(name="stem_ln")(x)
    x = layers.Activation("relu", name="stem_relu")(x)
    x = _multiscale_block(x, 24, "ms1", dropout_rate=0.05)
    x = _multiscale_block(x, 32, "ms2", dropout_rate=0.07)
    x = _multiscale_block(x, 48, "ms3", dropout_rate=0.10)
    x = layers.Conv1D(192, 3, padding="same", kernel_regularizer=reg, name="cam_conv")(x)
    x = layers.BatchNormalization(name="cam_bn")(x)
    x = layers.Activation("relu", name="cam_relu")(x)
    x = layers.Dropout(0.25, name="cam_dropout")(x)
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="embedding_dense")(x)
    x = layers.Dropout(0.25, name="embedding_dropout")(x)
    embedding = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1), name="l2_embedding")(x)
    logits = layers.Dense(n_classes, use_bias=False, kernel_regularizer=reg, name="cosine_logits")(embedding)
    logits = layers.Lambda(lambda t: 18.0 * t, name="logit_scale")(logits)
    out = layers.Activation("softmax", name="class_probs")(logits)
    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_resolution_cnn(n_cls, input_len=N_GRID):
    reg = regularizers.l2(L2_REG)
    inp = layers.Input(shape=(input_len, 1))
    x = layers.Conv1D(32,  9, padding="same", kernel_regularizer=reg)(inp)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.SpatialDropout1D(0.05)(x)
    x = layers.Conv1D(64,  7, padding="same", kernel_regularizer=reg)(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.SpatialDropout1D(0.08)(x)
    x = layers.Conv1D(128, 5, padding="same", kernel_regularizer=reg)(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.SpatialDropout1D(0.10)(x)
    x = layers.Conv1D(256, 3, padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.35)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(96, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.30)(x)
    out = layers.Dense(n_cls, activation="softmax", kernel_regularizer=reg)(x)
    m = models.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(4e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
