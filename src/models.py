"""Model builders shared by training, evaluation and inference (spec 3.4)."""
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

from .data import IMG_SIZE


def hand_params(layer):
    """Parameter count from the standard formulas (spec 3.4): Dense = in*units+units, Conv2D = (F*F*C_in+1)*filters."""
    n = layer.__class__.__name__
    if n == 'Conv2D': return (layer.kernel_size[0] * layer.kernel_size[1] * layer.input.shape[-1] + 1) * layer.filters
    if n == 'Dense': return layer.input.shape[-1] * layer.units + layer.units
    if n == 'BatchNormalization': return 4 * layer.input.shape[-1]      # gamma, beta (trainable) + moving mean, variance
    return 0

def layer_table(model):
    """Output shape and parameters of every layer (nested models expanded), checked against the hand formulas and count_params()."""
    rows = []
    def walk(m, prefix=''):
        for l in m.layers:
            if getattr(l, 'layers', None): walk(l, prefix + l.name + '/')
            else: rows.append(dict(layer=prefix + l.name, type=l.__class__.__name__, output_shape=str(tuple(l.output.shape[1:])), params=l.count_params(), by_hand=hand_params(l)))
    walk(model); t = pd.DataFrame(rows); t['match'] = t.params == t.by_hand
    assert t.match.all(), t[~t.match]
    assert t.params.sum() == model.count_params(), (int(t.params.sum()), model.count_params())
    return t

def build_cnn(width=16):
    """Model A: custom CNN from scratch. Three 3x3 conv blocks (width, 2w, 4w filters, 'same' padding, ReLU, 2x2 max-pool),
    global average pooling, Dense(64) + Dropout(0.3), sigmoid output. 27,809 parameters at width 16."""
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(1/255)(inp)
    for f in (width, 2 * width, 4 * width):
        x = layers.Conv2D(f, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(1, activation='sigmoid')(x), name='cnn_small')

def build_vgg(dropout=0.5, pretrained=True):
    """Models B and C: VGG16 base (ImageNet weights, frozen when pretrained) + global average pooling + Dropout + sigmoid.
    VGG16's own preprocess_input is inside the model, so inputs stay raw [0,255] pixels. Returns (model, base)."""
    base = keras.applications.VGG16(include_top=False, weights='imagenet' if pretrained else None, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = not pretrained
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = layers.Lambda(keras.applications.vgg16.preprocess_input)(inp)
    x = base(x)       # no explicit training flag: base(x, training=True) kept the Dropout layer AFTER it active at predict time
    x = layers.GlobalAveragePooling2D()(x)
    if dropout > 0: x = layers.Dropout(dropout)(x)
    return keras.Model(inp, layers.Dense(1, activation='sigmoid')(x), name='vgg16'), base

def assert_deterministic(model):
    """Inference must not be random: two predictions on the same input must be identical (catches active Dropout)."""
    t = np.random.default_rng(0).random((2, IMG_SIZE, IMG_SIZE, 3), dtype='float32') * 255
    assert np.allclose(model.predict(t, verbose=0), model.predict(t, verbose=0)), 'Dropout is active at inference'

def n_trainable(model):
    """Number of trainable weights (what the optimizer actually updates)."""
    return int(sum(np.prod(v.shape) for v in model.trainable_variables))

def unfreeze_last_block(model, base, prefix='block5'):
    """Fine-tuning set-up. ORDER MATTERS: switch the whole base ON first, then freeze every layer outside the last block.
    (Setting base.trainable = True AFTER the per-layer flags re-enables every layer: all 14.7 M weights instead of 7.08 M.)"""
    base.trainable = True
    for l in base.layers: l.trainable = l.name.startswith(prefix)
    n = n_trainable(model)
    assert n == 7079937, f"expected 7,079,937 trainable weights (block5 + head), got {n:,}"