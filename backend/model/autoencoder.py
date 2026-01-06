from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@dataclass(frozen=True)
class AutoencoderConfig:
    window_size: int = 60
    n_features: int = 7
    latent_dim: int = 16
    rnn_units: int = 64
    dropout: float = 0.1


def build_lstm_autoencoder(cfg: AutoencoderConfig) -> keras.Model:
    inp = keras.Input(shape=(cfg.window_size, cfg.n_features), name="window")
    x = layers.Masking(mask_value=0.0)(inp)
    x = layers.LSTM(cfg.rnn_units, return_sequences=False, dropout=cfg.dropout)(x)
    x = layers.Dense(cfg.latent_dim, activation="relu")(x)
    x = layers.RepeatVector(cfg.window_size)(x)
    x = layers.LSTM(cfg.rnn_units, return_sequences=True, dropout=cfg.dropout)(x)
    out = layers.TimeDistributed(layers.Dense(cfg.n_features), name="recon")(x)
    model = keras.Model(inp, out, name="lstm_seq_autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model



