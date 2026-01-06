from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


FEATURE_COLUMNS: list[str] = [
    "cpu",
    "mem",
    "req_rate",
    "p95_latency",
    "error_rate",
    "db_latency",
    "queue_depth",
]


@dataclass(frozen=True)
class Standardizer:
    mean_: np.ndarray
    std_: np.ndarray
    feature_names: list[str]

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / (self.std_ + 1e-8)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * (self.std_ + 1e-8) + self.mean_


def load_metrics_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "timestamp" not in df.columns:
        raise ValueError("CSV missing required column: timestamp")
    if "service" not in df.columns:
        raise ValueError("CSV missing required column: service")
    return df


def fit_standardizer(df: pd.DataFrame, feature_cols: Sequence[str] = FEATURE_COLUMNS) -> Standardizer:
    x = df.loc[:, feature_cols].to_numpy(dtype=np.float32)
    mean_ = x.mean(axis=0)
    std_ = x.std(axis=0)
    return Standardizer(mean_=mean_, std_=std_, feature_names=list(feature_cols))


def make_windows(
    x: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """
    x: (T, F) -> windows: (N, W, F)
    """
    if x.ndim != 2:
        raise ValueError(f"Expected x with shape (T,F); got {x.shape}")
    t, f = x.shape
    if t < window_size:
        return np.empty((0, window_size, f), dtype=np.float32)
    n = t - window_size + 1
    windows = np.stack([x[i : i + window_size] for i in range(n)], axis=0).astype(np.float32)
    return windows


def iter_sliding_windows(buffer: Sequence[np.ndarray], window_size: int) -> Iterable[np.ndarray]:
    """
    buffer: list of (F,) vectors; yields (W,F) windows.
    """
    if len(buffer) < window_size:
        return
    for i in range(len(buffer) - window_size + 1):
        yield np.stack(buffer[i : i + window_size], axis=0).astype(np.float32)



