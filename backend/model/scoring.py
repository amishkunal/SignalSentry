from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

import numpy as np
from tensorflow import keras

from ..utils.config import Config
from ..utils.data import FEATURE_COLUMNS, Standardizer


@dataclass
class RollingStats:
    mean: float = 0.0
    var: float = 1.0
    initialized: bool = False
    # Stateful alerting (hysteresis + persistence)
    in_anomaly: bool = False
    anom_streak: int = 0  # used only for deprecated consecutive-mode
    clear_streak: int = 0  # used only for deprecated consecutive-mode
    anom_votes: Deque[bool] = field(default_factory=lambda: deque(maxlen=3))
    clear_votes: Deque[bool] = field(default_factory=lambda: deque(maxlen=3))

    def update_ema(self, x: float, alpha: float) -> None:
        if not self.initialized:
            self.mean = float(x)
            self.var = 1e-6
            self.initialized = True
            return
        delta = x - self.mean
        self.mean = self.mean + alpha * delta
        self.var = (1 - alpha) * (self.var + alpha * delta * delta)

    @property
    def std(self) -> float:
        return float(math.sqrt(max(self.var, 1e-12)))


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-x)))


def recon_error(
    x_window: np.ndarray,
    x_recon: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    Returns:
      - total reconstruction error (scalar)
      - per-feature contribution base (F,) (mean abs error over window)
    """
    err = x_recon - x_window
    per_feature = np.mean(np.abs(err), axis=0)  # (F,)
    total = float(np.mean(per_feature))
    return total, per_feature


def top_feature_contributions(
    per_feature_error: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
) -> list[list[object]]:
    base = np.maximum(per_feature_error, 0.0).astype(np.float64)
    s = float(base.sum())
    if s <= 0:
        return []
    contrib = base / s
    idx = np.argsort(-contrib)[:top_k]
    out: list[list[object]] = []
    for i in idx:
        out.append([feature_names[int(i)], float(contrib[int(i)])])
    return out


def score_window(
    model: keras.Model,
    standardizer: Standardizer,
    stats: RollingStats,
    cfg: Config,
    window_raw: np.ndarray,
    feature_names: Optional[list[str]] = None,
) -> dict:
    """
    window_raw: (W,F) in original scale
    """
    feature_names = feature_names or standardizer.feature_names or FEATURE_COLUMNS
    t0 = time.perf_counter()
    x = standardizer.transform(window_raw.astype(np.float32))
    x_in = np.expand_dims(x, axis=0)  # (1,W,F)
    x_recon = model.predict(x_in, verbose=0)[0]  # (W,F)
    total_err, per_feature = recon_error(x, x_recon)
    # Compute z-score against the *previous* baseline, then update a stateful anomaly decision:
    # - hysteresis: trigger at z > k_on, clear at z < k_off
    # - persistence: require m consecutive anomalous windows before triggering
    # This dramatically reduces "alert spam" vs per-window thresholding.
    if not stats.initialized:
        stats.update_ema(total_err, alpha=cfg.rolling_stats_alpha)
        z = 0.0
        stats.in_anomaly = False
        stats.anom_streak = 0
        stats.clear_streak = 0
        stats.anom_votes = deque(maxlen=max(1, int(cfg.anomaly_vote_n)))
        stats.clear_votes = deque(maxlen=max(1, int(cfg.clear_vote_n)))
    else:
        z = (total_err - stats.mean) / (stats.std + 1e-8)

        if cfg.threshold_method == "zscore":
            # Ensure vote deques have the right maxlen (cfg may differ across runs).
            if stats.anom_votes.maxlen != max(1, int(cfg.anomaly_vote_n)):
                stats.anom_votes = deque(stats.anom_votes, maxlen=max(1, int(cfg.anomaly_vote_n)))
            if stats.clear_votes.maxlen != max(1, int(cfg.clear_vote_n)):
                stats.clear_votes = deque(stats.clear_votes, maxlen=max(1, int(cfg.clear_vote_n)))

            if not stats.in_anomaly:
                if cfg.min_consecutive_anomaly_windows and cfg.min_consecutive_anomaly_windows > 0:
                    # Deprecated strict consecutive mode
                    if z > cfg.zscore_k_on:
                        stats.anom_streak += 1
                    else:
                        stats.anom_streak = 0
                    if stats.anom_streak >= cfg.min_consecutive_anomaly_windows:
                        stats.in_anomaly = True
                        stats.clear_streak = 0
                        stats.clear_votes.clear()
                else:
                    # Vote-based persistence (m-of-last-n)
                    stats.anom_votes.append(z > cfg.zscore_k_on)
                    if sum(1 for v in stats.anom_votes if v) >= int(cfg.anomaly_vote_m):
                        stats.in_anomaly = True
                        stats.clear_votes.clear()
            else:
                if cfg.min_consecutive_clear_windows and cfg.min_consecutive_clear_windows > 0:
                    # Deprecated strict consecutive mode
                    if z < cfg.zscore_k_off:
                        stats.clear_streak += 1
                    else:
                        stats.clear_streak = 0
                    if stats.clear_streak >= cfg.min_consecutive_clear_windows:
                        stats.in_anomaly = False
                        stats.anom_streak = 0
                        stats.anom_votes.clear()
                else:
                    # Vote-based persistence (m-of-last-n)
                    stats.clear_votes.append(z < cfg.zscore_k_off)
                    if sum(1 for v in stats.clear_votes if v) >= int(cfg.clear_vote_m):
                        stats.in_anomaly = False
                        stats.anom_votes.clear()

        # Update baseline unless we intentionally freeze during anomalous periods.
        if not (cfg.freeze_stats_on_anomaly and stats.in_anomaly):
            stats.update_ema(total_err, alpha=cfg.rolling_stats_alpha)

    is_anomaly = bool(stats.in_anomaly) if cfg.threshold_method == "zscore" else False

    # Anomaly score in [0,1]: center around the trigger threshold (k_on) for interpretability.
    anomaly_score = sigmoid((z - cfg.zscore_k_on) * 1.5) if cfg.threshold_method == "zscore" else sigmoid(z)
    top_features = top_feature_contributions(per_feature, feature_names=feature_names, top_k=3)
    inference_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "recon_error": float(total_err),
        "anomaly_score": float(anomaly_score),
        "is_anomaly": is_anomaly,
        "top_features": top_features,
        "inference_ms": float(inference_ms),
        "z": float(z),
        "threshold_mean": float(stats.mean),
        "threshold_std": float(stats.std),
        "k_on": float(cfg.zscore_k_on),
        "k_off": float(cfg.zscore_k_off),
        "anom_streak": int(stats.anom_streak),
        "anom_votes": int(sum(1 for v in stats.anom_votes if v)),
        "clear_votes": int(sum(1 for v in stats.clear_votes if v)),
    }



