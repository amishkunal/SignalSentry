from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # Streaming / windowing
    window_size: int = 60
    simulator_period_s: float = 1.0
    max_buffer_size: int = 600
    simulator_seed: int = 7
    anomalies_enabled: bool = True
    anomaly_prob: float = 0.02  # per tick per service

    # Model / scoring
    model_dir: str = str(Path(__file__).resolve().parents[2] / "backend" / "model" / "artifacts")
    threshold_method: str = "zscore"  # "zscore" | "percentile"
    # Alerting thresholds (hysteresis)
    zscore_k_on: float = 3.0   # trigger when z > k_on
    zscore_k_off: float = 2.5  # clear when z < k_off
    # Persistence / debouncing:
    # Prefer vote-based persistence (m-of-last-n) because it catches sustained incidents while filtering spikes.
    anomaly_vote_n: int = 3  # lookback windows
    anomaly_vote_m: int = 2  # trigger if >= m of last n windows are above k_on
    clear_vote_n: int = 3    # lookback windows
    clear_vote_m: int = 2    # clear if >= m of last n windows are below k_off

    # Back-compat (deprecated): strict consecutive windows.
    # If you set these via env, they will override vote-based persistence.
    min_consecutive_anomaly_windows: int = 0
    min_consecutive_clear_windows: int = 0
    percentile: float = 99.5
    rolling_stats_alpha: float = 0.01  # EMA smoothing for recon error mean/var
    freeze_stats_on_anomaly: bool = True  # keep baseline stable by not adapting during anomalies

    # Alerts
    alert_cooldown_s: int = 30

    # Storage
    db_path: str = str(Path(__file__).resolve().parents[2] / "backend" / "storage" / "signalsentry.sqlite")


DEFAULT_CONFIG = Config()



