from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tensorflow import keras

from .autoencoder import AutoencoderConfig, build_lstm_autoencoder
from ..utils.data import FEATURE_COLUMNS, Standardizer, fit_standardizer, make_windows


def save_standardizer(path: str, std: Standardizer) -> None:
    payload = {"mean": std.mean_.tolist(), "std": std.std_.tolist(), "feature_names": std.feature_names}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_standardizer(path: str) -> Standardizer:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return Standardizer(
        mean_=np.asarray(payload["mean"], dtype=np.float32),
        std_=np.asarray(payload["std"], dtype=np.float32),
        feature_names=list(payload["feature_names"]),
    )


def train_from_dataframe(
    df: pd.DataFrame,
    artifacts_dir: str,
    window_size: int,
    epochs: int = 5,
    batch_size: int = 64,
    service: Optional[str] = None,
) -> dict:
    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)
    if service is not None:
        df = df[df["service"] == service].copy()
    df = df.sort_values("timestamp")
    std = fit_standardizer(df)
    x = std.transform(df.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    windows = make_windows(x, window_size=window_size)
    if windows.shape[0] == 0:
        raise ValueError(f"Not enough rows to create windows of size {window_size}")

    cfg = AutoencoderConfig(window_size=window_size, n_features=len(FEATURE_COLUMNS))
    model = build_lstm_autoencoder(cfg)
    history = model.fit(
        windows,
        windows,
        validation_split=0.1,
        epochs=int(epochs),
        batch_size=int(batch_size),
        verbose=1,
    )

    model_path = str(Path(artifacts_dir) / "autoencoder.keras")
    scaler_path = str(Path(artifacts_dir) / "standardizer.json")
    meta_path = str(Path(artifacts_dir) / "metadata.json")

    model.save(model_path)
    save_standardizer(scaler_path, std)
    Path(meta_path).write_text(
        json.dumps(
            {
                "autoencoder_config": asdict(cfg),
                "feature_columns": FEATURE_COLUMNS,
                "window_size": window_size,
                "service": service,
                "epochs": epochs,
                "batch_size": batch_size,
                "final_loss": float(history.history["loss"][-1]),
                "final_val_loss": float(history.history.get("val_loss", [np.nan])[-1]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {"model_path": model_path, "standardizer_path": scaler_path, "metadata_path": meta_path}


def load_model(artifacts_dir: str) -> keras.Model:
    model_path = Path(artifacts_dir) / "autoencoder.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model artifact: {model_path}")
    return keras.models.load_model(str(model_path))



