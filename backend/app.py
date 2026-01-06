from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any, Deque, Optional

import numpy as np
import pandas as pd
import uvicorn
from fastapi import BackgroundTasks, FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Allow running this file directly (e.g. `python backend/app.py`) by ensuring repo root is on sys.path.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.model.scoring import RollingStats, score_window
from backend.model.train import load_model, load_standardizer, train_from_dataframe
from backend.storage import db as dbmod
from backend.stream_simulator import MetricsSimulator, SimulatorConfig
from backend.utils.config import DEFAULT_CONFIG, Config
from backend.utils.data import FEATURE_COLUMNS, load_metrics_csv


class TrainRequest(BaseModel):
    minutes: int = Field(default=10, ge=1, le=240)
    csv_path: Optional[str] = None
    epochs: int = Field(default=5, ge=1, le=200)
    batch_size: int = Field(default=64, ge=8, le=1024)
    service: Optional[str] = None


class PredictRequest(BaseModel):
    window: list[dict[str, Any]]


def build_app(cfg: Config) -> FastAPI:
    app = FastAPI(title="SignalSentry", version="0.1.0")

    # Storage
    schema_path = str(Path(__file__).resolve().parent / "storage" / "schema.sql")
    conn = dbmod.connect(cfg.db_path)
    dbmod.init_db(conn, schema_path=schema_path)

    # Model state (lazy loaded)
    model_holder: dict[str, Any] = {"model": None, "standardizer": None}
    stats_by_service: dict[str, RollingStats] = {}
    buffers: dict[str, Deque[np.ndarray]] = {}
    last_alert_time: dict[str, float] = {}

    # Simulator
    sim = MetricsSimulator(
        SimulatorConfig(
            period_s=cfg.simulator_period_s,
            anomalies_enabled=cfg.anomalies_enabled,
            anomaly_prob=cfg.anomaly_prob,
            seed=cfg.simulator_seed,
        )
    )

    # Frontend templates (served as plain HTML)
    tpl_path = Path(__file__).resolve().parents[1] / "frontend" / "templates"
    static_path = Path(__file__).resolve().parents[1] / "frontend" / "static"
    if static_path.exists():
        app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (tpl_path / "index.html").read_text(encoding="utf-8")

    def ensure_model_loaded() -> bool:
        if model_holder["model"] is not None and model_holder["standardizer"] is not None:
            return True
        artifacts_dir = cfg.model_dir
        try:
            model_holder["model"] = load_model(artifacts_dir)
            model_holder["standardizer"] = load_standardizer(str(Path(artifacts_dir) / "standardizer.json"))
            return True
        except Exception:
            return False

    async def run_training(req: TrainRequest) -> dict[str, Any]:
        if req.csv_path:
            df = load_metrics_csv(req.csv_path)
        else:
            # generate normal data via simulator with anomalies disabled
            normal_sim = MetricsSimulator(SimulatorConfig(period_s=cfg.simulator_period_s, anomalies_enabled=False))
            rows: list[dict[str, Any]] = []
            total_s = int(req.minutes * 60)
            for _ in range(total_s):
                rows.extend(normal_sim.tick())
            df = pd.DataFrame(rows)

        artifacts = train_from_dataframe(
            df=df,
            artifacts_dir=cfg.model_dir,
            window_size=cfg.window_size,
            epochs=req.epochs,
            batch_size=req.batch_size,
            service=req.service,
        )
        # force reload
        model_holder["model"] = None
        model_holder["standardizer"] = None
        ensure_model_loaded()
        return artifacts

    @app.post("/train")
    async def train(req: TrainRequest, background: BackgroundTasks) -> dict[str, Any]:
        # For demo: run synchronously (still async endpoint). If you want background, flip this.
        artifacts = await run_training(req)
        return {"status": "ok", "artifacts": artifacts}

    @app.post("/predict")
    async def predict(req: PredictRequest) -> dict[str, Any]:
        if not ensure_model_loaded():
            return {"status": "error", "error": "Model not trained yet. Call /train first."}
        model = model_holder["model"]
        standardizer = model_holder["standardizer"]
        if len(req.window) != cfg.window_size:
            return {"status": "error", "error": f"Expected window of size {cfg.window_size}"}
        window = np.asarray([[float(row[c]) for c in FEATURE_COLUMNS] for row in req.window], dtype=np.float32)
        stats = RollingStats()
        result = score_window(model, standardizer, stats=stats, cfg=cfg, window_raw=window)
        return {"status": "ok", "result": result}

    @app.get("/alerts")
    async def alerts(limit: int = 20) -> dict[str, Any]:
        rows = dbmod.fetch_recent_alerts(conn, limit=limit)
        return {
            "alerts": [
                {
                    "id": r.id,
                    "timestamp": r.timestamp,
                    "service": r.service,
                    "anomaly_score": r.anomaly_score,
                    "top_features": r.top_features,
                }
                for r in rows
            ]
        }

    @app.websocket("/stream")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        # Model may be trained after a websocket client connects; refresh model handles during the stream.
        model = None
        standardizer = None

        while True:
            t_tick = time.perf_counter()
            ensure_model_loaded()
            model = model_holder["model"]
            standardizer = model_holder["standardizer"]
            events = sim.tick()
            for e in events:
                dbmod.insert_event(conn, e)
                service = str(e["service"])
                vec = np.asarray([float(e[c]) for c in FEATURE_COLUMNS], dtype=np.float32)
                buf = buffers.setdefault(service, deque(maxlen=cfg.max_buffer_size))
                buf.append(vec)
                result = None
                alert = None

                if model is not None and standardizer is not None and len(buf) >= cfg.window_size:
                    window = np.stack(list(buf)[-cfg.window_size :], axis=0)
                    stats = stats_by_service.setdefault(service, RollingStats())
                    result = score_window(model, standardizer, stats=stats, cfg=cfg, window_raw=window)

                    dbmod.insert_score(
                        conn,
                        {
                            "timestamp": e["timestamp"],
                            "service": service,
                            "recon_error": result["recon_error"],
                            "anomaly_score": result["anomaly_score"],
                            "is_anomaly": result["is_anomaly"],
                            "top_features": result["top_features"],
                            "inference_ms": result["inference_ms"],
                        },
                    )

                    if result["is_anomaly"]:
                        now = time.time()
                        last = last_alert_time.get(service, 0.0)
                        if now - last >= cfg.alert_cooldown_s:
                            last_alert_time[service] = now
                            alert = {
                                "timestamp": e["timestamp"],
                                "service": service,
                                "anomaly_score": result["anomaly_score"],
                                "top_features": result["top_features"],
                            }
                            dbmod.insert_alert(conn, alert)

                await ws.send_text(json.dumps({"event": e, "result": result, "alert": alert}))

            # keep approx period
            elapsed = time.perf_counter() - t_tick
            sleep_s = max(0.0, cfg.simulator_period_s - elapsed)
            await asyncio.sleep(sleep_s)

    return app


def main() -> None:
    def _env_float(name: str) -> Optional[float]:
        v = os.environ.get(name)
        if v is None or v == "":
            return None
        try:
            return float(v)
        except ValueError:
            raise SystemExit(f"Invalid {name}={v!r}; expected a float")

    def _env_int(name: str) -> Optional[int]:
        v = os.environ.get(name)
        if v is None or v == "":
            return None
        try:
            return int(v)
        except ValueError:
            raise SystemExit(f"Invalid {name}={v!r}; expected an int")

    def _env_bool(name: str) -> Optional[bool]:
        v = os.environ.get(name)
        if v is None or v == "":
            return None
        s = v.strip().lower()
        if s in {"1", "true", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "no", "n", "off"}:
            return False
        raise SystemExit(f"Invalid {name}={v!r}; expected a bool (true/false)")

    cfg = DEFAULT_CONFIG
    db_path = os.environ.get("SIGNALSENTRY_DB_PATH")
    if db_path:
        cfg = replace(cfg, db_path=db_path)

    # Optional knobs for demoing anomalies
    # Back-compat: SIGNALSENTRY_ZSCORE_K sets k_on and derives k_off.
    zscore_k = _env_float("SIGNALSENTRY_ZSCORE_K")
    if zscore_k is not None:
        cfg = replace(cfg, zscore_k_on=zscore_k, zscore_k_off=max(0.0, zscore_k - 0.5))

    zscore_k_on = _env_float("SIGNALSENTRY_ZSCORE_K_ON")
    if zscore_k_on is not None:
        cfg = replace(cfg, zscore_k_on=zscore_k_on)

    zscore_k_off = _env_float("SIGNALSENTRY_ZSCORE_K_OFF")
    if zscore_k_off is not None:
        cfg = replace(cfg, zscore_k_off=zscore_k_off)

    min_anom = _env_int("SIGNALSENTRY_MIN_ANOMALY_WINDOWS")
    if min_anom is not None:
        # Deprecated strict consecutive mode (disables vote mode if set)
        cfg = replace(cfg, min_consecutive_anomaly_windows=min_anom)

    min_clear = _env_int("SIGNALSENTRY_MIN_CLEAR_WINDOWS")
    if min_clear is not None:
        # Deprecated strict consecutive mode (disables vote mode if set)
        cfg = replace(cfg, min_consecutive_clear_windows=min_clear)

    vote_n = _env_int("SIGNALSENTRY_ANOMALY_VOTE_N")
    if vote_n is not None:
        cfg = replace(cfg, anomaly_vote_n=vote_n)

    vote_m = _env_int("SIGNALSENTRY_ANOMALY_VOTE_M")
    if vote_m is not None:
        cfg = replace(cfg, anomaly_vote_m=vote_m)

    clear_vote_n = _env_int("SIGNALSENTRY_CLEAR_VOTE_N")
    if clear_vote_n is not None:
        cfg = replace(cfg, clear_vote_n=clear_vote_n)

    clear_vote_m = _env_int("SIGNALSENTRY_CLEAR_VOTE_M")
    if clear_vote_m is not None:
        cfg = replace(cfg, clear_vote_m=clear_vote_m)

    anomaly_prob = _env_float("SIGNALSENTRY_ANOMALY_PROB")
    if anomaly_prob is not None:
        cfg = replace(cfg, anomaly_prob=anomaly_prob)

    anomalies_enabled = _env_bool("SIGNALSENTRY_ANOMALIES_ENABLED")
    if anomalies_enabled is not None:
        cfg = replace(cfg, anomalies_enabled=anomalies_enabled)

    simulator_seed = _env_int("SIGNALSENTRY_SIMULATOR_SEED")
    if simulator_seed is not None:
        cfg = replace(cfg, simulator_seed=simulator_seed)

    app = build_app(cfg)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()



