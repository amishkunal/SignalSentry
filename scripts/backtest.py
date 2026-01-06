from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# Allow running this file directly (e.g. `python scripts/backtest.py`) from any CWD.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.model.scoring import RollingStats, score_window
from backend.model.train import load_model, load_standardizer, train_from_dataframe
from backend.utils.config import DEFAULT_CONFIG
from backend.utils.data import FEATURE_COLUMNS, fit_standardizer, load_metrics_csv


@dataclass(frozen=True)
class BacktestMetrics:
    precision: float
    recall: float
    false_alerts_per_hour: float
    mean_ttd_seconds: Optional[float]


def parse_incidents(path: str) -> list[tuple[datetime, datetime]]:
    incidents = json.loads(Path(path).read_text(encoding="utf-8"))
    out: list[tuple[datetime, datetime]] = []
    for inc in incidents:
        out.append((datetime.fromisoformat(inc["start"]), datetime.fromisoformat(inc["end"])))
    return out


def in_any_incident(ts: datetime, incidents: list[tuple[datetime, datetime]]) -> bool:
    return any(a <= ts <= b for a, b in incidents)


def first_detection_time(
    incidents: list[tuple[datetime, datetime]],
    alerts: list[tuple[datetime, str, float]],
) -> Optional[float]:
    # Mean time-to-detect: for each incident, find first alert inside interval.
    ttds: list[float] = []
    for (a, b) in incidents:
        det = None
        for (t, _, _) in alerts:
            if a <= t <= b:
                det = t
                break
        if det is not None:
            ttds.append((det - a).total_seconds())
    if not ttds:
        return None
    return float(np.mean(ttds))


def compute_pr_curve(
    scores: list[tuple[datetime, str, float]],
    incidents: list[tuple[datetime, datetime]],
    thresholds: np.ndarray,
    alert_cooldown_s: int,
) -> list[dict[str, float]]:
    curve: list[dict[str, float]] = []
    for thr in thresholds:
        alerts = make_alerts(scores, threshold=float(thr), cooldown_s=alert_cooldown_s)
        tp = sum(1 for (t, _, _) in alerts if in_any_incident(t, incidents))
        fp = len(alerts) - tp
        # A detection counts toward recall if incident has at least one alert.
        detected = 0
        for (a, b) in incidents:
            if any(a <= t <= b for (t, _, _) in alerts):
                detected += 1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = detected / len(incidents) if incidents else 0.0
        curve.append({"threshold": float(thr), "precision": float(precision), "recall": float(recall)})
    return curve


def make_alerts(
    scores: list[tuple[datetime, str, float]],
    threshold: float,
    cooldown_s: int,
) -> list[tuple[datetime, str, float]]:
    """
    Convert dense per-tick anomaly scores into sparse alerts using a per-service cooldown.
    This mirrors how paging/alerting would be configured in production and avoids counting
    every timestep above threshold as a new alert.
    """
    out: list[tuple[datetime, str, float]] = []
    last_by_service: dict[str, datetime] = {}
    for (t, service, s) in scores:
        if s < threshold:
            continue
        last = last_by_service.get(service)
        if last is not None and (t - last).total_seconds() < cooldown_s:
            continue
        last_by_service[service] = t
        out.append((t, service, s))
    return out


def make_alerts_stateful(
    points: list[tuple[datetime, str, bool, float]],
    cooldown_s: int,
) -> list[tuple[datetime, str, float]]:
    """
    Convert per-tick stateful anomaly decisions into sparse alerts:
    - emit an alert only on a rising edge (normal -> anomaly)
    - apply per-service cooldown
    """
    out: list[tuple[datetime, str, float]] = []
    last_by_service: dict[str, datetime] = {}
    prev_state: dict[str, bool] = {}
    for (t, service, is_anom, score) in points:
        was = prev_state.get(service, False)
        prev_state[service] = is_anom
        if not is_anom or was:
            continue
        last = last_by_service.get(service)
        if last is not None and (t - last).total_seconds() < cooldown_s:
            continue
        last_by_service[service] = t
        out.append((t, service, score))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Historical CSV path")
    ap.add_argument("--incidents", default=None, help="Incident intervals JSON (start/end ISO)")
    ap.add_argument("--label-col", default=None, help="Optional label column name (1=incident)")
    ap.add_argument(
        "--thresholds",
        default="0.5,0.6,0.7,0.8,0.9",
        help="Comma-separated anomaly_score thresholds for PR curve (score-thresholded alerts with cooldown)",
    )
    ap.add_argument("--train-normal-csv", default=None, help="Optional normal-only CSV to train model; if omitted, trains on non-incident rows")
    ap.add_argument(
        "--alert-cooldown-s",
        type=int,
        default=DEFAULT_CONFIG.alert_cooldown_s,
        help="Minimum seconds between alerts per service (mirrors backend alert cooldown)",
    )
    ap.add_argument("--k-on", type=float, default=DEFAULT_CONFIG.zscore_k_on, help="Trigger threshold (z > k_on)")
    ap.add_argument("--k-off", type=float, default=DEFAULT_CONFIG.zscore_k_off, help="Clear threshold (z < k_off)")
    ap.add_argument("--vote-n", type=int, default=DEFAULT_CONFIG.anomaly_vote_n, help="Vote lookback N for triggering")
    ap.add_argument("--vote-m", type=int, default=DEFAULT_CONFIG.anomaly_vote_m, help="Vote requirement M for triggering")
    args = ap.parse_args()

    cfg = replace(
        DEFAULT_CONFIG,
        zscore_k_on=float(args.k_on),
        zscore_k_off=float(args.k_off),
        anomaly_vote_n=int(args.vote_n),
        anomaly_vote_m=int(args.vote_m),
    )
    root = Path(__file__).resolve().parents[1]
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_metrics_csv(args.csv).sort_values(["service", "timestamp"])

    # Incident definition
    incidents: list[tuple[datetime, datetime]] = []
    label_col = args.label_col
    if args.incidents:
        incidents = parse_incidents(args.incidents)
    elif label_col and label_col in df.columns:
        # Build intervals per service by contiguous label runs (simplified).
        # For metrics we use union of all services.
        dfx = df.sort_values("timestamp")
        dfx["_ts"] = dfx["timestamp"].map(datetime.fromisoformat)
        dfx["_lab"] = dfx[label_col].astype(int)
        in_run = False
        start = None
        for _, r in dfx.iterrows():
            if r["_lab"] == 1 and not in_run:
                in_run = True
                start = r["_ts"]
            if r["_lab"] == 0 and in_run:
                in_run = False
                incidents.append((start, r["_ts"]))  # type: ignore[arg-type]
        if in_run and start is not None:
            incidents.append((start, dfx["_ts"].iloc[-1]))
    else:
        raise SystemExit("Provide --incidents JSON or --label-col present in CSV")

    # Training data: normal-only
    if args.train_normal_csv:
        df_train = load_metrics_csv(args.train_normal_csv)
    else:
        # Exclude incident rows using intervals.
        dfx = df.copy()
        dfx["_ts"] = dfx["timestamp"].map(datetime.fromisoformat)
        dfx["_is_inc"] = dfx["_ts"].map(lambda t: 1 if in_any_incident(t, incidents) else 0)
        df_train = dfx[dfx["_is_inc"] == 0].drop(columns=["_ts", "_is_inc"], errors="ignore")

    artifacts_dir = str(root / "backend" / "model" / "artifacts")
    train_from_dataframe(
        df=df_train,
        artifacts_dir=artifacts_dir,
        window_size=cfg.window_size,
        epochs=5,
        batch_size=64,
        service=None,
    )
    model = load_model(artifacts_dir)
    standardizer = load_standardizer(str(Path(artifacts_dir) / "standardizer.json"))

    # Score per-service streams (store dense points)
    points: list[tuple[datetime, str, bool, float]] = []
    for service, grp in df.groupby("service"):
        grp = grp.sort_values("timestamp")
        buf: list[np.ndarray] = []
        stats = RollingStats()
        for _, r in grp.iterrows():
            buf.append(np.asarray([float(r[c]) for c in FEATURE_COLUMNS], dtype=np.float32))
            if len(buf) < cfg.window_size:
                continue
            window = np.stack(buf[-cfg.window_size :], axis=0)
            res = score_window(model, standardizer, stats=stats, cfg=cfg, window_raw=window)
            ts = datetime.fromisoformat(str(r["timestamp"]))
            points.append((ts, str(service), bool(res["is_anomaly"]), float(res["anomaly_score"])))

    points.sort(key=lambda x: x[0])

    # PR curve over anomaly_score thresholds (cooldown applied).
    thresholds = np.asarray([float(x) for x in args.thresholds.split(",")], dtype=np.float32)
    dense_scores = [(t, s, score) for (t, s, _, score) in points]
    pr_curve = compute_pr_curve(dense_scores, incidents, thresholds=thresholds, alert_cooldown_s=int(args.alert_cooldown_s))

    # Headline metrics use the stateful detector (hysteresis + persistence) with rising-edge alerts.
    alerts = make_alerts_stateful(points, cooldown_s=int(args.alert_cooldown_s))
    tp = sum(1 for (t, _, _) in alerts if in_any_incident(t, incidents))
    fp = len(alerts) - tp
    detected = 0
    for (a, b) in incidents:
        if any(a <= t <= b for (t, _, _) in alerts):
            detected += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = detected / len(incidents) if incidents else 0.0

    # False alerts per hour: FP divided by total hours in dataset time span.
    t0 = points[0][0] if points else None
    t1 = points[-1][0] if points else None
    hours = ((t1 - t0).total_seconds() / 3600.0) if (t0 and t1 and t1 > t0) else 0.0
    false_per_hour = (fp / hours) if hours > 0 else float("nan")

    mean_ttd = first_detection_time(incidents, alerts)

    metrics = BacktestMetrics(
        precision=float(precision),
        recall=float(recall),
        false_alerts_per_hour=float(false_per_hour),
        mean_ttd_seconds=mean_ttd,
    )

    report = {
        "inputs": {"csv": args.csv, "incidents": args.incidents, "label_col": label_col},
        "config": {
            "window_size": cfg.window_size,
            "k_on": cfg.zscore_k_on,
            "k_off": cfg.zscore_k_off,
            "min_consecutive_anomaly_windows": cfg.min_consecutive_anomaly_windows,
            "alert_cooldown_s": int(args.alert_cooldown_s),
        },
        "metrics": {
            "precision": metrics.precision,
            "recall": metrics.recall,
            "false_alerts_per_hour": metrics.false_alerts_per_hour,
            "mean_ttd_seconds": metrics.mean_ttd_seconds,
        },
        "pr_curve": pr_curve,
    }

    out_path = reports_dir / "latest_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Wrote report: {out_path}")


if __name__ == "__main__":
    main()



