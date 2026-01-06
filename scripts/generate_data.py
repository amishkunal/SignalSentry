from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# Allow running this file directly (e.g. `python scripts/generate_data.py`) from any CWD.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.stream_simulator import MetricsSimulator, SimulatorConfig


@dataclass(frozen=True)
class GenerateConfig:
    out_dir: str
    minutes_normal: int = 15
    minutes_with_incidents: int = 20
    period_s: float = 1.0


def iso_at(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def generate_normal(cfg: GenerateConfig) -> pd.DataFrame:
    sim = MetricsSimulator(SimulatorConfig(period_s=cfg.period_s, anomalies_enabled=False))
    rows: list[dict[str, Any]] = []
    for _ in range(cfg.minutes_normal * 60):
        rows.extend(sim.tick())
    df = pd.DataFrame(rows)
    return df.drop(columns=["sim_injected_cause"], errors="ignore")


def generate_with_incidents(cfg: GenerateConfig) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    # We’ll use the simulator’s anomaly injections but also produce explicit incident intervals.
    sim = MetricsSimulator(SimulatorConfig(period_s=cfg.period_s, anomalies_enabled=True, anomaly_prob=0.06))
    start_dt = datetime.now(timezone.utc)

    rows: list[dict[str, Any]] = []
    incidents: list[dict[str, str]] = []

    # Create 2 incident intervals with elevated anomaly probability.
    total_ticks = cfg.minutes_with_incidents * 60
    incident_windows = [
        (int(total_ticks * 0.25), int(total_ticks * 0.35)),
        (int(total_ticks * 0.70), int(total_ticks * 0.82)),
    ]

    for i in range(total_ticks):
        # Slightly increase anomaly probability during incident windows
        in_incident = any(a <= i <= b for (a, b) in incident_windows)
        sim.cfg.anomaly_prob = 0.14 if in_incident else 0.02
        batch = sim.tick()
        # Override timestamps so CSV is stable-ish for backtest
        ts = iso_at(start_dt + timedelta(seconds=i))
        for r in batch:
            r["timestamp"] = ts
        rows.extend(batch)

    for (a, b) in incident_windows:
        incidents.append(
            {
                "start": iso_at(start_dt + timedelta(seconds=a)),
                "end": iso_at(start_dt + timedelta(seconds=b)),
            }
        )

    df = pd.DataFrame(rows)
    # Provide optional label column derived from incident intervals (1 if inside any interval)
    def is_labeled_incident(ts: str) -> int:
        t = datetime.fromisoformat(ts)
        for inc in incidents:
            if datetime.fromisoformat(inc["start"]) <= t <= datetime.fromisoformat(inc["end"]):
                return 1
        return 0

    df["label"] = df["timestamp"].map(is_labeled_incident)
    return df.drop(columns=["sim_injected_cause"], errors="ignore"), incidents


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = GenerateConfig(out_dir=str(out_dir))
    df_n = generate_normal(cfg)
    df_i, incidents = generate_with_incidents(cfg)

    (out_dir / "sample_normal.csv").write_text(df_n.to_csv(index=False), encoding="utf-8")
    (out_dir / "sample_with_incidents.csv").write_text(df_i.to_csv(index=False), encoding="utf-8")
    (out_dir / "incidents.json").write_text(json.dumps(incidents, indent=2), encoding="utf-8")

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    print(f"Wrote: {out_dir/'sample_normal.csv'}")
    print(f"Wrote: {out_dir/'sample_with_incidents.csv'}")
    print(f"Wrote: {out_dir/'incidents.json'}")


if __name__ == "__main__":
    main()



