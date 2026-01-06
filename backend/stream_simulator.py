from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator, Optional

import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SimulatorConfig:
    services: tuple[str, ...] = ("checkout", "search", "payments")
    period_s: float = 1.0
    seed: int = 7
    anomalies_enabled: bool = True
    anomaly_prob: float = 0.02  # per tick per service


class MetricsSimulator:
    def __init__(self, cfg: SimulatorConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self._t = 0
        self._state = {s: self._init_state() for s in cfg.services}

    def _init_state(self) -> dict[str, float]:
        return {
            "cpu": 0.35 + 0.05 * self.rng.random(),
            "mem": 0.55 + 0.05 * self.rng.random(),
            "req_rate": 120 + 10 * self.rng.random(),
            "p95_latency": 180 + 20 * self.rng.random(),
            "error_rate": 0.01 + 0.002 * self.rng.random(),
            "db_latency": 40 + 5 * self.rng.random(),
            "queue_depth": 20 + 3 * self.rng.random(),
        }

    def _step_base(self, s: dict[str, float]) -> None:
        # Small random walk + weak coupling
        s["req_rate"] = max(1.0, s["req_rate"] * (1.0 + self.rng.gauss(0, 0.01)))
        s["cpu"] = float(np.clip(s["cpu"] + 0.0015 * (s["req_rate"] / 200.0) + self.rng.gauss(0, 0.01), 0.02, 0.98))
        s["mem"] = float(np.clip(s["mem"] + self.rng.gauss(0, 0.006), 0.05, 0.98))
        s["db_latency"] = max(5.0, s["db_latency"] * (1.0 + self.rng.gauss(0, 0.01)))
        s["queue_depth"] = max(0.0, s["queue_depth"] + 0.2 * (s["db_latency"] / 50.0) + self.rng.gauss(0, 0.8))
        s["p95_latency"] = max(10.0, 110.0 + 0.8 * s["db_latency"] + 0.6 * s["queue_depth"] + self.rng.gauss(0, 5.0))
        s["error_rate"] = float(np.clip(s["error_rate"] + 0.0005 * (s["p95_latency"] / 500.0) + self.rng.gauss(0, 0.0008), 0.0, 0.2))

    def _inject_anomaly(self, s: dict[str, float]) -> Optional[str]:
        # Pick a plausible root-cause axis
        cause = self.rng.choice(["db_latency", "queue_depth", "error_rate", "cpu"])
        if cause == "db_latency":
            s["db_latency"] *= 1.8 + 0.4 * self.rng.random()
            s["queue_depth"] += 20 + 10 * self.rng.random()
            s["p95_latency"] += 120 + 60 * self.rng.random()
        elif cause == "queue_depth":
            s["queue_depth"] += 60 + 20 * self.rng.random()
            s["p95_latency"] += 100 + 40 * self.rng.random()
        elif cause == "error_rate":
            s["error_rate"] = float(np.clip(s["error_rate"] + 0.05 + 0.03 * self.rng.random(), 0.0, 1.0))
            s["p95_latency"] += 70 + 20 * self.rng.random()
        elif cause == "cpu":
            s["cpu"] = float(np.clip(s["cpu"] + 0.35 + 0.1 * self.rng.random(), 0.0, 1.0))
            s["p95_latency"] += 50 + 30 * self.rng.random()
        return cause

    def tick(self) -> list[dict[str, object]]:
        self._t += 1
        out: list[dict[str, object]] = []
        ts = utc_now_iso()
        for service in self.cfg.services:
            s = self._state[service]
            self._step_base(s)
            injected = None
            if self.cfg.anomalies_enabled and (self.rng.random() < self.cfg.anomaly_prob):
                injected = self._inject_anomaly(s)
            out.append(
                {
                    "timestamp": ts,
                    "service": service,
                    "cpu": float(s["cpu"]),
                    "mem": float(s["mem"]),
                    "req_rate": float(s["req_rate"]),
                    "p95_latency": float(s["p95_latency"]),
                    "error_rate": float(s["error_rate"]),
                    "db_latency": float(s["db_latency"]),
                    "queue_depth": float(s["queue_depth"]),
                    "sim_injected_cause": injected,  # used only for synthetic datasets/debug
                }
            )
        return out

    def stream(self) -> Iterator[list[dict[str, object]]]:
        while True:
            yield self.tick()



