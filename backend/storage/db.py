from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class AlertRow:
    id: int
    timestamp: str
    service: str
    anomaly_score: float
    top_features: list[list[Any]] | None


def connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection, schema_path: str) -> None:
    schema = Path(schema_path).read_text(encoding="utf-8")
    conn.executescript(schema)
    conn.commit()


def insert_event(conn: sqlite3.Connection, event: dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT INTO events(timestamp, service, cpu, mem, req_rate, p95_latency, error_rate, db_latency, queue_depth)
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event["timestamp"],
            event["service"],
            float(event["cpu"]),
            float(event["mem"]),
            float(event["req_rate"]),
            float(event["p95_latency"]),
            float(event["error_rate"]),
            float(event["db_latency"]),
            float(event["queue_depth"]),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_score(
    conn: sqlite3.Connection,
    row: dict[str, Any],
) -> int:
    cur = conn.execute(
        """
        INSERT INTO scores(timestamp, service, recon_error, anomaly_score, is_anomaly, top_features_json, inference_ms)
        VALUES(?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["timestamp"],
            row["service"],
            float(row["recon_error"]),
            float(row["anomaly_score"]),
            1 if bool(row["is_anomaly"]) else 0,
            json.dumps(row.get("top_features")) if row.get("top_features") is not None else None,
            float(row["inference_ms"]) if row.get("inference_ms") is not None else None,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_alert(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT INTO alerts(timestamp, service, anomaly_score, top_features_json)
        VALUES(?, ?, ?, ?)
        """,
        (
            row["timestamp"],
            row["service"],
            float(row["anomaly_score"]),
            json.dumps(row.get("top_features")) if row.get("top_features") is not None else None,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def fetch_recent_alerts(conn: sqlite3.Connection, limit: int = 20) -> list[AlertRow]:
    cur = conn.execute(
        """
        SELECT id, timestamp, service, anomaly_score, top_features_json
        FROM alerts
        ORDER BY id DESC
        LIMIT ?
        """,
        (int(limit),),
    )
    rows: list[AlertRow] = []
    for r in cur.fetchall():
        top_features = json.loads(r["top_features_json"]) if r["top_features_json"] else None
        rows.append(
            AlertRow(
                id=int(r["id"]),
                timestamp=str(r["timestamp"]),
                service=str(r["service"]),
                anomaly_score=float(r["anomaly_score"]),
                top_features=top_features,
            )
        )
    return rows


def fetch_latest_event_ts(conn: sqlite3.Connection, service: str) -> Optional[str]:
    cur = conn.execute(
        "SELECT timestamp FROM events WHERE service=? ORDER BY id DESC LIMIT 1",
        (service,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    return str(row["timestamp"])



