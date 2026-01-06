-- Raw metric events
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp TEXT NOT NULL,
  service TEXT NOT NULL,
  cpu REAL NOT NULL,
  mem REAL NOT NULL,
  req_rate REAL NOT NULL,
  p95_latency REAL NOT NULL,
  error_rate REAL NOT NULL,
  db_latency REAL NOT NULL,
  queue_depth REAL NOT NULL
);

-- Scoring outputs
CREATE TABLE IF NOT EXISTS scores (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp TEXT NOT NULL,
  service TEXT NOT NULL,
  recon_error REAL NOT NULL,
  anomaly_score REAL NOT NULL,
  is_anomaly INTEGER NOT NULL,
  top_features_json TEXT,
  inference_ms REAL
);

-- Alerts (subset of anomalies with cooldown)
CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp TEXT NOT NULL,
  service TEXT NOT NULL,
  anomaly_score REAL NOT NULL,
  top_features_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_service_ts ON events(service, timestamp);
CREATE INDEX IF NOT EXISTS idx_scores_service_ts ON scores(service, timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_service_ts ON alerts(service, timestamp);



