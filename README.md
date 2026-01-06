## SignalSentry

Real-time streaming anomaly detection for multivariate service metrics with root-cause explanations and automated alert backtesting.

### Repo layout

```
backend/
frontend/
data/
reports/
scripts/
```

### Quickstart (local)

- Create venv + install deps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Generate sample data:

```bash
python scripts/generate_data.py
```

- Start backend (API + websocket + dashboard):

```bash
python backend/app.py
```

- Train the model (required for anomaly scores/alerts):

- Open `http://localhost:8000/docs` and run `POST /train`, or:

```bash
curl -sS -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"minutes":10,"epochs":5,"batch_size":64}'
```

- (Optional) make anomalies easier to see during the live demo:

```bash
export SIGNALSENTRY_ANOMALY_PROB=0.10
export SIGNALSENTRY_ZSCORE_K=2.0
python backend/app.py
```

- (Optional) reduce alert spam (real ML engineer knobs):

```bash
# Hysteresis: trigger at k_on, clear at k_off (prevents flapping)
export SIGNALSENTRY_ZSCORE_K_ON=3.0
export SIGNALSENTRY_ZSCORE_K_OFF=2.5

# Persistence (vote rule): trigger if M of last N windows are anomalous
export SIGNALSENTRY_ANOMALY_VOTE_N=3
export SIGNALSENTRY_ANOMALY_VOTE_M=2

python backend/app.py
```

- Backtest:

```bash
python scripts/backtest.py --csv data/sample_with_incidents.csv --incidents data/incidents.json
```

### System diagram

Simulator/CSV -> windowing/normalization -> TF autoencoder -> scoring/threshold -> alerts + explanations -> websocket/dashboard + DB persistence.

### Why this is ML engineering

- Streaming windowing, online scoring/thresholding, explainability via per-feature reconstruction error, and backtesting with incident intervals.

### Evaluation metrics (backtesting)

This repo includes a backtest script that produces resume-friendly metrics and a JSON report:

- **precision / recall**: using incident intervals as “ground truth” and alerts as detections
- **false_alerts_per_hour**: how noisy the detector is over the dataset timespan
- **mean_ttd_seconds**: mean time-to-detect (first alert inside each incident interval)
- **PR curve**: precision/recall at multiple thresholds

Run:

```bash
python scripts/generate_data.py
python scripts/backtest.py --csv data/sample_with_incidents.csv --incidents data/incidents.json
cat reports/latest_report.json
```
