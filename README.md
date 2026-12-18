<<<<<<< HEAD
# ThreatDetect: AI Network Threat Detection

A production-style machine-learning system that scores network flows for malicious behaviour. It covers the whole lifecycle: data ingestion, feature engineering, training, threshold calibration against a false-positive budget, evaluation, a scoring API, drift monitoring, tests, Docker and CI.

> **Read this first.** The bundled results come from a *synthetic* flow generator, because public datasets cannot be downloaded in the environment this was built in. Known-attack metrics on synthetic data are optimistic and are **not** a claim about real-world performance. The pipeline accepts CIC-IDS2017-style CSVs (`data.source: csv`); run it on real data before drawing conclusions. See [Limitations](#limitations).

## What it does

```
flows (CSV / API)  ->  feature engineering  ->  ┌ supervised family classifier (Random Forest) ┐
                                                 └ unsupervised anomaly detector (Isolation Forest, benign-only) ┘
                                                              |
                                        risk score = max(p_attack, w * anomaly)
                                                              |
                          ┌───────────── alert tier (high fidelity, FPR-budgeted) ─────────────┐
                          └──── review tier (unusual, goes to hunting queue, not a pager) ─────┘
```

- **Known attacks**: DoS, port scan, brute force, botnet C2 beaconing, data exfiltration, with a predicted family for triage.
- **Unknown attacks**: the anomaly detector is trained on benign traffic only, so behaviour unlike anything normal is surfaced even if it matches no known family.
- **Operational thresholds**: the alert threshold is chosen on *validation* data as the highest recall within a false-positive budget (default 0.1%), never tuned on the test set.
- **Drift monitoring**: Population Stability Index per feature against the training reference, with ok / warn / alert status.

## Quick start

```bash
pip install -e ".[api,dev]"
threatdetect train                 # ~10 s; writes models/, reports/report.md, reports/metrics.json
python -m pytest                   # 29 tests
threatdetect serve                 # http://localhost:8000/docs
```

Score a file or check drift from the command line:

```bash
threatdetect score flows.csv --output scored.csv     # adds score, disposition, predicted_family
threatdetect drift live_flows.csv                    # PSI report vs training reference
```

Call the API:

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{"flows":[{
  "dst_port":80,"protocol":6,"duration":0.14,"fwd_packets":45,"bwd_packets":0,
  "fwd_bytes":3100,"bwd_bytes":30,"pkt_len_mean":70,"pkt_len_std":9,"iat_mean":0.003,
  "iat_std":0.001,"syn_flags":9,"ack_flags":2,"rst_flags":1,"fin_flags":0,"psh_flags":0,
  "init_win_fwd":512,"active_mean":0.1,"idle_mean":0}]}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness, reports `model_missing` if no artifact |
| `GET /model-info` | version, thresholds, classes, test metrics |
| `POST /score` | up to 10,000 flows; returns score, `disposition` (alert / review / benign), severity, family |
| `POST /drift` | PSI drift report for a batch (needs at least 200 flows) |

## Results (synthetic data, held-out test set of 12,000 flows)

| Metric | Value |
|---|---|
| Precision / recall / F1 | 0.998 / 0.997 / 0.998 |
| False-positive rate | 0.028% |
| Review-queue load | 0.74% of benign flows |
| Projected precision at 1% attack share | 0.973 |
| Projected precision at 0.1% attack share | 0.779 |
| Zero-day recall, alert tier only | 6.1% |
| Zero-day recall, alert + review tier | 65.2% |
| Throughput (single process, this sandbox) | ~11,700 flows/s |

Two honest points about these numbers:

1. **Zero-day coverage is a trade-off, not a free lunch.** At a strict alert budget the anomaly detector catches little of an unseen family; the review tier recovers most of it at the cost of analyst workload. That is why the system has two tiers.
2. **Precision falls with attack rarity.** On real networks attacks are far below 12% of flows, so the report projects precision at lower prevalence. The false-positive budget, not precision, is the quantity to size a SOC against.

Full tables are generated into `reports/report.md` on every training run.

## Project layout

```
src/threatdetect/
  data.py        synthetic generator (6 behaviour families) + CIC-IDS CSV loader
  features.py    shared train/serve feature engineering (no skew)
  models.py      two-stage detector, dispositions, FPR-budget threshold selection
  train.py       split -> fit -> calibrate -> evaluate -> persist -> report
  evaluate.py    metrics, per-family recall, zero-day recall, latency
  drift.py       PSI drift monitoring
  api.py         FastAPI scoring service (validated input, JSON logs)
  cli.py         train | score | drift | serve
configs/default.yaml   all hyperparameters, budgets and drift thresholds
tests/                 29 tests: data, features, models, drift, API, CLI
scripts/quality_gate.py  CI gate on model quality
docs/                  ARCHITECTURE.md, MODEL_CARD.md
```

## Using real data

1. Download CIC-IDS2017 (or CSE-CIC-IDS2018) CSVs and concatenate them into one file.
2. Set `data.source: csv` and `data.csv_path` in `configs/default.yaml`.
3. Run `threatdetect train`. The loader maps CIC column names, strips whitespace, and drops rows with infinities or NaNs. Attack families come from the `Label` column; the classifier trains on whatever labels are present.

Expect lower numbers than the synthetic ones. Adjust `threshold.max_fpr` and the quality gate in `scripts/quality_gate.py` to the results you actually see.

## Engineering practices included

- **No train/serve skew**: one featurizer is used for both, with a test that a row scores identically alone or in a batch.
- **Honest evaluation**: thresholds fit on validation only; stratified splits; zero-day family held out of training entirely.
- **Input validation**: strict Pydantic schema, batch size limit, 503 when no model is loaded.
- **CI** (`.github/workflows/ci.yml`): lint and format, tests on Python 3.10 to 3.13, a model-quality gate that fails the build on regression, and a Docker build.
- **Container**: multi-stage, non-root, healthcheck. The image trains a demo model at build time; in production, ship a vetted versioned artifact instead.

## Limitations

- Results are on synthetic data. Real traffic is messier, and attackers adapt.
- The supervised model only knows the families it was trained on; unseen families depend on the weaker anomaly tier.
- Flow-level features cannot see inside encrypted payloads or correlate across flows (for example, a scan that spans thousands of flows is scored one flow at a time). A production system would add host/session aggregation.
- Models are not hardened against adversarial evasion or training-data poisoning. Treat this as one detection layer, not a replacement for signature rules, EDR, or human analysts.
- The Dockerfile has not been built in the authoring environment (no Docker daemon was available); the Python code, tests and live API were run.

See `docs/MODEL_CARD.md` for intended use and risks.
=======
# ai-cybersecurity-detection
An Advanced AI-Powered Cybersecurity Threat Detection System that combines Machine Learning, real-time network traffic monitoring, and anomaly detection to identify, analyze, and prevent potential cyber threats. Supports dataset-based analysis and live monitoring with automated threat classification, alerts, and security insights.
>>>>>>> 2295c2044e31207e21d2734776bb1023716a078b
