# Architecture

## Design goals

1. **Operate against a false-positive budget.** SOC capacity is finite; the system is tuned to a number of tolerable false alarms, not to a headline accuracy.
2. **Cover unknown attacks without paging people for them.** Novel behaviour goes to a separate review tier.
3. **No surprises between training and serving.** Identical feature code, a persisted artifact bundling model, thresholds and drift reference.
4. **Be monitorable.** Drift and score distributions are first-class outputs.

## Components

| Component | Responsibility |
|---|---|
| `data.py` | Produces labelled flows: synthetic generator or CIC-IDS CSV loader mapped to one internal schema (21 raw features). |
| `features.py` | `FlowFeaturizer`: log transforms for heavy-tailed fields plus engineered signals: packet and byte direction ratios, SYN/RST per packet, inter-arrival coefficient of variation (beaconing regularity), idle share, port class. |
| `models.py` | `ThreatDetector`: Random Forest over families (benign plus attacks) and an Isolation Forest fitted on benign flows only. |
| `train.py` | Stratified train / validation / test split; fit; calibrate both thresholds on validation; evaluate on test; persist artifact and reports. |
| `evaluate.py` | Metrics, per-family recall, projected precision at lower prevalence, zero-day recall, latency. |
| `drift.py` | PSI against decile bins stored at training time. |
| `api.py` | Stateless FastAPI service; loads the artifact lazily; validates input; emits JSON log lines per batch. |

## Scoring logic

```
p_attack = 1 - P(benign)                      # Random Forest
anomaly  = clip((ECDF_benign(raw_iso) - 0.95) / 0.05, 0, 1)   # 0 for ordinary traffic, 1 for extreme outliers
score    = max(p_attack, anomaly_weight * anomaly)
alert    = score >= alert_threshold           # calibrated to max_fpr on validation
review   = not alert and anomaly >= review_threshold   # calibrated to review_fpr on validation
```

The isolation score is converted through the empirical distribution of *benign training* scores, so "anomaly = 0.9" has a concrete meaning: more unusual than roughly 99.5% of benign flows.

### Why two thresholds

A single threshold forces one trade-off on two very different detectors. Measured here, the anomaly detector alone finds about 10% of the unseen family at a 0.1% false-positive rate but about 60% at 1%. Paging on the 1% setting would swamp analysts; ignoring it would waste the only defence against unknown attacks. Splitting into alert and review tiers lets each run at its own budget.

## Data flow at serving time

```
POST /score -> pydantic validation -> derive rate fields if absent -> FlowFeaturizer
            -> RF proba + IsolationForest score -> blend -> disposition + severity -> JSON
```

Severity (alerts only): `critical` if score >= 0.9, `high` if >= 0.75, else `medium`.

## Monitoring and retraining

- `POST /drift` or `threatdetect drift` compares live flows to the training reference. PSI thresholds default to 0.10 (warn) and 0.25 (alert).
- Suggested production loop: score continuously; run drift daily on a sample; on alert, retrain on recent traffic with analyst-confirmed labels, re-check the quality gate, then promote the new artifact.

## Scaling notes

The service is stateless and CPU-bound (about 11.7k flows/s in the build sandbox), so horizontal scaling behind a load balancer is straightforward. For streaming ingestion, put the scorer behind Kafka or a similar queue and call `/score` in batches of a few thousand flows. For higher throughput, export the Random Forest to ONNX or move scoring to a compiled runtime.

## What would come next in a real deployment

- Host and session-level aggregation (scans, slow brute force, beacon periodicity across flows).
- Analyst feedback loop: confirmed alerts and false positives written back as labels.
- Model registry with versioned artifacts, shadow deployment and rollback.
- Explainability per alert (for example SHAP values) for faster triage.
- Adversarial robustness testing and poisoning defences.
