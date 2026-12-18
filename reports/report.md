# Model evaluation report

Data source: **synthetic**; held-out test flows: **12,000** (attack rate 12.0%).

## Headline metrics (test set)

| Metric | Value |
|---|---|
| Precision | 0.9979 |
| Recall | 0.9972 |
| F1 | 0.9976 |
| ROC-AUC | 1.0000 |
| PR-AUC | 0.9998 |
| False-positive rate | 0.0280% |
| False alarms per 100k benign flows | 28 |
| Operating threshold (set on validation) | 0.5955 |

Precision depends on how common attacks are. At the same recall and false-positive rate, projected precision on traffic with a lower attack share is:

| Attack share of flows | Projected precision |
|---|---|
| 5.0% | 0.9946 |
| 1.0% | 0.9726 |
| 0.1% | 0.7785 |

## Recall by attack family

| Family | Flows | Recall |
|---|---|---|
| botnet | 157 | 1.0000 |
| bruteforce | 219 | 0.9863 |
| dos | 501 | 1.0000 |
| exfiltration | 125 | 0.9920 |
| portscan | 438 | 1.0000 |

## Two-tier output

- **Alert tier**: high-fidelity detections, calibrated to the false-positive budget above.
- **Review tier**: flows the anomaly detector finds unusual that did not alert. They go to an analyst or threat-hunting queue, not a pager.

Review-queue load: **0.74%** of benign flows (anomaly threshold 0.8333, set on validation).

## Zero-day check (attack family never seen in training)

Family: **infiltration** (1,500 flows)

| Detector / tier | Recall |
|---|---|
| Supervised classifier alone | 0.0000 |
| Alert tier | 0.0613 |
| Alert + review tier | 0.6520 |

## Confusion matrix (test)

| | Predicted benign | Predicted attack |
|---|---|---|
| Actual benign | 10,557 | 3 |
| Actual attack | 4 | 1,436 |

## Serving performance

About **15,598 flows/second** on this machine (64.1 ms per 1,000-flow batch).

## Most influential features

| Feature | Importance |
|---|---|
| bwd_bytes | 0.0999 |
| avg_pkt_size | 0.0828 |
| fwd_bytes | 0.0767 |
| idle_share | 0.0752 |
| pkt_len_mean | 0.0683 |
| syn_flags | 0.0663 |
| byte_ratio | 0.0613 |
| pkt_len_std | 0.0593 |
| idle_mean | 0.0519 |
| pkt_ratio | 0.0486 |
