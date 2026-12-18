# Model Card: ThreatDetect v1.0.0

## Intended use

Triage support for network security teams: rank and label network flows so analysts spend time on the most likely malicious activity. It is a detection layer that complements signature rules, endpoint tooling and human analysis.

**Not intended for**: automated blocking or account lockout without human review, legal or disciplinary evidence, or use as the sole defence.

## Model

- **Supervised**: Random Forest (250 trees, depth 14, balanced subsample class weights) over benign plus five attack families.
- **Unsupervised**: Isolation Forest (200 trees) fitted on benign flows only.
- **Output**: risk score in [0, 1], a disposition (alert, review, benign), severity and a predicted family.

## Training and evaluation data

Bundled results use a synthetic generator with six behaviour profiles (benign, DoS, port scan, brute force, botnet beaconing, exfiltration), with deliberate overlap and measurement noise. A seventh family (infiltration) is generated only for evaluation to test unseen-attack behaviour. The loader also supports CIC-IDS2017 / CSE-CIC-IDS2018 CSVs.

Split: 65% train, 15% validation (thresholds), 20% test, stratified by label.

## Performance (synthetic, test set of 12,000 flows)

| Metric | Value |
|---|---|
| Precision / recall | 0.998 / 0.997 |
| False-positive rate | 0.028% |
| Review-queue load (benign) | 0.74% |
| Zero-day recall: alert tier / alert + review | 6.1% / 65.2% |

These are optimistic: the synthetic classes are far more separable than real traffic. Do not quote them as real-world performance.

## Known risks and limitations

- **Distribution shift**: new applications, protocols and attacker tooling change traffic; monitor PSI and retrain.
- **Base rate**: precision drops sharply when attacks are rare (projected 0.78 at 0.1% attack share even with a 0.028% false-positive rate).
- **Unseen attacks**: the supervised model contributes nothing for them; coverage depends on the anomaly tier and analyst review.
- **Evasion**: an attacker who shapes traffic to look benign (low-and-slow, mimicry) can lower detection rates. No adversarial hardening is included.
- **Poisoning**: if retraining uses unvetted labels, an attacker could pollute training data. Use analyst-confirmed labels.
- **Encrypted traffic**: only flow metadata is used, never payload content, so detection relies on behavioural shape.
- **Fairness and privacy**: features are network metadata (ports, sizes, timing), not user identities. Retain and access-control raw flow logs under your data-protection policy.

## Maintenance

Retrain when drift status is `alert` or recall on confirmed incidents degrades. Re-run `scripts/quality_gate.py` and re-validate thresholds before promoting a new model.
