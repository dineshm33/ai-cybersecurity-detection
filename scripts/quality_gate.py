"""CI quality gate: exit non-zero if the trained model misses the minimum bar."""

import json
import sys

GATES = {
    # metric path -> (comparison, limit)
    ("test", "recall"): (">=", 0.97),
    ("test", "precision"): (">=", 0.97),
    ("test", "false_positive_rate"): ("<=", 0.002),
    ("test", "roc_auc"): (">=", 0.99),
    ("zero_day", "recall_alert_or_review"): (">=", 0.40),
    ("latency", "flows_per_second"): (">=", 2000),
}


def main(path: str) -> int:
    with open(path, encoding="utf-8") as fh:
        metrics = json.load(fh)
    failed = False
    for (section, key), (op, limit) in GATES.items():
        value = metrics[section][key]
        ok = value >= limit if op == ">=" else value <= limit
        print(f"{'PASS' if ok else 'FAIL'}  {section}.{key} = {value} (needs {op} {limit})")
        failed |= not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "reports/metrics.json"))
