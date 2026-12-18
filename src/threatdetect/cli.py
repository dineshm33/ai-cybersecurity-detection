"""Command line interface: train | score | drift | serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys

import joblib
import numpy as np
import pandas as pd

from .config import load_config
from .data import FEATURES, load_cic_csv
from .drift import drift_report


def _read_flows(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if all(c in df.columns for c in FEATURES):
        return df
    return load_cic_csv(path)  # CIC-style headers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="threatdetect", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="train, calibrate and evaluate a model")
    p.add_argument("--config", default=None)

    p = sub.add_parser("score", help="score a CSV of flows")
    p.add_argument("input")
    p.add_argument("--model", default="models/detector.joblib")
    p.add_argument("--output", default="scored.csv")

    p = sub.add_parser("drift", help="compare a CSV of live flows against the training reference")
    p.add_argument("input")
    p.add_argument("--model", default="models/detector.joblib")

    p = sub.add_parser("serve", help="start the scoring API")
    p.add_argument("--model", default="models/detector.joblib")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if args.cmd == "train":
        from .train import train

        m = train(load_config(args.config))
        t = m["test"]
        print(
            f"precision={t['precision']} recall={t['recall']} f1={t['f1']} "
            f"roc_auc={t['roc_auc']} fp_rate={t['false_positive_rate']}"
        )
        print(
            "report: reports/report.md   metrics: reports/metrics.json   model: models/detector.joblib"
        )
    elif args.cmd == "score":
        art = joblib.load(args.model)
        det = art["detector"]
        df = _read_flows(args.input)
        comp = det.score_components(df)
        out = df.copy()
        out["score"] = comp["score"].round(4)
        out["disposition"] = det.disposition(comp)
        out["predicted_family"] = np.where(out["disposition"] == "benign", "benign", comp["family"])
        out.to_csv(args.output, index=False)
        counts = out["disposition"].value_counts()
        print(
            f"scored {len(out):,} flows: {int(counts.get('alert', 0)):,} alerts, "
            f"{int(counts.get('review', 0)):,} for review -> {args.output}"
        )
    elif args.cmd == "drift":
        art = joblib.load(args.model)
        th = art["drift_thresholds"]
        rep = drift_report(
            art["drift_reference"], _read_flows(args.input), th["psi_warn"], th["psi_alert"]
        )
        rep.pop("features", None)
        print(json.dumps(rep, indent=2))
    elif args.cmd == "serve":
        import os

        import uvicorn

        os.environ["THREATDETECT_MODEL"] = args.model
        uvicorn.run("threatdetect.api:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
