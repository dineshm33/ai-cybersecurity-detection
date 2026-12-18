"""FastAPI scoring service.

Run:  THREATDETECT_MODEL=models/detector.joblib uvicorn threatdetect.api:app --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import FEATURES
from .drift import drift_report

log = logging.getLogger("threatdetect.api")
MAX_BATCH = 10_000


class Flow(BaseModel):
    """One network flow. Rate fields are derived from duration if not supplied."""

    dst_port: int = Field(ge=0, le=65535)
    protocol: int = Field(ge=0, le=255)
    duration: float = Field(ge=0)
    fwd_packets: float = Field(ge=0)
    bwd_packets: float = Field(ge=0)
    fwd_bytes: float = Field(ge=0)
    bwd_bytes: float = Field(ge=0)
    pkt_len_mean: float = Field(ge=0)
    pkt_len_std: float = Field(ge=0)
    flow_bytes_per_s: float | None = Field(default=None, ge=0)
    flow_pkts_per_s: float | None = Field(default=None, ge=0)
    iat_mean: float = Field(ge=0)
    iat_std: float = Field(ge=0)
    syn_flags: float = Field(ge=0)
    ack_flags: float = Field(ge=0)
    rst_flags: float = Field(ge=0)
    fin_flags: float = Field(ge=0)
    psh_flags: float = Field(ge=0)
    init_win_fwd: float = Field(ge=0)
    active_mean: float = Field(ge=0)
    idle_mean: float = Field(ge=0)


class ScoreRequest(BaseModel):
    flows: list[Flow] = Field(min_length=1, max_length=MAX_BATCH)


class Verdict(BaseModel):
    score: float
    is_attack: bool
    disposition: str  # alert | review | benign
    severity: str
    predicted_family: str
    classifier_probability: float
    anomaly_score: float


class ScoreResponse(BaseModel):
    model_version: str
    threshold: float
    results: list[Verdict]


def _to_frame(flows: list[Flow]) -> pd.DataFrame:
    df = pd.DataFrame([f.model_dump() for f in flows])
    dur = df["duration"].clip(lower=1e-3)
    df["flow_bytes_per_s"] = df["flow_bytes_per_s"].fillna(
        (df["fwd_bytes"] + df["bwd_bytes"]) / dur
    )
    df["flow_pkts_per_s"] = df["flow_pkts_per_s"].fillna(
        (df["fwd_packets"] + df["bwd_packets"]) / dur
    )
    return df[FEATURES]


def _severity(score: float, is_attack: bool) -> str:
    if not is_attack:
        return "none"
    return "critical" if score >= 0.9 else "high" if score >= 0.75 else "medium"


def create_app(model_path: str | None = None) -> FastAPI:
    path = Path(model_path or os.environ.get("THREATDETECT_MODEL", "models/detector.joblib"))
    app = FastAPI(title="ThreatDetect API", version="1.0.0")
    state: dict = {}

    def artifact() -> dict:
        if "art" not in state:
            if not path.exists():
                raise HTTPException(
                    503, f"model not found at {path}; run `threatdetect train` first"
                )
            state["art"] = joblib.load(path)
        return state["art"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok" if path.exists() else "model_missing"}

    @app.get("/model-info")
    def model_info() -> dict:
        return artifact()["meta"]

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        art = artifact()
        det = art["detector"]
        t0 = time.perf_counter()
        comp = det.score_components(_to_frame(req.flows))
        results = []
        disp = det.disposition(comp)
        for s, p, a, fam, d in zip(
            comp["score"], comp["p_attack"], comp["anomaly"], comp["family"], disp
        ):
            flagged = d == "alert"
            results.append(
                Verdict(
                    score=round(float(s), 4),
                    is_attack=flagged,
                    disposition=str(d),
                    severity=_severity(float(s), flagged),
                    predicted_family=str(fam) if d != "benign" else "benign",
                    classifier_probability=round(float(p), 4),
                    anomaly_score=round(float(a), 4),
                )
            )
        n_alerts = sum(r.is_attack for r in results)
        n_review = sum(r.disposition == "review" for r in results)
        log.info(
            json.dumps(
                {
                    "event": "score_batch",
                    "flows": len(results),
                    "alerts": n_alerts,
                    "review": n_review,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
            )
        )
        return ScoreResponse(
            model_version=art["meta"]["version"], threshold=det.threshold, results=results
        )

    @app.post("/drift")
    def drift(req: ScoreRequest) -> dict:
        art = artifact()
        th = art["drift_thresholds"]
        return drift_report(
            art["drift_reference"], _to_frame(req.flows), th["psi_warn"], th["psi_alert"]
        )

    return app


app = create_app()
