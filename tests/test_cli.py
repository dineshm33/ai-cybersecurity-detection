import json

import pandas as pd

from threatdetect.cli import main
from threatdetect.data import generate_synthetic


def test_score_command_writes_dispositions(trained, tmp_path, capsys):
    _, _, model = trained
    src = tmp_path / "flows.csv"
    out = tmp_path / "scored.csv"
    generate_synthetic(600, 0.3, seed=21).drop(columns=["label", "is_attack"]).to_csv(
        src, index=False
    )
    assert main(["score", str(src), "--model", model, "--output", str(out)]) == 0
    scored = pd.read_csv(out)
    assert len(scored) == 600
    assert {"score", "disposition", "predicted_family"} <= set(scored.columns)
    assert (scored["disposition"] == "alert").sum() > 100
    assert "alerts" in capsys.readouterr().out


def test_drift_command_prints_json(trained, tmp_path, capsys):
    _, _, model = trained
    src = tmp_path / "live.csv"
    generate_synthetic(1000, seed=22).drop(columns=["label", "is_attack"]).to_csv(src, index=False)
    assert main(["drift", str(src), "--model", model]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["status"] in {"ok", "warn", "alert"}
