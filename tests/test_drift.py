import numpy as np

from threatdetect.data import generate_synthetic
from threatdetect.drift import build_reference, drift_report, psi


def test_psi_zero_for_identical_and_positive_for_shift():
    e = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi(e, e) == 0.0
    assert psi(e, np.array([0.7, 0.1, 0.1, 0.1])) > 0.25


def test_no_drift_on_same_distribution():
    ref = build_reference(generate_synthetic(20000, seed=1))
    rep = drift_report(ref, generate_synthetic(5000, seed=2))
    assert rep["status"] == "ok"
    assert rep["max_psi"] < 0.10


def test_detects_shifted_traffic():
    ref = build_reference(generate_synthetic(20000, seed=1))
    live = generate_synthetic(5000, seed=2).copy()
    live["fwd_bytes"] *= 8  # e.g. a new bulk-transfer service appears
    live["duration"] *= 5
    rep = drift_report(ref, live)
    assert rep["status"] == "alert"
    assert "fwd_bytes" in rep["top_drifting"] or "duration" in rep["top_drifting"]
    assert rep["features_in_alert"] >= 1


def test_too_few_rows_is_reported_not_guessed():
    ref = build_reference(generate_synthetic(5000, seed=1))
    rep = drift_report(ref, generate_synthetic(50, seed=2))
    assert rep["status"] == "insufficient_data"
