import pytest
from fastapi.testclient import TestClient

from threatdetect.api import create_app
from threatdetect.data import FEATURES, generate_synthetic


@pytest.fixture(scope="module")
def client(trained):
    _, _, path = trained
    return TestClient(create_app(path))


def _flows(df):
    return [{k: float(v) for k, v in row.items()} for row in df[FEATURES].to_dict("records")]


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model-info").json()
    assert info["version"] and "threshold" in info and "review_threshold" in info


def test_score_returns_one_verdict_per_flow(client):
    df = generate_synthetic(40, seed=5)
    r = client.post("/score", json={"flows": _flows(df)})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 40
    v = body["results"][0]
    assert set(v) == {
        "score",
        "is_attack",
        "disposition",
        "severity",
        "predicted_family",
        "classifier_probability",
        "anomaly_score",
    }


def test_attacks_alert_and_benign_mostly_does_not(client):
    df = generate_synthetic(6000, 0.5, seed=11)
    attacks, benign = df[df.is_attack == 1].head(200), df[df.is_attack == 0].head(500)
    a = client.post("/score", json={"flows": _flows(attacks)}).json()["results"]
    b = client.post("/score", json={"flows": _flows(benign)}).json()["results"]
    assert sum(x["is_attack"] for x in a) / len(a) > 0.9
    assert sum(x["is_attack"] for x in b) / len(b) < 0.03
    assert all(x["severity"] == "none" for x in b if not x["is_attack"])


def test_rate_fields_are_optional(client):
    row = _flows(generate_synthetic(1, seed=6))[0]
    row.pop("flow_bytes_per_s")
    row.pop("flow_pkts_per_s")
    assert client.post("/score", json={"flows": [row]}).status_code == 200


def test_validation_rejects_bad_input(client):
    row = _flows(generate_synthetic(1, seed=7))[0]
    assert client.post("/score", json={"flows": []}).status_code == 422
    assert client.post("/score", json={"flows": [{**row, "duration": -1}]}).status_code == 422
    assert client.post("/score", json={"flows": [{**row, "dst_port": 70000}]}).status_code == 422
    missing = {k: v for k, v in row.items() if k != "syn_flags"}
    assert client.post("/score", json={"flows": [missing]}).status_code == 422


def test_drift_endpoint(client):
    ok = client.post("/drift", json={"flows": _flows(generate_synthetic(1500, seed=8))}).json()
    assert ok["status"] in {"ok", "warn"}
    few = client.post("/drift", json={"flows": _flows(generate_synthetic(10, seed=9))}).json()
    assert few["status"] == "insufficient_data"


def test_missing_model_gives_503(tmp_path):
    c = TestClient(create_app(str(tmp_path / "nope.joblib")))
    assert c.get("/health").json() == {"status": "model_missing"}
    row = _flows(generate_synthetic(1, seed=7))[0]
    assert c.post("/score", json={"flows": [row]}).status_code == 503
