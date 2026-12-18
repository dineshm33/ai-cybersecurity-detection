import numpy as np
import pandas as pd
import pytest

from threatdetect.data import (
    FEATURES,
    generate_novel_attacks,
    generate_synthetic,
    load_cic_csv,
)


def test_generator_schema_and_cleanliness():
    df = generate_synthetic(3000, 0.15, seed=1)
    assert list(df.columns) == FEATURES + ["label", "is_attack"]
    assert len(df) == 3000
    num = df[FEATURES].to_numpy(dtype=float)
    assert np.isfinite(num).all()
    assert (num >= 0).all()


def test_attack_fraction_and_labels():
    df = generate_synthetic(5000, 0.10, seed=2)
    assert abs(df["is_attack"].mean() - 0.10) < 0.01
    assert set(df["label"]) == {"benign", "dos", "portscan", "bruteforce", "botnet", "exfiltration"}
    assert (df["is_attack"] == (df["label"] != "benign")).all()


def test_reproducible_with_seed():
    a = generate_synthetic(500, seed=5)
    b = generate_synthetic(500, seed=5)
    c = generate_synthetic(500, seed=6)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_novel_family_not_in_training_labels():
    train_like = generate_synthetic(3000, seed=3)
    novel = generate_novel_attacks(200, seed=3)
    assert "infiltration" not in set(train_like["label"])
    assert set(novel["label"]) == {"infiltration"} and novel["is_attack"].eq(1).all()


def _cic_style_csv(tmp_path):
    df = generate_synthetic(400, seed=4)
    rename = {
        "dst_port": " Destination Port",
        "protocol": "Protocol",
        "duration": " Flow Duration",
        "fwd_packets": " Total Fwd Packets",
        "bwd_packets": " Total Backward Packets",
        "fwd_bytes": "Total Length of Fwd Packets",
        "bwd_bytes": " Total Length of Bwd Packets",
        "pkt_len_mean": " Packet Length Mean",
        "pkt_len_std": " Packet Length Std",
        "flow_bytes_per_s": "Flow Bytes/s",
        "flow_pkts_per_s": " Flow Packets/s",
        "iat_mean": " Flow IAT Mean",
        "iat_std": " Flow IAT Std",
        "syn_flags": "SYN Flag Count",
        "ack_flags": " ACK Flag Count",
        "rst_flags": " RST Flag Count",
        "fin_flags": "FIN Flag Count",
        "psh_flags": " PSH Flag Count",
        "init_win_fwd": "Init_Win_bytes_forward",
        "active_mean": "Active Mean",
        "idle_mean": "Idle Mean",
    }
    raw = df.rename(columns=rename)
    raw["Label"] = df["label"].str.upper().replace({"BENIGN": "BENIGN"})
    raw = raw.drop(columns=["label", "is_attack"])
    raw.loc[0, "Flow Bytes/s"] = np.inf  # CICFlowMeter emits infinities
    raw.loc[1, " Flow Packets/s"] = np.nan
    path = tmp_path / "cic.csv"
    raw.to_csv(path, index=False)
    return path, len(df)


def test_load_cic_csv_cleans_and_maps(tmp_path):
    path, n = _cic_style_csv(tmp_path)
    out = load_cic_csv(path)
    assert list(out.columns) == FEATURES + ["label", "is_attack"]
    assert len(out) == n - 2  # the inf row and the NaN row are dropped
    assert np.isfinite(out[FEATURES].to_numpy(dtype=float)).all()
    assert "benign" in set(out["label"])


def test_load_cic_csv_rejects_bad_schema(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1], "Label": ["BENIGN"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing expected CIC columns"):
        load_cic_csv(p)
