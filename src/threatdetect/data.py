"""Data sources: a realistic synthetic flow generator and a CIC-IDS-style CSV loader.

The synthetic generator models network *flows* (one row per connection) with the same
kinds of features that CICFlowMeter emits. Each attack family has a distinct behavioural
signature, with deliberate overlap with benign traffic so the problem is not trivial.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "dst_port",
    "protocol",
    "duration",
    "fwd_packets",
    "bwd_packets",
    "fwd_bytes",
    "bwd_bytes",
    "pkt_len_mean",
    "pkt_len_std",
    "flow_bytes_per_s",
    "flow_pkts_per_s",
    "iat_mean",
    "iat_std",
    "syn_flags",
    "ack_flags",
    "rst_flags",
    "fin_flags",
    "psh_flags",
    "init_win_fwd",
    "active_mean",
    "idle_mean",
]

BENIGN = "benign"
KNOWN_ATTACKS = ["dos", "portscan", "bruteforce", "botnet", "exfiltration"]
# Held out from training; used only to measure zero-day behaviour of the anomaly detector.
NOVEL_ATTACKS = ["infiltration"]

COMMON_PORTS = np.array([80, 443, 53, 22, 25, 110, 143, 3389, 8080, 445, 123])
PORT_PROBS = np.array([0.30, 0.38, 0.12, 0.04, 0.03, 0.01, 0.01, 0.02, 0.05, 0.02, 0.02])


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    """Derive rate features and clean numeric ranges."""
    dur = df["duration"].clip(lower=1e-3)
    df["flow_bytes_per_s"] = (df["fwd_bytes"] + df["bwd_bytes"]) / dur
    df["flow_pkts_per_s"] = (df["fwd_packets"] + df["bwd_packets"]) / dur
    for c in ("fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes"):
        df[c] = df[c].clip(lower=0).round()
    for c in ("syn_flags", "ack_flags", "rst_flags", "fin_flags", "psh_flags"):
        df[c] = df[c].clip(lower=0).round()
    return df


def _benign(n: int, rng: np.random.Generator) -> pd.DataFrame:
    port = rng.choice(COMMON_PORTS, size=n, p=PORT_PROBS)
    # Mixture: short web/DNS requests, plus some long-lived and bulk transfers
    kind = rng.choice(3, size=n, p=[0.70, 0.22, 0.08])
    duration = np.where(
        kind == 0,
        rng.lognormal(-1.0, 1.1, n),
        np.where(kind == 1, rng.lognormal(2.5, 1.2, n), rng.lognormal(3.5, 1.0, n)),
    )
    fwd = np.where(kind == 2, rng.lognormal(5.5, 1.0, n), rng.lognormal(2.4, 0.9, n))
    bwd = np.where(kind == 2, rng.lognormal(6.5, 1.0, n), rng.lognormal(2.8, 1.0, n))
    pkt_mean = rng.normal(420, 180, n).clip(40, 1500)
    df = pd.DataFrame(
        {
            "dst_port": port,
            "protocol": rng.choice([6, 17], size=n, p=[0.8, 0.2]),
            "duration": duration,
            "fwd_packets": fwd,
            "bwd_packets": bwd,
            "fwd_bytes": fwd * pkt_mean * rng.uniform(0.3, 1.0, n),
            "bwd_bytes": bwd * pkt_mean * rng.uniform(0.6, 1.4, n),
            "pkt_len_mean": pkt_mean,
            "pkt_len_std": pkt_mean * rng.uniform(0.2, 0.9, n),
            "iat_mean": duration / (fwd + bwd + 1) * rng.uniform(0.8, 1.2, n),
            "iat_std": duration / (fwd + bwd + 1) * rng.uniform(0.3, 2.0, n),
            "syn_flags": rng.choice([0, 1, 2], size=n, p=[0.1, 0.8, 0.1]),
            "ack_flags": fwd + bwd * rng.uniform(0.5, 1.0, n),
            "rst_flags": rng.choice([0, 1], size=n, p=[0.94, 0.06]),
            "fin_flags": rng.choice([0, 1, 2], size=n, p=[0.1, 0.5, 0.4]),
            "psh_flags": rng.poisson(np.minimum(fwd, 30) * 0.3),
            "init_win_fwd": rng.choice([8192, 29200, 64240, 65535], size=n, p=[0.1, 0.3, 0.3, 0.3]),
            "active_mean": rng.lognormal(0.0, 1.0, n),
            "idle_mean": rng.lognormal(1.0, 1.5, n) * (kind > 0),
        }
    )
    return _finish(df)


def _dos(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # Floods: many tiny packets in a very short time, one-sided, high SYN rates
    fwd = rng.lognormal(3.8, 0.8, n)
    duration = rng.lognormal(-2.0, 1.0, n)
    pkt = rng.normal(70, 30, n).clip(40, 400)
    df = pd.DataFrame(
        {
            "dst_port": rng.choice([80, 443, 8080, 53], size=n, p=[0.5, 0.3, 0.1, 0.1]),
            "protocol": rng.choice([6, 17], size=n, p=[0.75, 0.25]),
            "duration": duration,
            "fwd_packets": fwd,
            "bwd_packets": rng.poisson(0.4, n),
            "fwd_bytes": fwd * pkt,
            "bwd_bytes": rng.poisson(30, n),
            "pkt_len_mean": pkt,
            "pkt_len_std": pkt * rng.uniform(0.05, 0.4, n),
            "iat_mean": duration / (fwd + 1),
            "iat_std": duration / (fwd + 1) * rng.uniform(0.1, 0.8, n),
            "syn_flags": rng.poisson(8, n) + 1,
            "ack_flags": rng.poisson(2, n),
            "rst_flags": rng.poisson(1.5, n),
            "fin_flags": rng.choice([0, 1], size=n, p=[0.9, 0.1]),
            "psh_flags": rng.poisson(0.5, n),
            "init_win_fwd": rng.choice([0, 512, 1024, 65535], size=n, p=[0.3, 0.3, 0.2, 0.2]),
            "active_mean": rng.lognormal(-2.0, 1.0, n),
            "idle_mean": np.zeros(n),
        }
    )
    return _finish(df)


def _portscan(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # Probes: 1-3 packets to a random port, RST back on closed ports
    dur = rng.lognormal(-3.5, 1.0, n)
    df = pd.DataFrame(
        {
            "dst_port": rng.integers(1, 65535, n),
            "protocol": 6,
            "duration": dur,
            "fwd_packets": rng.integers(1, 4, n),
            "bwd_packets": rng.choice([0, 1], size=n, p=[0.35, 0.65]),
            "fwd_bytes": rng.integers(40, 130, n),
            "bwd_bytes": rng.integers(0, 80, n),
            "pkt_len_mean": rng.normal(48, 14, n).clip(20, 140),
            "pkt_len_std": rng.uniform(0, 12, n),
            "iat_mean": dur / 2,
            "iat_std": dur * rng.uniform(0, 0.3, n),
            "syn_flags": rng.choice([1, 2], size=n, p=[0.85, 0.15]),
            "ack_flags": rng.choice([0, 1], size=n, p=[0.6, 0.4]),
            "rst_flags": rng.choice([0, 1], size=n, p=[0.3, 0.7]),
            "fin_flags": rng.choice([0, 1], size=n, p=[0.9, 0.1]),
            "psh_flags": np.zeros(n),
            "init_win_fwd": rng.choice([1024, 2048, 4096, 8192], size=n),
            "active_mean": rng.lognormal(-4, 0.5, n),
            "idle_mean": np.zeros(n),
        }
    )
    return _finish(df)


def _bruteforce(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # Credential stuffing against login services: repetitive, uniform short sessions
    pkts = rng.integers(8, 24, n)
    dur = rng.lognormal(-0.2, 0.35, n)
    pkt = rng.normal(110, 25, n).clip(60, 300)
    df = pd.DataFrame(
        {
            "dst_port": rng.choice(
                [22, 21, 3389, 445, 25, 110], size=n, p=[0.45, 0.15, 0.2, 0.08, 0.06, 0.06]
            ),
            "protocol": 6,
            "duration": dur,
            "fwd_packets": pkts * rng.uniform(0.45, 0.6, n),
            "bwd_packets": pkts * rng.uniform(0.4, 0.55, n),
            "fwd_bytes": pkts * pkt * 0.5,
            "bwd_bytes": pkts * pkt * rng.uniform(0.4, 0.7, n),
            "pkt_len_mean": pkt,
            "pkt_len_std": pkt * rng.uniform(0.15, 0.4, n),
            "iat_mean": dur / pkts,
            "iat_std": dur / pkts * rng.uniform(0.1, 0.5, n),
            "syn_flags": 1,
            "ack_flags": pkts * 0.9,
            "rst_flags": rng.choice([0, 1], size=n, p=[0.5, 0.5]),
            "fin_flags": rng.choice([0, 1, 2], size=n, p=[0.2, 0.5, 0.3]),
            "psh_flags": rng.poisson(pkts * 0.3),
            "init_win_fwd": rng.choice([29200, 64240, 65535], size=n),
            "active_mean": rng.lognormal(-0.3, 0.3, n),
            "idle_mean": np.zeros(n),
        }
    )
    return _finish(df)


def _botnet(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # C2 beaconing: small periodic requests, very regular inter-arrival, long idle gaps
    pkts = rng.integers(4, 14, n)
    dur = rng.lognormal(1.2, 0.3, n)
    pkt = rng.normal(190, 40, n).clip(60, 400)
    df = pd.DataFrame(
        {
            "dst_port": rng.choice(
                [443, 8080, 8443, 4444, 6667, 80], size=n, p=[0.35, 0.2, 0.15, 0.1, 0.1, 0.1]
            ),
            "protocol": 6,
            "duration": dur,
            "fwd_packets": pkts * 0.5,
            "bwd_packets": pkts * 0.5,
            "fwd_bytes": pkts * pkt * 0.45,
            "bwd_bytes": pkts * pkt * rng.uniform(0.5, 1.3, n),
            "pkt_len_mean": pkt,
            "pkt_len_std": pkt * rng.uniform(0.05, 0.25, n),
            "iat_mean": dur / pkts,
            "iat_std": dur / pkts * rng.uniform(0.02, 0.2, n),
            "syn_flags": 1,
            "ack_flags": pkts * 0.95,
            "rst_flags": 0,
            "fin_flags": rng.choice([1, 2], size=n),
            "psh_flags": rng.poisson(pkts * 0.4),
            "init_win_fwd": rng.choice([8192, 64240], size=n),
            "active_mean": rng.lognormal(0.2, 0.2, n),
            "idle_mean": rng.lognormal(3.2, 0.25, n),
        }
    )
    return _finish(df)


def _exfil(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # Data theft: long, outbound-heavy transfers of large packets over common ports
    fwd = rng.lognormal(6.5, 0.7, n)
    dur = rng.lognormal(3.4, 0.7, n)
    pkt = rng.normal(1250, 140, n).clip(600, 1500)
    df = pd.DataFrame(
        {
            "dst_port": rng.choice([443, 53, 80, 22, 8080], size=n, p=[0.45, 0.2, 0.15, 0.1, 0.1]),
            "protocol": rng.choice([6, 17], size=n, p=[0.85, 0.15]),
            "duration": dur,
            "fwd_packets": fwd,
            "bwd_packets": fwd * rng.uniform(0.02, 0.15, n),
            "fwd_bytes": fwd * pkt,
            "bwd_bytes": fwd * rng.uniform(0.02, 0.15, n) * 60,
            "pkt_len_mean": pkt,
            "pkt_len_std": pkt * rng.uniform(0.05, 0.2, n),
            "iat_mean": dur / (fwd + 1),
            "iat_std": dur / (fwd + 1) * rng.uniform(0.2, 0.8, n),
            "syn_flags": 1,
            "ack_flags": fwd * 0.9,
            "rst_flags": 0,
            "fin_flags": rng.choice([1, 2], size=n),
            "psh_flags": rng.poisson(np.minimum(fwd * 0.05, 200)),
            "init_win_fwd": rng.choice([29200, 64240, 65535], size=n),
            "active_mean": rng.lognormal(1.5, 0.5, n),
            "idle_mean": rng.lognormal(0.5, 0.8, n),
        }
    )
    return _finish(df)


def _infiltration(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # Novel family: slow, low-volume lateral movement on SMB/RDP with odd windows and long idles.
    pkts = rng.integers(20, 60, n)
    dur = rng.lognormal(4.5, 0.5, n)
    pkt = rng.normal(300, 120, n).clip(60, 900)
    df = pd.DataFrame(
        {
            "dst_port": rng.choice(
                [445, 3389, 135, 139, 5985], size=n, p=[0.4, 0.3, 0.1, 0.1, 0.1]
            ),
            "protocol": 6,
            "duration": dur,
            "fwd_packets": pkts * 0.55,
            "bwd_packets": pkts * 0.45,
            "fwd_bytes": pkts * pkt * 0.5,
            "bwd_bytes": pkts * pkt * 0.6,
            "pkt_len_mean": pkt,
            "pkt_len_std": pkt * rng.uniform(0.4, 1.0, n),
            "iat_mean": dur / pkts,
            "iat_std": dur / pkts * rng.uniform(1.5, 4.0, n),
            "syn_flags": 1,
            "ack_flags": pkts * 0.9,
            "rst_flags": rng.choice([0, 1], size=n, p=[0.8, 0.2]),
            "fin_flags": rng.choice([1, 2], size=n),
            "psh_flags": rng.poisson(pkts * 0.25),
            "init_win_fwd": rng.choice([512, 2048, 14600], size=n),
            "active_mean": rng.lognormal(1.0, 0.6, n),
            "idle_mean": rng.lognormal(3.8, 0.7, n),
        }
    )
    return _finish(df)


_GENERATORS = {
    BENIGN: _benign,
    "dos": _dos,
    "portscan": _portscan,
    "bruteforce": _bruteforce,
    "botnet": _botnet,
    "exfiltration": _exfil,
    "infiltration": _infiltration,
}


def _add_noise(df: pd.DataFrame, rng: np.random.Generator, frac: float = 0.04) -> pd.DataFrame:
    """Blur class boundaries: a few rows get jittered numeric values (measurement noise)."""
    idx = rng.random(len(df)) < frac
    num = ["duration", "pkt_len_mean", "iat_mean", "flow_bytes_per_s", "flow_pkts_per_s"]
    for c in num:
        df.loc[idx, c] = df.loc[idx, c] * rng.lognormal(0, 0.6, idx.sum())
    return df


def generate_synthetic(
    n_samples: int = 60000,
    attack_fraction: float = 0.12,
    seed: int = 42,
    include_novel: bool = False,
) -> pd.DataFrame:
    """Generate labelled network flows. `label` is the family; `is_attack` is the binary target."""
    rng = np.random.default_rng(seed)
    families = list(KNOWN_ATTACKS) + (list(NOVEL_ATTACKS) if include_novel else [])
    n_attack = int(n_samples * attack_fraction)
    n_benign = n_samples - n_attack
    # Uneven family mix, like real captures (DoS and scans dominate)
    weights = np.array(
        [0.32, 0.28, 0.14, 0.10, 0.08][: len(KNOWN_ATTACKS)] + [0.08] * include_novel
    )
    weights = weights / weights.sum()
    counts = np.floor(weights * n_attack).astype(int)
    counts[: n_attack - counts.sum()] += (
        1  # hand out the rounding remainder so totals match exactly
    )

    frames = [_GENERATORS[BENIGN](n_benign, rng).assign(label=BENIGN)]
    for fam, c in zip(families, counts):
        if c > 0:
            frames.append(_GENERATORS[fam](int(c), rng).assign(label=fam))
    df = pd.concat(frames, ignore_index=True)
    df = _add_noise(df, rng)
    df["is_attack"] = (df["label"] != BENIGN).astype(int)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)[
        FEATURES + ["label", "is_attack"]
    ]


def generate_novel_attacks(n: int = 1500, seed: int = 7) -> pd.DataFrame:
    """Flows from an attack family never seen in training (zero-day evaluation set)."""
    rng = np.random.default_rng(seed)
    df = _add_noise(_GENERATORS["infiltration"](n, rng), rng)
    df["label"] = "infiltration"
    df["is_attack"] = 1
    return df[FEATURES + ["label", "is_attack"]]


# --- Real data (CIC-IDS2017 / CSE-CIC-IDS2018 style) -------------------------------------------

_CIC_COLUMN_MAP = {
    "Destination Port": "dst_port",
    "Protocol": "protocol",
    "Flow Duration": "duration",
    "Total Fwd Packets": "fwd_packets",
    "Total Backward Packets": "bwd_packets",
    "Total Length of Fwd Packets": "fwd_bytes",
    "Total Length of Bwd Packets": "bwd_bytes",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Std": "pkt_len_std",
    "Flow Bytes/s": "flow_bytes_per_s",
    "Flow Packets/s": "flow_pkts_per_s",
    "Flow IAT Mean": "iat_mean",
    "Flow IAT Std": "iat_std",
    "SYN Flag Count": "syn_flags",
    "ACK Flag Count": "ack_flags",
    "RST Flag Count": "rst_flags",
    "FIN Flag Count": "fin_flags",
    "PSH Flag Count": "psh_flags",
    "Init_Win_bytes_forward": "init_win_fwd",
    "Active Mean": "active_mean",
    "Idle Mean": "idle_mean",
}


def load_cic_csv(path: str | Path) -> pd.DataFrame:
    """Load a CIC-IDS-style CSV (one or many files concatenated) into the project schema.

    CIC headers often contain stray spaces, infinities and NaNs; all are cleaned here.
    """
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in _CIC_COLUMN_MAP if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected CIC columns: {missing}")
    if "Label" not in df.columns:
        raise ValueError("CSV needs a 'Label' column")
    out = df[list(_CIC_COLUMN_MAP)].rename(columns=_CIC_COLUMN_MAP)
    out = out.replace([np.inf, -np.inf], np.nan)
    out["label"] = df["Label"].astype(str).str.strip().str.lower().replace({"benign": BENIGN})
    out = out.dropna().reset_index(drop=True)
    out["is_attack"] = (out["label"] != BENIGN).astype(int)
    return out[FEATURES + ["label", "is_attack"]]


def load_data(cfg: dict, include_novel: bool = False) -> pd.DataFrame:
    d = cfg["data"]
    if d["source"] == "csv":
        return load_cic_csv(d["csv_path"])
    return generate_synthetic(d["n_samples"], d["attack_fraction"], cfg["seed"], include_novel)
