"""Synthetic CICIDS-like flows for local demos when the full dataset is unavailable."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cyber_resilience.config import FEATURE_COLUMNS


ATTACK_PROFILES: dict[str, dict[str, float]] = {
    "BENIGN": {
        "flow_duration": 5e5,
        "total_fwd_packets": 20,
        "total_bwd_packets": 18,
        "total_length_fwd_packets": 2500,
        "total_length_bwd_packets": 2200,
        "fwd_packet_length_mean": 120,
        "bwd_packet_length_mean": 110,
        "flow_bytes_per_s": 8e3,
        "flow_packets_per_s": 40,
        "flow_iat_mean": 2e4,
        "fwd_iat_mean": 2.2e4,
        "bwd_iat_mean": 2.1e4,
        "fwd_psh_flags": 1,
        "bwd_psh_flags": 1,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fin_flag_count": 1,
        "syn_flag_count": 1,
        "rst_flag_count": 0,
        "psh_flag_count": 2,
        "ack_flag_count": 15,
        "urg_flag_count": 0,
        "down_up_ratio": 0.9,
        "average_packet_size": 115,
        "fwd_header_length": 400,
        "bwd_header_length": 380,
        "fwd_packets_per_s": 22,
        "bwd_packets_per_s": 20,
        "packet_length_mean": 115,
        "packet_length_std": 35,
    },
    "PortScan": {
        "flow_duration": 2e3,
        "total_fwd_packets": 2,
        "total_bwd_packets": 1,
        "total_length_fwd_packets": 80,
        "total_length_bwd_packets": 40,
        "fwd_packet_length_mean": 40,
        "bwd_packet_length_mean": 40,
        "flow_bytes_per_s": 5e4,
        "flow_packets_per_s": 800,
        "flow_iat_mean": 400,
        "fwd_iat_mean": 300,
        "bwd_iat_mean": 200,
        "fwd_psh_flags": 0,
        "bwd_psh_flags": 0,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fin_flag_count": 0,
        "syn_flag_count": 3,
        "rst_flag_count": 1,
        "psh_flag_count": 0,
        "ack_flag_count": 1,
        "urg_flag_count": 0,
        "down_up_ratio": 0.3,
        "average_packet_size": 40,
        "fwd_header_length": 40,
        "bwd_header_length": 20,
        "fwd_packets_per_s": 600,
        "bwd_packets_per_s": 200,
        "packet_length_mean": 40,
        "packet_length_std": 5,
    },
    "DDoS": {
        "flow_duration": 1e6,
        "total_fwd_packets": 500,
        "total_bwd_packets": 20,
        "total_length_fwd_packets": 4e5,
        "total_length_bwd_packets": 2e3,
        "fwd_packet_length_mean": 800,
        "bwd_packet_length_mean": 100,
        "flow_bytes_per_s": 5e6,
        "flow_packets_per_s": 2e4,
        "flow_iat_mean": 50,
        "fwd_iat_mean": 40,
        "bwd_iat_mean": 500,
        "fwd_psh_flags": 0,
        "bwd_psh_flags": 0,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fin_flag_count": 0,
        "syn_flag_count": 200,
        "rst_flag_count": 50,
        "psh_flag_count": 0,
        "ack_flag_count": 10,
        "urg_flag_count": 0,
        "down_up_ratio": 0.05,
        "average_packet_size": 750,
        "fwd_header_length": 8000,
        "bwd_header_length": 400,
        "fwd_packets_per_s": 18000,
        "bwd_packets_per_s": 200,
        "packet_length_mean": 750,
        "packet_length_std": 120,
    },
    "DoS Hulk": {
        "flow_duration": 8e5,
        "total_fwd_packets": 300,
        "total_bwd_packets": 40,
        "total_length_fwd_packets": 2.5e5,
        "total_length_bwd_packets": 5e3,
        "fwd_packet_length_mean": 700,
        "bwd_packet_length_mean": 120,
        "flow_bytes_per_s": 2e6,
        "flow_packets_per_s": 8e3,
        "flow_iat_mean": 100,
        "fwd_iat_mean": 80,
        "bwd_iat_mean": 400,
        "fwd_psh_flags": 2,
        "bwd_psh_flags": 1,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fin_flag_count": 0,
        "syn_flag_count": 80,
        "rst_flag_count": 20,
        "psh_flag_count": 3,
        "ack_flag_count": 40,
        "urg_flag_count": 0,
        "down_up_ratio": 0.1,
        "average_packet_size": 650,
        "fwd_header_length": 5000,
        "bwd_header_length": 600,
        "fwd_packets_per_s": 7000,
        "bwd_packets_per_s": 300,
        "packet_length_mean": 650,
        "packet_length_std": 90,
    },
    "SSH-Patator": {
        "flow_duration": 3e5,
        "total_fwd_packets": 40,
        "total_bwd_packets": 35,
        "total_length_fwd_packets": 4e3,
        "total_length_bwd_packets": 3.5e3,
        "fwd_packet_length_mean": 100,
        "bwd_packet_length_mean": 100,
        "flow_bytes_per_s": 2e4,
        "flow_packets_per_s": 120,
        "flow_iat_mean": 5e3,
        "fwd_iat_mean": 4e3,
        "bwd_iat_mean": 4.5e3,
        "fwd_psh_flags": 5,
        "bwd_psh_flags": 4,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fin_flag_count": 1,
        "syn_flag_count": 1,
        "rst_flag_count": 0,
        "psh_flag_count": 9,
        "ack_flag_count": 30,
        "urg_flag_count": 0,
        "down_up_ratio": 0.85,
        "average_packet_size": 100,
        "fwd_header_length": 800,
        "bwd_header_length": 700,
        "fwd_packets_per_s": 70,
        "bwd_packets_per_s": 60,
        "packet_length_mean": 100,
        "packet_length_std": 25,
    },
    "Web Attack – Sql Injection": {
        "flow_duration": 4e5,
        "total_fwd_packets": 30,
        "total_bwd_packets": 25,
        "total_length_fwd_packets": 1.2e4,
        "total_length_bwd_packets": 8e3,
        "fwd_packet_length_mean": 400,
        "bwd_packet_length_mean": 320,
        "flow_bytes_per_s": 5e4,
        "flow_packets_per_s": 90,
        "flow_iat_mean": 8e3,
        "fwd_iat_mean": 7e3,
        "bwd_iat_mean": 7.5e3,
        "fwd_psh_flags": 4,
        "bwd_psh_flags": 3,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fin_flag_count": 1,
        "syn_flag_count": 1,
        "rst_flag_count": 0,
        "psh_flag_count": 7,
        "ack_flag_count": 25,
        "urg_flag_count": 0,
        "down_up_ratio": 0.7,
        "average_packet_size": 360,
        "fwd_header_length": 600,
        "bwd_header_length": 500,
        "fwd_packets_per_s": 50,
        "bwd_packets_per_s": 40,
        "packet_length_mean": 360,
        "packet_length_std": 80,
    },
    "Bot": {
        "flow_duration": 2e6,
        "total_fwd_packets": 60,
        "total_bwd_packets": 55,
        "total_length_fwd_packets": 8e3,
        "total_length_bwd_packets": 7e3,
        "fwd_packet_length_mean": 130,
        "bwd_packet_length_mean": 125,
        "flow_bytes_per_s": 7e3,
        "flow_packets_per_s": 30,
        "flow_iat_mean": 3e4,
        "fwd_iat_mean": 3.2e4,
        "bwd_iat_mean": 3.1e4,
        "fwd_psh_flags": 2,
        "bwd_psh_flags": 2,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fin_flag_count": 1,
        "syn_flag_count": 1,
        "rst_flag_count": 0,
        "psh_flag_count": 4,
        "ack_flag_count": 50,
        "urg_flag_count": 0,
        "down_up_ratio": 0.9,
        "average_packet_size": 128,
        "fwd_header_length": 900,
        "bwd_header_length": 850,
        "fwd_packets_per_s": 16,
        "bwd_packets_per_s": 14,
        "packet_length_mean": 128,
        "packet_length_std": 20,
    },
    "Infiltration": {
        "flow_duration": 5e6,
        "total_fwd_packets": 120,
        "total_bwd_packets": 100,
        "total_length_fwd_packets": 8e4,
        "total_length_bwd_packets": 1.5e4,
        "fwd_packet_length_mean": 650,
        "bwd_packet_length_mean": 150,
        "flow_bytes_per_s": 2e4,
        "flow_packets_per_s": 45,
        "flow_iat_mean": 2e4,
        "fwd_iat_mean": 1.8e4,
        "bwd_iat_mean": 2.2e4,
        "fwd_psh_flags": 8,
        "bwd_psh_flags": 4,
        "fwd_urg_flags": 0,
        "bwd_urg_flags": 0,
        "fin_flag_count": 1,
        "syn_flag_count": 1,
        "rst_flag_count": 0,
        "psh_flag_count": 12,
        "ack_flag_count": 90,
        "urg_flag_count": 0,
        "down_up_ratio": 0.25,
        "average_packet_size": 430,
        "fwd_header_length": 2000,
        "bwd_header_length": 1600,
        "fwd_packets_per_s": 25,
        "bwd_packets_per_s": 20,
        "packet_length_mean": 430,
        "packet_length_std": 150,
    },
}


def _sample_entity_ids(
    n: int,
    rng: np.random.Generator,
    *,
    attack: bool,
) -> tuple[np.ndarray, np.ndarray]:
    # Separate address pools so session context for an attacker IP is coherent.
    # Reserve .201-.204 for scripted multi-stage campaigns.
    if attack:
        src = rng.integers(210, 240, size=n)
        dst = rng.integers(50, 120, size=n)
    else:
        src = rng.integers(10, 50, size=n)
        dst = rng.integers(50, 120, size=n)
    src_ip = np.array([f"192.168.10.{i}" for i in src])
    dst_ip = np.array([f"192.168.10.{i}" for i in dst])
    return src_ip, dst_ip


# Explicit multi-stage campaigns for the Campaign View demo
# (src_ip, ordered (label, minutes_offset) stages)
# Minute offsets kept within the default 15-min session gap so each
# scripted attacker forms one coherent campaign session.
CAMPAIGN_SCRIPTS: list[dict] = [
    {
        "src_ip": "192.168.10.201",
        "stages": [
            ("PortScan", 0),
            ("PortScan", 1),
            ("SSH-Patator", 3),
            ("SSH-Patator", 4),
            ("Web Attack – Sql Injection", 7),
            ("Bot", 10),
        ],
    },
    {
        "src_ip": "192.168.10.202",
        "stages": [
            ("PortScan", 0),
            ("SSH-Patator", 3),
            ("Infiltration", 7),
            ("Infiltration", 9),
        ],
    },
    {
        "src_ip": "192.168.10.203",
        "stages": [
            ("PortScan", 0),
            ("DoS Hulk", 4),
            ("DDoS", 7),
        ],
    },
    {
        "src_ip": "192.168.10.204",
        "stages": [
            ("PortScan", 0),
            ("SSH-Patator", 3),
            ("Bot", 6),
            ("Infiltration", 10),
        ],
    },
]


def _make_flow_row(
    *,
    label: str,
    src_ip: str,
    dst_ip: str,
    timestamp: pd.Timestamp,
    rng: np.random.Generator,
    noise_scale: float = 0.30,
) -> dict:
    profile = ATTACK_PROFILES.get(label, ATTACK_PROFILES["PortScan"])
    row = {
        col: max(
            0.0,
            float(rng.normal(profile[col], abs(profile[col]) * noise_scale + 1e-6)),
        )
        for col in FEATURE_COLUMNS
    }
    row["src_ip"] = src_ip
    row["dst_ip"] = dst_ip
    row["label"] = label
    row["timestamp"] = timestamp
    return row


def _generate_campaign_flows(rng: np.random.Generator) -> list[dict]:
    """Scripted attacker timelines: Discovery -> later kill-chain stages."""
    rows: list[dict] = []
    base = pd.Timestamp("2017-07-07 09:00:00")
    for script in CAMPAIGN_SCRIPTS:
        src_ip = script["src_ip"]
        for label, minutes in script["stages"]:
            if label not in ATTACK_PROFILES:
                # Skip unknown labels (e.g. FTP-Patator if profile missing)
                label = "SSH-Patator" if "SSH-Patator" in ATTACK_PROFILES else "PortScan"
            # 2-4 flows per stage, same src, spaced by seconds within the minute bucket
            n_flows = int(rng.integers(2, 5))
            for j in range(n_flows):
                dst = f"192.168.10.{int(rng.integers(50, 120))}"
                ts = base + pd.Timedelta(minutes=int(minutes), seconds=int(j * 20))
                rows.append(
                    _make_flow_row(
                        label=label,
                        src_ip=src_ip,
                        dst_ip=dst,
                        timestamp=ts,
                        rng=rng,
                        noise_scale=0.25,
                    )
                )
    return rows


def generate_synthetic_flows(
    n_benign: int = 8000,
    n_attack: int = 2000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate labeled synthetic network flows with CICIDS-like feature names.

    Includes controlled class overlap so Isolation Forest metrics are realistic
    (not trivially perfect) for demo/evaluation, plus explicit multi-stage
    attacker campaigns for the Campaign View.
    """
    rng = np.random.default_rng(random_state)
    attack_labels = [k for k in ATTACK_PROFILES if k != "BENIGN"]
    counts = {
        "BENIGN": n_benign,
        **{label: max(1, n_attack // len(attack_labels)) for label in attack_labels},
    }
    remainder = n_attack - sum(counts[l] for l in attack_labels)
    counts["PortScan"] += remainder

    rows: list[dict] = []
    for label, count in counts.items():
        profile = ATTACK_PROFILES[label]
        noise_scale = 0.35 if label == "BENIGN" else 0.45
        src_ip, dst_ip = _sample_entity_ids(count, rng, attack=(label != "BENIGN"))
        for i in range(count):
            use_profile = profile
            if label != "BENIGN" and rng.random() < 0.12:
                use_profile = {
                    k: 0.65 * ATTACK_PROFILES["BENIGN"][k] + 0.35 * profile[k]
                    for k in FEATURE_COLUMNS
                }
            elif label == "BENIGN" and rng.random() < 0.08:
                donor = ATTACK_PROFILES[attack_labels[int(rng.integers(0, len(attack_labels)))]]
                use_profile = {
                    k: 0.70 * profile[k] + 0.30 * donor[k] for k in FEATURE_COLUMNS
                }

            row = {
                col: max(
                    0.0,
                    float(rng.normal(use_profile[col], abs(use_profile[col]) * noise_scale + 1e-6)),
                )
                for col in FEATURE_COLUMNS
            }
            row["src_ip"] = src_ip[i]
            row["dst_ip"] = dst_ip[i]
            row["label"] = label
            row["timestamp"] = pd.Timestamp("2017-07-07") + pd.Timedelta(
                seconds=int(i * 3 + rng.integers(0, 3))
            )
            rows.append(row)

    rows.extend(_generate_campaign_flows(rng))
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
