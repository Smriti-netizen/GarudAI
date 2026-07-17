"""Load and normalize CICIDS2017 CSV exports into a common schema."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cyber_resilience.config import FEATURE_COLUMNS, RAW_DIR

# Map common CICIDS2017 column names (with trailing spaces) → internal names
COLUMN_ALIASES: dict[str, str] = {
    "flow duration": "flow_duration",
    "total fwd packets": "total_fwd_packets",
    "total backward packets": "total_bwd_packets",
    "total length of fwd packets": "total_length_fwd_packets",
    "total length of bwd packets": "total_length_bwd_packets",
    "fwd packet length mean": "fwd_packet_length_mean",
    "bwd packet length mean": "bwd_packet_length_mean",
    "flow bytes/s": "flow_bytes_per_s",
    "flow packets/s": "flow_packets_per_s",
    "flow iat mean": "flow_iat_mean",
    "fwd iat mean": "fwd_iat_mean",
    "bwd iat mean": "bwd_iat_mean",
    "fwd psh flags": "fwd_psh_flags",
    "bwd psh flags": "bwd_psh_flags",
    "fwd urg flags": "fwd_urg_flags",
    "bwd urg flags": "bwd_urg_flags",
    "fin flag count": "fin_flag_count",
    "syn flag count": "syn_flag_count",
    "rst flag count": "rst_flag_count",
    "psh flag count": "psh_flag_count",
    "ack flag count": "ack_flag_count",
    "urg flag count": "urg_flag_count",
    "down/up ratio": "down_up_ratio",
    "average packet size": "average_packet_size",
    "fwd header length": "fwd_header_length",
    "bwd header length": "bwd_header_length",
    "fwd packets/s": "fwd_packets_per_s",
    "bwd packets/s": "bwd_packets_per_s",
    "packet length mean": "packet_length_mean",
    "packet length std": "packet_length_std",
    "source ip": "src_ip",
    "destination ip": "dst_ip",
    "src ip": "src_ip",
    "dst ip": "dst_ip",
    "label": "label",
    "timestamp": "timestamp",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[key]
    return df.rename(columns=renamed)


def discover_raw_csvs(raw_dir: Path | None = None) -> list[Path]:
    root = raw_dir or RAW_DIR
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.csv") if p.is_file())


def load_cicids_csvs(
    paths: list[Path] | None = None,
    sample_frac: float | None = 0.15,
    max_rows: int | None = 120_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load one or more CICIDS2017 CSVs and coerce them to the project schema."""
    csv_paths = paths or discover_raw_csvs()
    if not csv_paths:
        raise FileNotFoundError(
            f"No CICIDS2017 CSVs found under {RAW_DIR}. "
            "Place files there or run with --synthetic."
        )

    frames: list[pd.DataFrame] = []
    for path in csv_paths:
        chunk = pd.read_csv(path, low_memory=False)
        chunk = _normalize_columns(chunk)
        frames.append(chunk)

    df = pd.concat(frames, ignore_index=True)
    if sample_frac is not None and 0 < sample_frac < 1:
        df = df.sample(frac=sample_frac, random_state=random_state)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state)

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0

    if "label" not in df.columns:
        raise ValueError("CICIDS CSV missing Label column after normalization.")

    if "src_ip" not in df.columns:
        df["src_ip"] = "unknown"
    if "dst_ip" not in df.columns:
        df["dst_ip"] = "unknown"
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.Timestamp("2017-07-07")

    keep = FEATURE_COLUMNS + ["src_ip", "dst_ip", "label", "timestamp"]
    out = df[keep].copy()
    out["label"] = out["label"].astype(str).str.strip()
    for col in FEATURE_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out
