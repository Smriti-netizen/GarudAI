from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from cyber_resilience.config import FEATURE_COLUMNS, PROCESSED_DIR, get_settings


def preprocess_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Clean, impute, and standardize flow features. Returns cleaned frame + fitted scaler."""
    work = df.copy()
    work["label"] = work["label"].astype(str).str.strip()
    work["is_attack"] = (work["label"].str.upper() != "BENIGN").astype(int)

    for col in FEATURE_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan)

    medians = work[FEATURE_COLUMNS].median(numeric_only=True)
    work[FEATURE_COLUMNS] = work[FEATURE_COLUMNS].fillna(medians)
    work = work.dropna(subset=FEATURE_COLUMNS)

    # Clip extreme tails to keep Isolation Forest stable
    for col in FEATURE_COLUMNS:
        lo, hi = work[col].quantile(0.001), work[col].quantile(0.999)
        work[col] = work[col].clip(lo, hi)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(work[FEATURE_COLUMNS])
    scaled_df = pd.DataFrame(scaled, columns=FEATURE_COLUMNS, index=work.index)
    for col in FEATURE_COLUMNS:
        work[f"scaled_{col}"] = scaled_df[col]

    work = work.reset_index(drop=True)
    work["flow_id"] = work.index.astype(str)
    if "timestamp" in work.columns:
        work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
        work["timestamp"] = work["timestamp"].fillna(pd.Timestamp("2017-07-07"))
    else:
        work["timestamp"] = pd.Timestamp("2017-07-07")

    return work, scaler


def save_processed(df: pd.DataFrame, path: Path | None = None) -> Path:
    settings = get_settings()
    out = path or settings.processed_csv
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def load_processed(path: Path | None = None) -> pd.DataFrame:
    settings = get_settings()
    csv_path = path or settings.processed_csv
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {csv_path}. Run scripts/prepare_data.py first."
        )
    df = pd.read_csv(csv_path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def scaled_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [f"scaled_{c}" for c in FEATURE_COLUMNS]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing scaled feature columns: {missing[:5]}")
    return df[cols].to_numpy(dtype=np.float64)


def ensure_processed_dir() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    return PROCESSED_DIR
