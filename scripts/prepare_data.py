#!/usr/bin/env python3
"""Download-ready data prep: CICIDS2017 from data/raw, or synthetic fallback."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.config import RAW_DIR, get_settings
from cyber_resilience.data.cicids import discover_raw_csvs, load_cicids_csvs
from cyber_resilience.data.preprocess import preprocess_dataframe, save_processed
from cyber_resilience.data.synthetic import generate_synthetic_flows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare flow dataset for training.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force synthetic CICIDS-like data (default if no raw CSVs found).",
    )
    parser.add_argument("--n-benign", type=int, default=8000)
    parser.add_argument("--n-attack", type=int, default=2000)
    parser.add_argument("--sample-frac", type=float, default=0.15)
    parser.add_argument("--max-rows", type=int, default=120000)
    args = parser.parse_args()

    settings = get_settings()
    raw_files = discover_raw_csvs()
    use_synthetic = args.synthetic or not raw_files

    if use_synthetic:
        print("Generating synthetic CICIDS-like flows...")
        raw = generate_synthetic_flows(
            n_benign=args.n_benign,
            n_attack=args.n_attack,
            random_state=settings.random_state,
        )
        source = "synthetic"
    else:
        print(f"Loading CICIDS2017 CSVs from {RAW_DIR} ({len(raw_files)} files)...")
        raw = load_cicids_csvs(
            sample_frac=args.sample_frac,
            max_rows=args.max_rows,
            random_state=settings.random_state,
        )
        source = "cicids2017"

    print(f"Raw rows: {len(raw):,} | source={source}")
    clean, _scaler = preprocess_dataframe(raw)
    out = save_processed(clean)
    attacks = int(clean["is_attack"].sum())
    print(f"Saved processed dataset -> {out}")
    print(f"Clean rows: {len(clean):,} | attacks: {attacks:,} | benign: {len(clean) - attacks:,}")


if __name__ == "__main__":
    main()
