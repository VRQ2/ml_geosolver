"""CLI entrypoint for downloading OSV-5M metadata and generating H3 geocells."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from geosolver.config import load_data_config
from geosolver.data.osv5m_pipeline import run_data_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download OSV-5M metadata, filter region, and build balanced H3 geocells."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/europe.yaml"),
        help="Path to YAML data configuration file.",
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=None,
        help="Optional local path to train.csv (skips Hugging Face download).",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=None,
        help="Optional local path to test.csv (skips Hugging Face download).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = load_data_config(args.config)
    stats = run_data_pipeline(
        cfg,
        train_csv_override=args.train_csv,
        test_csv_override=args.test_csv,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
