"""CLI entrypoint for selectively downloading OSV-5M images for prepared splits."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from geosolver.config import load_data_config
from geosolver.data.image_downloader import download_filtered_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Selectively download OSV-5M images matching prepared Parquet splits."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/europe.yaml"),
        help="Path to YAML data configuration file.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/images"),
        help="Directory where extracted JPEG images will be stored.",
    )
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=Path("data/tmp_zips"),
        help="Temporary directory for downloaded zip archives (deleted after extraction).",
    )
    parser.add_argument(
        "--max-zips-per-split",
        type=int,
        default=None,
        help="Optional limit of zip archives per split (useful for smoke tests).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test"],
        choices=["train", "test"],
        help="Which splits to download images for.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = load_data_config(args.config)
    summary = download_filtered_images(
        repo_id=cfg.dataset.repo_id,
        processed_dir=cfg.dataset.processed_dir,
        images_dir=args.images_dir,
        tmp_dir=args.tmp_dir,
        max_zips_per_split=args.max_zips_per_split,
        splits=tuple(args.splits),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
