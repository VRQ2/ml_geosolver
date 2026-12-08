"""Selective OSV-5M image downloader for filtered train/val/test Parquet splits."""

from __future__ import annotations

import json
import logging
import shutil
import zipfile
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

logger = logging.getLogger(__name__)


def discover_zip_files(repo_id: str) -> tuple[list[str], list[str]]:
    """List train and test image zip archives in an OSV-5M Hugging Face repo."""
    api = HfApi()
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    train_zips = sorted(f for f in all_files if f.endswith(".zip") and "train" in f.lower())
    test_zips = sorted(f for f in all_files if f.endswith(".zip") and "test" in f.lower())
    return train_zips, test_zips


def _image_output_path(images_dir: Path, image_id: str) -> Path:
    prefix = image_id[:2] if len(image_id) >= 2 else "00"
    return images_dir / prefix / f"{image_id}.jpg"


def _load_target_ids(parquet_paths: list[Path]) -> set[str]:
    ids: set[str] = set()
    for p in parquet_paths:
        if p.exists():
            df = pl.read_parquet(p, columns=["id"])
            ids.update(str(x) for x in df["id"].to_list())
    return ids


def _extract_matching_from_zip(
    zip_path: Path,
    target_ids: set[str],
    images_dir: Path,
) -> int:
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            stem = Path(info.filename).stem
            if stem not in target_ids:
                continue

            out_path = _image_output_path(images_dir, stem)
            if not out_path.exists():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(zf.read(info))
            extracted += 1
    return extracted


def _process_zip_group(
    repo_id: str,
    zip_files: list[str],
    target_ids: set[str],
    images_dir: Path,
    tmp_dir: Path,
    completed_zips: set[str],
    state_file: Path,
    max_zips: int | None = None,
) -> int:
    remaining_ids = {
        img_id for img_id in target_ids if not _image_output_path(images_dir, img_id).exists()
    }
    if not remaining_ids:
        logger.info("All %d target images already exist on disk.", len(target_ids))
        return 0

    total_extracted = 0
    zips_to_process = [z for z in zip_files if z not in completed_zips]
    if max_zips is not None:
        zips_to_process = zips_to_process[:max_zips]

    for zip_name in tqdm(zips_to_process, desc="Processing OSV-5M archives"):
        if not remaining_ids:
            break

        local_zip = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=zip_name,
                repo_type="dataset",
                local_dir=str(tmp_dir),
            )
        )
        try:
            count = _extract_matching_from_zip(local_zip, remaining_ids, images_dir)
            total_extracted += count
            remaining_ids = {
                img_id
                for img_id in remaining_ids
                if not _image_output_path(images_dir, img_id).exists()
            }
        finally:
            if local_zip.exists():
                local_zip.unlink()

        completed_zips.add(zip_name)
        state_file.write_text(json.dumps(sorted(completed_zips), indent=2), encoding="utf-8")

    return total_extracted


def download_filtered_images(
    repo_id: str,
    processed_dir: str | Path,
    images_dir: str | Path,
    tmp_dir: str | Path = "data/tmp_zips",
    max_zips_per_split: int | None = None,
    splits: tuple[str, ...] = ("train", "test"),
) -> dict[str, int]:
    """Download only images matching `train.parquet`, `val.parquet`, and `test.parquet`."""
    proc_path = Path(processed_dir)
    img_path = Path(images_dir)
    tmp_path = Path(tmp_dir)
    img_path.mkdir(parents=True, exist_ok=True)
    tmp_path.mkdir(parents=True, exist_ok=True)

    state_file = img_path / ".completed_zips.json"
    completed_zips: set[str] = (
        set(json.loads(state_file.read_text(encoding="utf-8"))) if state_file.exists() else set()
    )

    train_val_ids = _load_target_ids([proc_path / "train.parquet", proc_path / "val.parquet"])
    test_ids = _load_target_ids([proc_path / "test.parquet"])

    train_zips, test_zips = discover_zip_files(repo_id)
    logger.info(
        "Found %d train zips and %d test zips in %s.", len(train_zips), len(test_zips), repo_id
    )

    extracted_train = 0
    if "train" in splits:
        extracted_train = _process_zip_group(
            repo_id=repo_id,
            zip_files=train_zips,
            target_ids=train_val_ids,
            images_dir=img_path,
            tmp_dir=tmp_path,
            completed_zips=completed_zips,
            state_file=state_file,
            max_zips=max_zips_per_split,
        )

    extracted_test = 0
    if "test" in splits:
        extracted_test = _process_zip_group(
            repo_id=repo_id,
            zip_files=test_zips,
            target_ids=test_ids,
            images_dir=img_path,
            tmp_dir=tmp_path,
            completed_zips=completed_zips,
            state_file=state_file,
            max_zips=max_zips_per_split,
        )

    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    present_train_val = sum(
        1 for img_id in train_val_ids if _image_output_path(img_path, img_id).exists()
    )
    present_test = sum(1 for img_id in test_ids if _image_output_path(img_path, img_id).exists())

    summary = {
        "target_train_val": len(train_val_ids),
        "present_train_val": present_train_val,
        "target_test": len(test_ids),
        "present_test": present_test,
        "newly_extracted_train_val": extracted_train,
        "newly_extracted_test": extracted_test,
    }
    (img_path / "image_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
