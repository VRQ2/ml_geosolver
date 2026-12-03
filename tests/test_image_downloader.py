"""Unit tests for selective zip extraction in image_downloader."""

import zipfile
from pathlib import Path

from geosolver.data.image_downloader import _extract_matching_from_zip, _image_output_path


def test_extract_matching_from_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "00.zip"
    images_dir = tmp_path / "images"

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("subdir/ab123.jpg", b"fake-jpeg-1")
        zf.writestr("subdir/cd456.jpg", b"fake-jpeg-2")
        zf.writestr("subdir/ef789.jpg", b"fake-jpeg-skip")

    extracted = _extract_matching_from_zip(
        zip_path=zip_path,
        target_ids={"ab123", "cd456"},
        images_dir=images_dir,
    )

    assert extracted == 2
    assert _image_output_path(images_dir, "ab123").read_bytes() == b"fake-jpeg-1"
    assert _image_output_path(images_dir, "cd456").read_bytes() == b"fake-jpeg-2"
    assert not _image_output_path(images_dir, "ef789").exists()
