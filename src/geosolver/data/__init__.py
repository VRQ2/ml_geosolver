"""Data loading, filtering, splitting, image downloading, and H3 geocell partitioning."""

from geosolver.data.dataset import GeoDataset, build_transforms, resolve_image_path
from geosolver.data.h3_cells import AdaptiveH3Partitioner, CellRecord
from geosolver.data.image_downloader import discover_zip_files, download_filtered_images
from geosolver.data.osv5m_pipeline import (
    download_osv5m_metadata,
    filter_region_lazy,
    run_data_pipeline,
    split_train_val_grouped,
    subsample_by_group,
)

__all__ = [
    "AdaptiveH3Partitioner",
    "CellRecord",
    "GeoDataset",
    "build_transforms",
    "discover_zip_files",
    "download_filtered_images",
    "download_osv5m_metadata",
    "filter_region_lazy",
    "resolve_image_path",
    "run_data_pipeline",
    "split_train_val_grouped",
    "subsample_by_group",
]
