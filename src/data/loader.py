"""Load registered datasets."""

from __future__ import annotations

import pandas as pd

from src.data.registry import get_dataset_filename
from src.utils import PathManager


def load_dataset(dataset_name: str, **read_csv_kwargs) -> pd.DataFrame:
    """Read a dataset by its registry name."""
    filename = get_dataset_filename(dataset_name)
    path_manager = PathManager()
    path = path_manager.get_data_path(filename, section="raw")
    df = pd.read_csv(path, **read_csv_kwargs)

    return df


__all__ = ["load_dataset"]
