"""Load, check and clean a dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.data.loader import load_dataset
from src.data.registry import get_dataset_metadata
from src.data.temporal_validation import TemporalValidator
from src.data.timestamps import TimestampNormalizer
from src.data.validation import DatasetValidator
from src.data.cleaning import DatasetCleaner
from src.data.quote_ohlc import QuoteOHLCAdapter


@dataclass(frozen=True)
class DataPipeline:
    """Run the data steps in order. Each step can be switched off."""

    validate: bool = True
    normalize_timestamp: bool = True
    validate_temporal: bool = True
    clean: bool = True
    cleaner: DatasetCleaner = field(default_factory=DatasetCleaner)

    def __post_init__(self) -> None:
        if self.validate_temporal and not self.normalize_timestamp:
            raise ValueError(
                "Temporal validation requires timestamp normalization. "
                "Set normalize_timestamp=True or validate_temporal=False."
            )
        if self.clean and not self.normalize_timestamp:
            raise ValueError(
                "Dataset cleaning requires timestamp normalization. "
                "Set normalize_timestamp=True or clean=False."
            )

    def run(self, dataset_name: str, **read_csv_kwargs) -> pd.DataFrame:
        """Return the prepared DataFrame."""
        df = load_dataset(dataset_name, **read_csv_kwargs)
        metadata = get_dataset_metadata(dataset_name)
        if metadata.price_basis != "native":
            df = QuoteOHLCAdapter(metadata.price_basis).transform(df)

        if self.validate:
            validator = DatasetValidator()
            validator.validate(df)

        if self.normalize_timestamp:
            timestamp_normalizer = TimestampNormalizer()
            df = timestamp_normalizer.normalize(df)

        if self.validate_temporal:
            metadata = get_dataset_metadata(dataset_name)
            temporal_validator = TemporalValidator(expected_frequency=metadata.expected_frequency)
            temporal_validator.validate(df)

        if self.clean:
            df = self.cleaner.clean(df)

        return df


__all__ = ["DataPipeline"]
