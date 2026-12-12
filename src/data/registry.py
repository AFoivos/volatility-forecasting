"""Names and metadata of all datasets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetMetadata:
    """File name, symbol, asset class and bar length of a dataset."""

    filename: str
    symbol: str
    asset_class: str
    timeframe: str
    expected_frequency: str
    price_basis: str = "native"


DATASET_REGISTRY: dict[str, DatasetMetadata] = {
    "eurusd_1h_bid_ask": DatasetMetadata(
        filename="EURUSD_H1_BID_ASK.csv",
        symbol="EURUSD",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
        price_basis="bid",
    ),
    "xauusd_1h_bid_ask": DatasetMetadata(
        filename="XAUUSD_H1_BID_ASK.csv",
        symbol="XAUUSD",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
        price_basis="bid",
    ),
    "ethusd_30m": DatasetMetadata(
        filename="ethusd_30m.csv",
        symbol="ETHUSD",
        asset_class="crypto",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "btcusd_1m": DatasetMetadata(
        filename="btcusd_1m.csv",
        symbol="BTCUSD",
        asset_class="crypto",
        timeframe="1m",
        expected_frequency="1min",
    ),
    "brent_30m": DatasetMetadata(
        filename="brent_30m.csv",
        symbol="BRENT",
        asset_class="commodity",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "eu50_30m": DatasetMetadata(
        filename="eu50_30m.csv",
        symbol="EU50",
        asset_class="index",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "uk100_30m": DatasetMetadata(
        filename="uk100_30m.csv",
        symbol="UK100",
        asset_class="index",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "usoil_30m": DatasetMetadata(
        filename="usoil_30m.csv",
        symbol="USOIL",
        asset_class="commodity",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "xagusd_30m": DatasetMetadata(
        filename="xagusd_30m.csv",
        symbol="XAGUSD",
        asset_class="commodity",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "eurusd_30m": DatasetMetadata(
        filename="eurusd_30m.csv",
        symbol="EURUSD",
        asset_class="fx",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "spx500_30m": DatasetMetadata(
        filename="spx500_30m.csv",
        symbol="SPX500",
        asset_class="index",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "us100_30m": DatasetMetadata(
        filename="us100_30m.csv",
        symbol="US100",
        asset_class="index",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "xauusd_30m": DatasetMetadata(
        filename="xauusd_30m.csv",
        symbol="XAUUSD",
        asset_class="commodity",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "audjpy_1h": DatasetMetadata(
        filename="h1/AUDJPY_H1_BID_ASK.csv",
        symbol="AUDJPY",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "audusd_1h": DatasetMetadata(
        filename="h1/AUDUSD_H1_BID_ASK.csv",
        symbol="AUDUSD",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "brent_1h": DatasetMetadata(
        filename="h1/BRENT_H1_BID_ASK.csv",
        symbol="BRENT",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "copper_1h": DatasetMetadata(
        filename="h1/COPPER_H1_BID_ASK.csv",
        symbol="COPPER",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "dax40_1h": DatasetMetadata(
        filename="h1/DAX40_H1_BID_ASK.csv",
        symbol="DAX40",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "dxy_1h": DatasetMetadata(
        filename="h1/DXY_H1_BID_ASK.csv",
        symbol="DXY",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "eurostoxx50_1h": DatasetMetadata(
        filename="h1/EUROSTOXX50_H1_BID_ASK.csv",
        symbol="EUROSTOXX50",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "eurusd_1h": DatasetMetadata(
        filename="h1/EURUSD_H1_BID_ASK.csv",
        symbol="EURUSD",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "nasdaq100_1h": DatasetMetadata(
        filename="h1/NASDAQ100_H1_BID_ASK.csv",
        symbol="NASDAQ100",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "nikkei225_1h": DatasetMetadata(
        filename="h1/NIKKEI225_H1_BID_ASK.csv",
        symbol="NIKKEI225",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "sp500_1h": DatasetMetadata(
        filename="h1/SP500_H1_BID_ASK.csv",
        symbol="SP500",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "usdcad_1h": DatasetMetadata(
        filename="h1/USDCAD_H1_BID_ASK.csv",
        symbol="USDCAD",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "usdjpy_1h": DatasetMetadata(
        filename="h1/USDJPY_H1_BID_ASK.csv",
        symbol="USDJPY",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "usdnok_1h": DatasetMetadata(
        filename="h1/USDNOK_H1_BID_ASK.csv",
        symbol="USDNOK",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "vol_1h": DatasetMetadata(
        filename="h1/VOL_H1_BID_ASK.csv",
        symbol="VOL",
        asset_class="unknown",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "wti_1h": DatasetMetadata(
        filename="h1/WTI_H1_BID_ASK.csv",
        symbol="WTI",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "xagusd_1h": DatasetMetadata(
        filename="h1/XAGUSD_H1_BID_ASK.csv",
        symbol="XAGUSD",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "xauusd_1h": DatasetMetadata(
        filename="h1/XAUUSD_H1_BID_ASK.csv",
        symbol="XAUUSD",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
}


def get_dataset_metadata(dataset_name: str) -> DatasetMetadata:
    """Return the metadata of a dataset."""
    if dataset_name not in DATASET_REGISTRY:
        available = sorted(DATASET_REGISTRY.keys())

        raise KeyError(f"Unknown dataset: {dataset_name!r}. Available datasets: {available}")

    return DATASET_REGISTRY[dataset_name]


def get_dataset_filename(dataset_name: str) -> str:
    """Return the CSV file name of a dataset."""
    metadata = get_dataset_metadata(dataset_name)

    return metadata.filename


__all__ = ["DatasetMetadata", "DATASET_REGISTRY", "get_dataset_metadata", "get_dataset_filename"]
