"""Αποθήκευση forecasting run σε χωριστό, ελέγξιμο artifact bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

from src.evaluation.forecast_ledger import write_forecast_ledger
from src.utils import PathManager

if TYPE_CHECKING:
    from src.models.volatility_pipeline import VolatilityForecastResult


def _write_identical_or_new(path: Path, content: str) -> None:
    """Idempotent atomic write. Αλλαγμένο υπάρχον artifact απορρίπτεται."""
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Existing artifact has different content: {path}")
        return
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent,
        suffix=".tmp", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_volatility_run(
    result: VolatilityForecastResult,
    *,
    research_metadata: dict | None = None,
) -> dict[str, Path]:
    """Γράφει ledger/latest/metrics/audit/manifest σε content-addressed folder.

    Returns
    -------
    dict[str, Path]
        Absolute paths των artifacts στο data/processed/forecast_runs/.

    Notes
    -----
    Το run_id περιλαμβάνει source/config/code/runtime fingerprints. Δεν
    χρησιμοποιούμε τα filenames των παλιών frozen30m ledgers. Τα latest
    forecasts έχουν χωριστό schema και δεν παριστάνουν scored ledger rows.
    Optional research_metadata records notebook diagnostic/gate settings
    and contributes to the bundle ID; the engine run ID remains traceable.
    """
    manifest = dict(result.manifest)
    if research_metadata is not None:
        manifest["forecast_run_id"] = manifest.pop("run_id")
        manifest["research_metadata"] = research_metadata
        manifest["run_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    directory = PathManager().get_data_path(
        f"forecast_runs/notebook20/{manifest['dataset']}/{manifest['run_id']}",
        section="processed", must_exist=False,
    )
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    frames = {
        "latest_forecasts": result.latest_forecasts,
        "unscored_forecasts": result.unscored_forecasts,
        "metrics": result.metrics,
        "fold_audit": result.fold_audit,
    }
    if not result.ledger.empty:
        paths["forecast_ledger"] = directory / "forecast_ledger.csv"
        write_forecast_ledger(result.ledger, paths["forecast_ledger"])
    for name, frame in frames.items():
        path = directory / f"{name}.csv"
        _write_identical_or_new(
            path, frame.to_csv(index=name == "unscored_forecasts", float_format="%.17g"),
        )
        paths[name] = path
    manifest["artifacts_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
    }
    paths["manifest"] = directory / "manifest.json"
    _write_identical_or_new(
        paths["manifest"], json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return paths


__all__ = ["save_volatility_run"]
