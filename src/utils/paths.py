"""Project folders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PathManager:
    """Find files under data/."""

    project_root: Path = Path(__file__).resolve().parents[2]

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    def get_data_path(
        self, filename: str, *, section: str = "raw", must_exist: bool = True
    ) -> Path:
        """Return the path of a data file."""
        allowed_sections = ("raw", "interim", "processed", "metadata")

        if section not in allowed_sections:
            raise ValueError(
                f"Unknown data section: {section!r}. Allowed sections: {allowed_sections}"
            )

        section_dir = self.data_dir / section
        path = section_dir / filename

        if must_exist and not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        return path


__all__ = ["PathManager"]
