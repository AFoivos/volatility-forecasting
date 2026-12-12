from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PathManager:
    """
    Διαχειρίζεται τα paths του project.

    Η class δεν γνωρίζει τίποτα για datasets ή registries.
    Δουλεύει μόνο με directories και filenames.
    """

    project_root: Path = Path(__file__).resolve().parents[2]

    @property
    def data_dir(self) -> Path:
        """
        Επιστρέφει το βασικό data directory.
        """
        return self.project_root / "data"

    def get_data_path(
        self,
        filename: str,
        *,
        section: str = "raw",
        must_exist: bool = True,
    ) -> Path:
        """
        Δημιουργεί το path ενός αρχείου μέσα σε data subdirectory.

        Παράμετροι
        ----------
        filename : str
            Το πραγματικό filename.

            Παράδειγμα:
            "ethusd_30m.csv"

        section : str, default="raw"
            Το data subdirectory.

            Επιτρεπόμενα:
            raw
            interim
            processed
            metadata

        must_exist : bool, default=True
            Αν είναι True, το αρχείο πρέπει ήδη να υπάρχει.

            Αν είναι False, απλώς δημιουργείται το Path object.
            Αυτό είναι χρήσιμο για output files.

        Επιστρέφει
        -------
        Path
            Το πλήρες absolute path.
        """

        allowed_sections = (
            "raw",
            "interim",
            "processed",
            "metadata",
        )

        if section not in allowed_sections:
            raise ValueError(
                f"Unknown data section: {section!r}. "
                f"Allowed sections: {allowed_sections}"
            )

        section_dir = self.data_dir / section

        path = section_dir / filename

        if must_exist and not path.exists():
            raise FileNotFoundError(
                f"File not found: {path}"
            )

        return path


__all__ = [
    "PathManager",
]