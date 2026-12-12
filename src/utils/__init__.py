"""
Δημόσιο API του package utils.

Το __init__.py συγκεντρώνει τα public objects
που θέλουμε να είναι διαθέσιμα όταν κάνουμε:

    from src.utils import ...
"""

from __future__ import annotations

from src.utils.paths import PathManager


__all__ = [
    "PathManager",
]