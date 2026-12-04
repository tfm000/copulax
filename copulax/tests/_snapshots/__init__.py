"""Recorded outputs of the library's public methods, and their comparison.

:mod:`copulax.tests._snapshots.store` keeps the recorded outputs on disk with
their hashes and compares two arrays in an exact and a tolerant mode.
:mod:`copulax.tests._snapshots.cases` lists the recorded calls and the inputs they
read, :mod:`copulax.tests._snapshots.driver` evaluates them in child interpreters,
and ``python -m copulax.tests._snapshots`` records and checks them (see
:mod:`copulax.tests._snapshots.__main__`).  This module imports nothing but
:mod:`pathlib`, so that importing the package computes nothing.
"""

from pathlib import Path

__all__ = ["DATA"]

#: The folder of the recorded store: ``inputs.npz``, ``float64/``, ``float32/`` and
#: ``manifest.json``.
DATA: Path = Path(__file__).resolve().parent / "data"
