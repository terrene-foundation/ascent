# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Unified data loading for ASCENT course — supports local, Jupyter, and Colab."""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import requests

logger = logging.getLogger(__name__)

# The data/ folder of the public course repository
_DOWNLOAD_URL = "https://raw.githubusercontent.com/terrene-foundation/ascent/main/data"

# Module subfolders of the data folder
_MODULES = {
    "ascent01",
    "ascent02",
    "ascent03",
    "ascent04",
    "ascent05",
    "ascent06",
    "ascent06-dl",
    "ascent07",
    "ascent08",
    "ascent09",
    "ascent10",
    "ascent_assessment",
}


def _is_colab() -> bool:
    """Detect if running inside Google Colab."""
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def _colab_data_root() -> Path:
    """The class data folder, for someone who has connected Google Drive in Colab."""
    return Path("/content/drive/MyDrive/ascent_data")


def _download(module: str, filename: str, cache: Path) -> Path:
    """Download a file from the public course repository into the cache folder."""
    url = f"{_DOWNLOAD_URL}/{module}/{filename}"
    logger.info("Downloading %s", url)
    try:
        response = requests.get(url, timeout=60)
        if response.status_code == 404:
            raise FileNotFoundError(f"The course has no data file {module}/{filename} ({url})")
        response.raise_for_status()
    except requests.RequestException as problem:
        raise ConnectionError(
            f"Could not download {module}/{filename} ({type(problem).__name__}). "
            "Check your internet connection, then run this again."
        ) from None
    if response.content.startswith(b"version https://git-lfs"):
        raise RuntimeError(f"{url} is only a Git LFS pointer, a short text without the data.")

    path = cache / module / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save under another name first, so that a stopped download leaves no broken file.
    part = path.with_name(path.name + ".part")
    part.write_bytes(response.content)
    part.replace(path)
    return path


def _read_file(path: Path) -> pl.DataFrame:
    """Read a data file into a polars DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(path, try_parse_dates=True)
    elif suffix == ".parquet":
        return pl.read_parquet(path)
    elif suffix == ".json":
        return pl.read_json(path)
    else:
        raise ValueError(
            f"Unsupported file format: {suffix}. Use .csv, .parquet, or .json"
        )


def _repo_data_dir() -> Path | None:
    """Find the repo-local data/ directory by walking up from cwd."""
    for parent in [Path.cwd(), *Path.cwd().parents]:
        candidate = parent / "data"
        if candidate.is_dir() and (parent / "pyproject.toml").exists():
            return candidate
    return None


class ASCENTDataLoader:
    """Load ASCENT course datasets with automatic source resolution.

    Resolution order:
    1. Colab: the Drive folder /content/drive/MyDrive/ascent_data/, if there is one.
       Elsewhere: the data/ folder of the course repository, if you are inside it.
    2. A file downloaded earlier, in .data_cache/
    3. A download from the public course repository into .data_cache/

    Usage:
        loader = ASCENTDataLoader()
        df = loader.load("ascent01", "hdb_resale.parquet")

    Shortcut:
        df = ASCENTDataLoader.ascent01("hdb_resale.parquet")
    """

    def __init__(self, cache_dir: Path | str | None = None):
        self._cache = Path(cache_dir) if cache_dir else Path.cwd() / ".data_cache"
        own_folder = _colab_data_root() if _is_colab() else _repo_data_dir()
        self._folders = [own_folder, self._cache] if own_folder else [self._cache]

    def load(self, module: str, filename: str) -> pl.DataFrame:
        """Load a dataset file as a polars DataFrame.

        Args:
            module: Module subfolder (e.g., "ascent01", "ascent_assessment")
            filename: File name within the module folder (e.g., "hdb_resale.parquet")

        Returns:
            polars DataFrame with the loaded data.
        """
        if module not in _MODULES:
            raise ValueError(
                f"Unknown module '{module}'. Available: {sorted(_MODULES)}"
            )

        for folder in self._folders:
            path = folder / module / filename
            if path.exists():
                break
        else:
            path = _download(module, filename, self._cache)

        logger.info("Loading %s/%s (%s)", module, filename, path)
        return _read_file(path)

    def list_files(self, module: str) -> list[str]:
        """List the data files of a module that are already on this machine."""
        if module not in _MODULES:
            raise ValueError(
                f"Unknown module '{module}'. Available: {sorted(_MODULES)}"
            )

        roots = [folder / module for folder in self._folders]
        return sorted({f.name for root in roots for f in root.glob("*") if f.is_file()})

    # ── Module shortcuts ──

    @classmethod
    def ascent01(cls, filename: str) -> pl.DataFrame:
        """Load from ascent01 (Python, Polars & Visualization)."""
        return cls().load("ascent01", filename)

    @classmethod
    def ascent02(cls, filename: str) -> pl.DataFrame:
        """Load from ascent02 (Statistics & Feature Engineering)."""
        return cls().load("ascent02", filename)

    @classmethod
    def ascent03(cls, filename: str) -> pl.DataFrame:
        """Load from ascent03 (Inferential Stats & Workflows)."""
        return cls().load("ascent03", filename)

    @classmethod
    def ascent04(cls, filename: str) -> pl.DataFrame:
        """Load from ascent04 (Supervised ML & Production Lifecycle)."""
        return cls().load("ascent04", filename)

    @classmethod
    def ascent05(cls, filename: str) -> pl.DataFrame:
        """Load from ascent05 (Unsupervised ML, Deep Learning & AI Agents)."""
        return cls().load("ascent05", filename)

    @classmethod
    def ascent06(cls, filename: str) -> pl.DataFrame:
        """Load from ascent06 (Deep Learning & Agents)."""
        return cls().load("ascent06", filename)

    @classmethod
    def assessment(cls, filename: str) -> pl.DataFrame:
        """Load from ascent_assessment (capstone datasets)."""
        return cls().load("ascent_assessment", filename)
