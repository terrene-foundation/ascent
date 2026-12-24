# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""The helpers in shared/ fit the installed SDK, and the data loader finds data.

Run: uv run pytest tests/test_shared.py -v
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from kailash_ml.engines.data_explorer import AlertConfig

from shared import ASCENTDataLoader, data_loader, run_alerts, run_compare, run_profile
from shared.kailash_helpers import get_connection_manager

BEFORE = pl.DataFrame({"price": [1.0, 2.0, None, 9.0], "town": ["A", "B", "B", "C"]})
AFTER = BEFORE.drop_nulls()


def check_the_wrappers() -> None:
    assert run_profile(BEFORE).n_rows == 4
    result = run_compare(BEFORE, AFTER)
    assert result["shape_comparison"]["rows_b"] == 3
    assert {delta["column"] for delta in result["column_deltas"]} == {"price", "town"}
    limits = AlertConfig(high_null_pct_threshold=0.5)
    assert "high_nulls" in {alert["type"] for alert in run_alerts(BEFORE)}
    assert "high_nulls" not in {alert["type"] for alert in run_alerts(BEFORE, limits)}


def test_the_wrappers_work_in_a_script() -> None:
    check_the_wrappers()


def test_the_wrappers_work_in_a_notebook() -> None:
    async def cell() -> None:  # a notebook cell runs inside an event loop
        check_the_wrappers()

    asyncio.run(cell())


def test_connection_manager_opens(tmp_path: Path) -> None:
    async def open_and_close() -> None:
        manager = get_connection_manager(f"sqlite:///{tmp_path / 'test.db'}")
        await manager.initialize()
        await manager.close()

    asyncio.run(open_and_close())


# ── The data loader ──────────────────────────────────────────────────────────


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """An empty folder and a web site with one file; returns the files asked for."""
    asked: list[str] = []

    def get(url: str, **_: object) -> SimpleNamespace:
        asked.append(url.split("/data/")[1])
        found = url.endswith("ascent01/rain.csv")
        return SimpleNamespace(
            status_code=200 if found else 404, content=b"mm\n5\n", raise_for_status=lambda: None
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_loader.requests, "get", get)
    return asked


@pytest.mark.parametrize("colab", [False, True])
def test_a_missing_file_is_downloaded_once(
    colab: bool, downloads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_loader, "_is_colab", lambda: colab)
    monkeypatch.setattr(data_loader, "_colab_data_root", lambda: Path("no-drive"))
    for _ in range(2):
        assert ASCENTDataLoader().load("ascent01", "rain.csv")["mm"].to_list() == [5]
    assert downloads == ["ascent01/rain.csv"]
    assert ASCENTDataLoader().list_files("ascent01") == ["rain.csv"]


def test_the_class_folder_in_drive_comes_first(
    downloads: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive = tmp_path / "drive"
    (drive / "ascent01").mkdir(parents=True)
    (drive / "ascent01" / "rain.csv").write_text("mm\n7\n")
    monkeypatch.setattr(data_loader, "_is_colab", lambda: True)
    monkeypatch.setattr(data_loader, "_colab_data_root", lambda: drive)
    assert ASCENTDataLoader().load("ascent01", "rain.csv")["mm"].to_list() == [7]
    assert downloads == []


def test_a_git_lfs_pointer_is_not_taken_for_data(
    downloads: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pointer = SimpleNamespace(
        status_code=200,
        content=b"version https://git-lfs.github.com/spec/v1\n",
        raise_for_status=lambda: None,
    )
    monkeypatch.setattr(data_loader.requests, "get", lambda url, **_: pointer)
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        ASCENTDataLoader().load("ascent01", "rain.csv")
    assert not (tmp_path / ".data_cache").exists()


def test_no_internet_gives_one_plain_sentence(
    downloads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_internet(url: str, **_: object) -> None:
        raise data_loader.requests.ConnectionError("a long technical text")

    monkeypatch.setattr(data_loader.requests, "get", no_internet)
    with pytest.raises(ConnectionError, match="Check your internet connection") as caught:
        ASCENTDataLoader().load("ascent01", "rain.csv")
    assert "technical" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_a_wrong_name_says_which_file_is_missing(downloads: list[str]) -> None:
    with pytest.raises(FileNotFoundError, match="ascent01/snow.csv"):
        ASCENTDataLoader().load("ascent01", "snow.csv")
