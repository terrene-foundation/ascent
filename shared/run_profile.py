# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Sync wrappers for async Kailash engines — used in M1 before async is taught."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import polars as pl

from kailash_ml import DataExplorer
from kailash_ml.engines.data_explorer import AlertConfig, DataProfile


def _wait_for(work: Coroutine[Any, Any, Any]) -> Any:
    """Run async work to its end, in a script or in a notebook.

    A notebook already runs an event loop in its main thread, so asyncio.run()
    fails there. It works in a thread of its own.
    """
    with ThreadPoolExecutor(max_workers=1) as thread:
        return thread.submit(asyncio.run, work).result()


def run_profile(df: pl.DataFrame) -> DataProfile:
    """Run DataExplorer.profile() synchronously.

    Wraps the async DataExplorer engine so M1 students can profile
    a DataFrame without understanding async/await.

    Args:
        df: Polars DataFrame to profile.

    Returns:
        DataProfile result with statistics, distributions, and quality metrics.
    """
    return _wait_for(DataExplorer().profile(df))


def run_compare(df_a: pl.DataFrame, df_b: pl.DataFrame) -> dict[str, Any]:
    """Run DataExplorer.compare() synchronously.

    Compare two DataFrames column by column — useful for before/after
    cleaning comparisons or cross-dataset analysis.

    Args:
        df_a: The first DataFrame, such as the data before cleaning.
        df_b: The second DataFrame, such as the data after cleaning.

    Returns:
        Dictionary with both profiles, the change in each shared column
        ("column_deltas"), and the columns that only one of them has.
    """
    return _wait_for(DataExplorer().compare(df_a, df_b))


def run_alerts(df: pl.DataFrame, limits: AlertConfig | None = None) -> list[dict[str, Any]]:
    """Profile a DataFrame and return its data quality alerts.

    Args:
        df: Polars DataFrame to check.
        limits: When to raise an alert, for example
            AlertConfig(high_null_pct_threshold=0.05) for more than 5% missing
            values. Without it, the default limits of kailash-ml apply.

    Returns:
        List of alert dictionaries: the type of problem, the column, and its value.
    """
    return _wait_for(DataExplorer(alert_config=limits).profile(df)).alerts
