# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT02 — Exercise 8: Feature Store and Capstone Project
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Use FeatureStore to persist, version, and retrieve features
#   with point-in-time correctness. Demonstrate data lineage — design,
#   execute, analyze, and report the full feature lifecycle.
#
# TASKS:
#   1. Connect to FeatureStore (one database file, shared with ExperimentTracker)
#   2. Define FeatureSchema with typed fields and versioning
#   3. Compute and store features
#   4. Retrieve features at different points in time (leakage prevention)
#   5. Version the schema and store updated features
#   6. Demonstrate data lineage: record which features a model was trained on
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import polars as pl
from kailash.db.connection import ConnectionManager
from kailash_ml import FeatureStore
from kailash_ml.engines.experiment_tracker import ExperimentTracker
from kailash_ml.types import FeatureSchema, FeatureField

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
hdb = loader.load("ascent01", "hdb_resale.parquet")

# Add a real date column, and leave out sales with no floor area or storey recorded
# (the features below need both)
hdb = hdb.with_columns(
    pl.col("month").str.to_date("%Y-%m").alias("transaction_date")
).drop_nulls(["floor_area_sqm", "storey_range"])


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Define FeatureSchema with typed fields
# ══════════════════════════════════════════════════════════════════════

# Version 1: Basic property features
property_schema_v1 = FeatureSchema(
    name=____,  # Hint: "hdb_property_features"
    features=[
        # TODO: FeatureField for floor_area_sqm (float64, nullable=False)
        ____,  # Hint: FeatureField(name="floor_area_sqm", dtype="float64", nullable=False, description="Floor area in square metres")
        # TODO: FeatureField for town_avg_price (float64, nullable=True)
        ____,  # Hint: FeatureField(name="town_avg_price", dtype="float64", nullable=True, description="Average resale price in the same town, all earlier months")
        # TODO: FeatureField for storey_midpoint (float64, nullable=False)
        ____,  # Hint: FeatureField(name="storey_midpoint", dtype="float64", nullable=False, description="Midpoint of storey range")
        # TODO: FeatureField for price_per_sqm (float64, nullable=False)
        ____,  # Hint: FeatureField(name="price_per_sqm", dtype="float64", nullable=False, description="Price per square metre: what a model predicts, NOT an input")
    ],
    # TODO: The column that identifies each row, and the column that dates it
    entity_id_column=____,  # Hint: "transaction_id"
    timestamp_column=____,  # Hint: "transaction_date"
    version=1,
)

print("=== FeatureSchema v1 ===")
print(f"Name: {property_schema_v1.name}")
print(f"Version: {property_schema_v1.version}")
for f in property_schema_v1.features:
    print(f"  {f.name}: {f.dtype} — {f.description}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Compute and store features
# ══════════════════════════════════════════════════════════════════════


# Compute features from raw data
def compute_v1_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute version 1 property features."""
    # Town-level average price as a location feature.
    # Use EARLIER months only: an average over all years would let a 2018 sale
    # "see" 2024 prices. That is leakage, the mistake this exercise is about.
    town_avg = (
        df.group_by("town", "transaction_date")
        .agg(
            pl.col("resale_price").sum().alias("month_total"),
            pl.len().alias("month_sales"),
        )
        .sort("town", "transaction_date")
        .with_columns(
            # shift(1) moves the running totals down one month, leaving out this month
            (
                pl.col("month_total").cum_sum().shift(1).over("town")
                / pl.col("month_sales").cum_sum().shift(1).over("town")
            ).alias("town_avg_price")
        )
        .select("town", "transaction_date", "town_avg_price")
    )
    return (
        df.with_row_index("transaction_id")
        .with_columns(
            # Parse storey range to midpoint
            (
                (
                    pl.col("storey_range").str.extract(r"(\d+)", 1).cast(pl.Float64)
                    + pl.col("storey_range")
                    .str.extract(r"TO (\d+)", 1)
                    .cast(pl.Float64)
                )
                / 2
            ).alias("storey_midpoint"),
            # Price per sqm
            (pl.col("resale_price") / pl.col("floor_area_sqm")).alias("price_per_sqm"),
        )
        .join(town_avg, on=["town", "transaction_date"], how="left")
    )


features_v1 = compute_v1_features(hdb)
print(f"\nComputed v1 features: {features_v1.shape}")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Version the schema — add market context features
# ══════════════════════════════════════════════════════════════════════

# Version 2 adds neighbourhood market features
# FeatureStore uses schema name as unique key — versioned schemas need distinct names
property_schema_v2 = FeatureSchema(
    name="hdb_property_features_v2",
    features=[
        *property_schema_v1.features,
        # TODO: FeatureField for town_median_price (float64, nullable=True)
        ____,  # Hint: FeatureField(name="town_median_price", dtype="float64", nullable=True, description="Average of the town's monthly median prices, previous 6 months")
        # TODO: FeatureField for town_transaction_volume (int64, nullable=True)
        ____,  # Hint: FeatureField(name="town_transaction_volume", dtype="int64", nullable=True, description="Number of sales in the town, previous 6 months")
        # TODO: FeatureField for town_price_trend (float64, nullable=True)
        ____,  # Hint: FeatureField(name="town_price_trend", dtype="float64", nullable=True, description="Change in the town's median price over the previous 6 months, %")
    ],
    entity_id_column="transaction_id",
    timestamp_column="transaction_date",
    version=2,
)


def compute_v2_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute v2 features including market context."""
    # Start with v1 features
    result = compute_v1_features(df)

    # Compute trailing 6-month town-level statistics
    # group_by_dynamic requires data sorted by the time column
    result = result.sort("transaction_date")
    town_stats = (
        result.group_by_dynamic("transaction_date", every="1mo", group_by="town")
        .agg(
            pl.col("resale_price").median().alias("monthly_median"),
            pl.col("resale_price").count().alias("monthly_volume"),
        )
        .sort("town", "transaction_date")
    )

    # 6-month rolling stats per town. shift(1) again leaves out the current month.
    town_stats = town_stats.with_columns(
        pl.col("monthly_median")
        .shift(1)
        .rolling_mean(window_size=6)
        .over("town")
        .alias("town_median_price"),
        pl.col("monthly_volume")
        .shift(1)
        .rolling_sum(window_size=6)
        .over("town")
        .alias("town_transaction_volume"),
        (
            (
                pl.col("monthly_median").shift(1).over("town")
                / pl.col("monthly_median").shift(7).over("town")
                - 1
            )
            * 100
        ).alias("town_price_trend"),
    )

    # Join back to transactions
    result = result.join(
        town_stats.select(
            "town",
            "transaction_date",
            "town_median_price",
            "town_transaction_volume",
            "town_price_trend",
        ),
        on=["town", "transaction_date"],
        how="left",
    )

    return result


features_v2 = compute_v2_features(hdb)


# ══════════════════════════════════════════════════════════════════════
# All async work in a single event loop to avoid cross-loop issues
# ══════════════════════════════════════════════════════════════════════


async def main():
    # ── TASK 1: Connect to FeatureStore ──────────────────────────────
    # Start from an empty database file, so you can run this exercise again
    for ending in ("", "-shm", "-wal", "-journal"):
        Path(f"ascent02_feature_store.db{ending}").unlink(missing_ok=True)

    # TODO: Create a ConnectionManager for that file
    conn = ____  # Hint: ConnectionManager("sqlite:///ascent02_feature_store.db")
    await conn.initialize()

    # TODO: Create a FeatureStore with table_prefix="kml_feat_"
    fs = ____  # Hint: FeatureStore(conn, table_prefix="kml_feat_")
    await fs.initialize()

    # TODO: Create an ExperimentTracker on the same connection
    tracker = ____  # Hint: ExperimentTracker(conn)

    # ── TASK 3: Register schema and store features ───────────────────
    # TODO: Register the v1 schema with the FeatureStore
    await ____  # Hint: fs.register_features(property_schema_v1)
    print(f"Registered schema: {property_schema_v1.name} v{property_schema_v1.version}")

    # TODO: Store the computed v1 features
    row_count = await ____  # Hint: fs.store(features_v1, property_schema_v1)
    print(f"Stored {row_count:,} feature rows")

    # ── TASK 4: Retrieve features at different points in time ────────
    # This is the KEY concept: point-in-time retrieval prevents leakage.
    # If training a model to predict prices at time T, you must only use
    # features computed from data BEFORE time T.

    # We start in August 2017 because the data begins in January 2017: the first
    # months have too few earlier months to compute the town features from.
    # `end` is included, so to get everything BEFORE 1 January 2023 we stop at
    # 31 December 2022.
    # The store compares dates as text, and "2017-08-01" counts as earlier than
    # "2017-08-01T00:00:00". A start of 1 August would leave out the sales dated 1 August,
    # so we start one day earlier.
    # TODO: Get the v1 rows from August 2017 up to and including 2022-12-31
    features_jan_2023 = await ____  # Hint: fs.get_training_set(schema=property_schema_v1, start=datetime(2017, 7, 31), end=datetime(2022, 12, 31))
    print(f"\n=== Point-in-Time Retrieval ===")
    print(f"Sales before 2023-01-01: {features_jan_2023.height:,} rows")

    # TODO: The same, one year later: up to and including 2023-12-31
    features_jan_2024 = await ____  # Hint: fs.get_training_set(schema=property_schema_v1, start=datetime(2017, 7, 31), end=datetime(2023, 12, 31))
    print(f"Sales before 2024-01-01: {features_jan_2024.height:,} rows")

    delta = features_jan_2024.height - features_jan_2023.height
    print(f"Additional transactions in 2023: {delta:,}")

    print("\n--- Leakage Prevention ---")
    print("To predict prices at T=2023-01-01:")
    print("  ✓ Use the sales before 2023-01-01")
    print("  ✗ The sales before 2024-01-01 would include a year of the future")

    # ── TASK 5: Store v2 features ────────────────────────────────────
    # TODO: Register the v2 schema
    await ____  # Hint: fs.register_features(property_schema_v2)
    print(
        f"\nRegistered schema: {property_schema_v2.name} v{property_schema_v2.version}"
    )

    # TODO: Store the v2 features
    row_count_v2 = await ____  # Hint: fs.store(features_v2, property_schema_v2)
    print(f"Stored {row_count_v2:,} v2 feature rows")

    # TODO: List every schema in the store
    schemas = await ____  # Hint: fs.list_schemas()
    print(f"Available schemas: {schemas}")

    # ── TASK 6: Data lineage — what data trained this model? ─────────
    # Get the v2 rows a model would be trained on: sales before 1 January 2023
    train_v2 = await fs.get_training_set(
        schema=property_schema_v2,
        start=datetime(2017, 7, 31),
        end=datetime(2022, 12, 31),
    )

    # No model is trained in this exercise. The scores below are made-up examples
    # that show WHERE a real model's scores would go (real training is Module 3).
    await tracker.create_experiment(
        name="ascent02_feature_store_lifecycle",
        description="FeatureStore lifecycle demonstration",
        tags={"module": "ascent02", "topic": "lineage"},
    )

    async with tracker.run(
        "ascent02_feature_store_lifecycle", run_name="hdb_price_model_v1"
    ) as run:
        await run.log_params(
            {
                # TODO: Record which feature schema was used
                "feature_schema": ____,  # Hint: "hdb_property_features_v2"
                "feature_version": "2",
                "data_before": "2023-01-01",
                # TODO: Record the number of training rows, as text
                "train_rows": ____,  # Hint: str(train_v2.height)
                "model_type": "example only, no model trained",
            }
        )
        await run.log_metrics(
            {
                "rmse": 45_000.0,
                "r2": 0.87,
                "mae": 32_000.0,
            }
        )
        await run.set_tag("purpose", "lineage-demo")
        run_id = run.run_id

    print(f"\n=== Data Lineage ===")
    print(f"Model run: {run_id}")
    print(f"  → Uses feature schema: hdb_property_features_v2")
    print(f"  → Sales before: 2023-01-01")
    print(f"  → Training rows: {train_v2.height:,}")
    print(f"  → Source: HDB resale data (data.gov.sg)")
    print()
    print("If a regulator asks 'what data trained this model?', you can answer:")
    print(f"  1. Model ID: {run_id}")
    print(f"  2. Feature schema: hdb_property_features_v2 (6 inputs + the target)")
    print(f"  3. Point-in-time cutoff: only sales before 2023-01-01")
    print(f"  4. Training data: {train_v2.height:,} HDB transactions")
    print(f"  5. Source: data.gov.sg resale flat prices")

    # Clean up
    await conn.close()


asyncio.run(main())

print("\n✓ Exercise 8 complete — FeatureStore lifecycle and capstone project")
print(
    "  Key concepts: point-in-time retrieval, schema versioning, data lineage, audit trail"
)
