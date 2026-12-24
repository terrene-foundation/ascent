# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT01 — Exercise 8: Data Cleaning and End-to-End Project
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build a complete data pipeline from raw messy data to
#   model-ready features using DataExplorer, PreprocessingPipeline,
#   and ModelVisualizer — the three M1 engines working in concert.
#
# TASKS:
#   1. Load and inspect messy Singapore taxi trip data
#   2. Profile raw data with DataExplorer to identify quality issues
#   3. Clean the data based on profile alerts (GPS noise, fare outliers,
#      impossible speeds, repeated trip_ids)
#   4. Engineer time and price features
#   5. Prepare a model-ready dataset with PreprocessingPipeline
#   6. Visualise key patterns with ModelVisualizer
#   7. Re-profile cleaned data to confirm quality improvements
#
# DATA QUALITY ISSUES (by design):
#   - GPS coordinates outside Singapore (latitude and longitude swapped)
#   - Zero and negative fares
#   - Trips whose distance and time give an impossible speed
#   - trip_id values shared by two different trips
#   - Missing pickup zones, dropoff zones and tips
#   - Left for you to spot, NOT cleaned here: trips dated 2027, passenger
#     counts of 0 or -1, very long distances, and payment types spelled
#     several ways
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio

import polars as pl
import plotly.express as px
from kailash_ml import DataExplorer, ModelVisualizer, PreprocessingPipeline
from kailash_ml.engines.data_explorer import AlertConfig

from shared import ASCENTDataLoader


# ── Data Loading ──────────────────────────────────────────────────────
loader = ASCENTDataLoader()
taxi_raw = loader.load("ascent01", "sg_taxi_trips.parquet")

print("=== Raw Taxi Trip Data ===")
print(f"Shape: {taxi_raw.shape}")
print(f"Columns: {taxi_raw.columns}")
print(f"Dtypes:\n{taxi_raw.dtypes}")
print(taxi_raw.head(5))


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Initial inspection — understand the mess before touching it
# ══════════════════════════════════════════════════════════════════════

# Rule: never clean data blindly. First describe what is wrong,
# then decide what to do about each problem.

print(f"\n=== Basic Statistics ===")
print(taxi_raw.describe())

print(f"\n=== Null Counts ===")
for col in taxi_raw.columns:
    nc = taxi_raw[col].null_count()
    if nc > 0:
        print(f"  {col}: {nc:,} ({nc / taxi_raw.height:.1%})")

# Value ranges for numeric columns — spot impossible values early
numeric_dtypes = (pl.Float64, pl.Float32, pl.Int64, pl.Int32)
numeric_cols = [
    c for c, d in zip(taxi_raw.columns, taxi_raw.dtypes) if d in numeric_dtypes
]
print(f"\n=== Numeric Column Ranges ===")
for col in numeric_cols:
    series = taxi_raw[col].drop_nulls()
    if series.len() > 0:
        print(
            f"  {col}: [{series.min():.3g}, {series.max():.3g}]"
            f"  mean={series.mean():.3g}"
        )


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Profile raw data with DataExplorer
# ══════════════════════════════════════════════════════════════════════
# DataExplorer automates the column-level analysis you just did manually.
# It surfaces problems as typed alerts with severity levels, which you
# can programmatically map to cleaning actions.

# Strict thresholds: every problem should surface.
# We use the SAME thresholds again in Task 7. If they changed, the number of
# alerts before and after cleaning could not be compared.
alert_config = AlertConfig(
    # TODO: Flag a column when 2% or more is missing (0.02)
    high_null_pct_threshold=____,  # Even 2% missing is worth investigating
    skewness_threshold=2.0,  # Flag heavy tails in fare/distance
    high_cardinality_ratio=0.80,  # Flag near-unique string columns
    zero_pct_threshold=0.10,  # Flag columns with >10% zeros
    high_correlation_threshold=0.90,  # Flag potentially redundant features
)


async def profile_raw_data():
    """Profile the raw taxi data and collect recommended cleaning actions."""

    explorer = DataExplorer(alert_config=alert_config)

    # Profile at most 200,000 rows to stay fast (this dataset has 50,000, so all are used)
    sample_size = min(200_000, taxi_raw.height)
    # TODO: Pass sample_size as n (seed=42 gives the same rows every time)
    taxi_sample = taxi_raw.sample(n=____, seed=42)

    print(f"\n=== DataExplorer Profile (n={sample_size:,}) ===")
    # TODO: Profile the taxi_sample dataframe
    profile = await explorer.profile(____)

    print(f"Rows: {profile.n_rows}  Columns: {profile.n_columns}")
    print(f"Duplicates: {profile.duplicate_count} ({profile.duplicate_pct:.1%})")

    # Map each alert type to a concrete cleaning action
    # This is the key skill: translating a data quality report into a plan
    cleaning_actions: list[str] = []
    print(f"\n--- Data Quality Alerts ({len(profile.alerts)}) ---")
    for alert in profile.alerts:
        col = alert.get("column", "N/A")
        alert_type = alert["type"]
        severity = alert["severity"]
        print(f"  [{severity.upper()}] {alert_type}: {col}")

        if alert_type == "high_nulls":
            cleaning_actions.append(
                f"Handle missing values in '{col}' — impute or drop rows"
            )
        elif alert_type == "high_skewness":
            cleaning_actions.append(
                f"Investigate outliers in '{col}' — check min/max for impossible values"
            )
        elif alert_type == "high_zeros":
            cleaning_actions.append(
                f"Verify zeros in '{col}' — are they real measurements or missing data?"
            )
        elif alert_type == "duplicates":
            cleaning_actions.append("Remove duplicate rows before modelling")

    print(f"\n--- Recommended Cleaning Actions ---")
    for i, action in enumerate(cleaning_actions, 1):
        print(f"  {i}. {action}")

    return profile, cleaning_actions


profile_raw, cleaning_actions = asyncio.run(profile_raw_data())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Clean the data based on profile alerts
# ══════════════════════════════════════════════════════════════════════
# Each cleaning step below maps to a specific alert or observation above.
# Good data cleaning is transparent: document what you removed and why.

# Singapore's geographic bounding box — any coordinate outside this
# is either a GPS error or a trip that didn't occur in Singapore
# TODO: Fill in the lowest latitude, 1.15 (Singapore's southern edge)
SG_LAT_MIN, SG_LAT_MAX = ____, 1.47
SG_LNG_MIN, SG_LNG_MAX = 103.60, 104.05

# The date columns arrive as text, so turn them into real datetimes first.
datetime_cols = [
    c for c in taxi_raw.columns if "time" in c.lower() or "date" in c.lower()
]
taxi_clean = taxi_raw.with_columns(
    pl.col(c).str.to_datetime() for c in datetime_cols if taxi_raw[c].dtype == pl.Utf8
)
rows_before = taxi_clean.height

# Step 3a: Remove GPS coordinates outside Singapore
lat_cols = [c for c in taxi_clean.columns if "lat" in c.lower()]
lng_cols = [c for c in taxi_clean.columns if "lng" in c.lower() or "lon" in c.lower()]

for lat_col in lat_cols:
    before = taxi_clean.height
    # TODO: Keep latitudes up to and including SG_LAT_MAX
    taxi_clean = taxi_clean.filter(
        # Keep nulls: a missing coordinate is not a wrong one
        pl.col(lat_col).is_null()
        | ((pl.col(lat_col) >= SG_LAT_MIN) & (pl.col(lat_col) <= ____))
    )
    removed = before - taxi_clean.height
    if removed > 0:
        print(f"GPS filter ({lat_col}): removed {removed:,} out-of-bounds rows")

for lng_col in lng_cols:
    before = taxi_clean.height
    taxi_clean = taxi_clean.filter(
        pl.col(lng_col).is_null()
        | ((pl.col(lng_col) >= SG_LNG_MIN) & (pl.col(lng_col) <= SG_LNG_MAX))
    )
    removed = before - taxi_clean.height
    if removed > 0:
        print(f"GPS filter ({lng_col}): removed {removed:,} out-of-bounds rows")

# Step 3b: Remove fare outliers
if "fare_sgd" in taxi_clean.columns:
    before = taxi_clean.height
    # TODO: Keep only fares above 0
    taxi_clean = taxi_clean.filter(pl.col("fare_sgd") > ____)
    print(f"Zero or negative fare filter: removed {before - taxi_clean.height:,} rows")

    # 99.9th percentile cap — values above this are almost certainly data errors
    # TODO: Use the 0.999 quantile to find the cap value
    fare_p999 = taxi_clean["fare_sgd"].quantile(____)
    before = taxi_clean.height
    taxi_clean = taxi_clean.filter(pl.col("fare_sgd") <= fare_p999)
    print(
        f"Extreme fare cap (>{fare_p999:.0f}): removed {before - taxi_clean.height:,} rows"
    )

# Step 3c: Remove impossible durations and speeds
# The data has no duration column, so we work it out from the two datetimes.
taxi_clean = taxi_clean.with_columns(
    (pl.col("dropoff_datetime") - pl.col("pickup_datetime"))
    .dt.total_seconds()
    .alias("trip_duration_sec")
)

# Less than 60 seconds: too short to be a real paid trip.
# More than 3 hours: the meter was probably left running.
# This dataset has neither, so both lines report 0. The check is still worth
# making: now you know, instead of hoping.
before = taxi_clean.height
# TODO: Keep trips of 60 seconds or more
taxi_clean = taxi_clean.filter(pl.col("trip_duration_sec") >= ____)
print(f"Short trip filter (<60 s): removed {before - taxi_clean.height:,} rows")

before = taxi_clean.height
# TODO: Keep trips of 10_800 seconds (3 hours) or less
taxi_clean = taxi_clean.filter(pl.col("trip_duration_sec") <= ____)
print(f"Long trip filter (>3 h): removed {before - taxi_clean.height:,} rows")

# Average speed = distance / hours. No taxi averages more than 120 km/h across
# a whole trip in Singapore, so a higher value means a wrong distance or time.
taxi_clean = taxi_clean.with_columns(
    (pl.col("distance_km") / (pl.col("trip_duration_sec") / 3600)).alias(
        "avg_speed_kmh"
    )
)
before = taxi_clean.height
# TODO: Keep trips with an average speed of 120 km/h or less
taxi_clean = taxi_clean.filter(pl.col("avg_speed_kmh") <= ____)
print(f"Speed filter (>120 km/h): removed {before - taxi_clean.height:,} rows")

# Step 3d: A trip_id should name exactly one trip. Here some ids are shared by
# two different trips, and nothing tells us which one the id belongs to.
# We keep the first and drop the second: a small loss, about 0.4% of the rows.
before = taxi_clean.height
# TODO: Name the column that must not repeat: "trip_id"
taxi_clean = taxi_clean.unique(subset=____, keep="first", maintain_order=True)
print(f"Repeated trip_id filter: removed {before - taxi_clean.height:,} rows")

print(f"\n=== Cleaning Summary ===")
print(
    f"Rows: {rows_before:,} → {taxi_clean.height:,}"
    f"  ({taxi_clean.height / rows_before:.1%} retained)"
)


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Engineer features for trip analysis
# ══════════════════════════════════════════════════════════════════════
# Raw columns like pickup_datetime don't directly tell us about demand
# patterns. We extract meaningful signals: hour of day, weekend flag,
# fare per km. This is feature engineering — turning raw data into
# model-ready signals.

# Temporal features from pickup time
pickup_col = next(
    (
        c
        for c in taxi_clean.columns
        if "pickup" in c.lower() and ("time" in c.lower() or "date" in c.lower())
    ),
    None,
)

if pickup_col:
    taxi_clean = taxi_clean.with_columns(
        # TODO: Extract the hour from the pickup datetime (use .dt.hour())
        pl.col(pickup_col).dt.____().alias("hour_of_day"),
        # Polars counts 1=Monday … 7=Sunday
        pl.col(pickup_col).dt.weekday().alias("day_of_week"),
        pl.col(pickup_col).dt.month().alias("month"),
        # is_weekend is True or False
        # TODO: Saturday is 6 and Sunday is 7 — flag both as weekend
        (pl.col(pickup_col).dt.weekday() >= ____).alias("is_weekend"),
    )

    # Peak-hour classification — useful as a categorical feature
    # Here morning peak is hours 7 to 9 and evening peak is hours 17 to 20 (24-hour clock)
    taxi_clean = taxi_clean.with_columns(
        # TODO: The morning peak starts at hour 7
        pl.when((pl.col("hour_of_day") >= ____) & (pl.col("hour_of_day") <= 9))
        .then(pl.lit("morning_peak"))
        .when((pl.col("hour_of_day") >= 17) & (pl.col("hour_of_day") <= 20))
        # TODO: Label this window "evening_peak"
        .then(pl.lit(____))
        .when((pl.col("hour_of_day") >= 22) | (pl.col("hour_of_day") <= 5))
        .then(pl.lit("late_night"))
        .otherwise(pl.lit("off_peak"))
        .alias("time_period")
    )

# Fare per km — how much a trip costs for its length.
# (The data has coordinates for the pickup only, so the distance has to come from
# the distance_km column. It cannot be worked out from the coordinates.)
taxi_clean = taxi_clean.with_columns(
    # TODO: fare_per_km = fare_sgd / distance_km
    (pl.col("fare_sgd") / pl.col(____)).alias("fare_per_km")
)

new_cols = [c for c in taxi_clean.columns if c not in taxi_raw.columns]
print(f"\n=== Engineered Features ({len(new_cols)}) ===")
print(new_cols)
print(taxi_clean.select(new_cols).head(5))


# ══════════════════════════════════════════════════════════════════════
# TASK 5: PreprocessingPipeline — model-ready features
# ══════════════════════════════════════════════════════════════════════
# PreprocessingPipeline automates the final steps before training:
#   - Splits data into train/test sets (stratified or random)
#   - Imputes remaining nulls (median for numeric, mode for categorical)
#   - Scales numeric features (standardise to mean=0, std=1)
#   - Encodes categorical columns (one-hot or ordinal)
#   - Infers task type (regression vs classification) from the target
#
# You tell it: what is the target? what encoding strategy? what imputation?
# It handles the rest and returns a result object with split DataFrames.

# Select feature columns: exclude raw coordinates, raw datetimes, and the target
exclude = set(
    ["fare_sgd", "fare_per_km", "trip_id"]  # target, derivative, and ID column
    + datetime_cols  # raw datetimes — use extracted features instead
    + lat_cols
    + lng_cols  # raw coordinates — use the zone names and distance_km instead
)
feature_cols = [
    c
    for c in taxi_clean.columns
    if c not in exclude
    and taxi_clean[c].dtype
    in (
        pl.Float64,
        pl.Float32,
        pl.Int64,
        pl.Int32,
        pl.Int8,  # hour_of_day, day_of_week and month
        pl.Utf8,
        pl.Boolean,
        pl.Categorical,
    )
]

# Cast string columns to Categorical — PreprocessingPipeline expects this
for col in feature_cols:
    if taxi_clean[col].dtype == pl.Utf8:
        # TODO: Cast text columns to pl.Categorical
        taxi_clean = taxi_clean.with_columns(pl.col(col).cast(____))

# Work with a sample — PreprocessingPipeline is synchronous
taxi_sample = taxi_clean.sample(n=min(50_000, taxi_clean.height), seed=42)

if "fare_sgd" in taxi_sample.columns:
    pipeline_df = taxi_sample.select(
        [c for c in feature_cols if c in taxi_sample.columns] + ["fare_sgd"]
    )

    pipeline = PreprocessingPipeline()
    result = pipeline.setup(
        data=pipeline_df,
        # TODO: The target (the column to predict) is "fare_sgd"
        target=____,
        # TODO: Use 80% of the data for training (0.8)
        train_size=____,
        seed=42,
        normalize=True,
        # TODO: Use "onehot" encoding for categorical columns
        categorical_encoding=____,
        # TODO: Fill missing numbers with the column "median"
        imputation_strategy=____,
    )

    print(f"\n=== PreprocessingPipeline Result ===")
    print(result.summary)
    print(f"Task type:          {result.task_type}")
    print(f"Train shape:        {result.train_data.shape}")
    print(f"Test shape:         {result.test_data.shape}")
    print(f"Numeric features:   {result.numeric_columns}")
    print(f"Categorical feats:  {result.categorical_columns}")
else:
    print("\n'fare_sgd' column not found — skipping PreprocessingPipeline demo")
    result = None


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Visualise key patterns with ModelVisualizer
# ══════════════════════════════════════════════════════════════════════

viz = ModelVisualizer()

# Fare distribution after cleaning
if "fare_sgd" in taxi_clean.columns:
    # TODO: Draw the "fare_sgd" column of taxi_clean: viz.histogram(DataFrame, column name)
    fig_dist = viz.histogram(
        ____,
        ____,
        bins=80,
        title="Taxi Fare Distribution (After Cleaning)",
    )
    fig_dist.update_layout(xaxis_title="Fare (S$)")
    fig_dist.write_html("ex8_fare_distribution.html")
    print("\nSaved: ex8_fare_distribution.html")

# Trip metrics by time period
if "time_period" in taxi_clean.columns and "fare_sgd" in taxi_clean.columns:
    periods = ["morning_peak", "evening_peak", "off_peak", "late_night"]
    time_metrics: dict[str, dict[str, float]] = {}

    for period in periods:
        subset = taxi_clean.filter(pl.col("time_period") == period)
        if subset.height > 0:
            time_metrics[period] = {
                "avg_fare": float(subset["fare_sgd"].mean() or 0),
                "avg_distance_km": float(subset["distance_km"].mean() or 0),
            }

    if time_metrics:
        fig_periods = viz.metric_comparison(time_metrics)
        fig_periods.update_layout(
            title="Average Fare (S$) and Distance (km) by Time Period",
            xaxis_title="Time Period",
            yaxis_title="Average",
        )
        fig_periods.write_html("ex8_time_period_metrics.html")
        print("Saved: ex8_time_period_metrics.html")

# Hourly trip volume — shows demand rhythm through the day
if "hour_of_day" in taxi_clean.columns:
    hourly = (
        # TODO: Group by "hour_of_day" to get one row per hour
        taxi_clean.group_by(____)
        .agg(
            pl.len().alias("trip_count"),
            (
                pl.col("fare_sgd").mean().alias("avg_fare")
                if "fare_sgd" in taxi_clean.columns
                else pl.lit(0.0).alias("avg_fare")
            ),
        )
        .sort("hour_of_day")
    )

    fig_hourly = viz.training_history(
        metrics={"Trip Volume": hourly["trip_count"].to_list()},
        x_label="Hour of Day",
    )
    # training_history() numbers the points 1, 2, 3… so put in the real hours
    fig_hourly.update_traces(x=hourly["hour_of_day"].to_list())
    fig_hourly.update_layout(
        title="Taxi Trip Volume by Hour of Day", yaxis_title="Number of Trips"
    )
    fig_hourly.write_html("ex8_hourly_volume.html")
    print("Saved: ex8_hourly_volume.html")

# Feature list — if PreprocessingPipeline ran, show what it prepared
# (viz.feature_importance requires a trained model; we use Plotly here
# since we don't have one yet — real importances come in M3)
if result is not None:
    all_features = result.numeric_columns + result.categorical_columns
    fig_feats = px.bar(
        x=[1.0 / len(all_features)] * len(all_features),
        y=all_features,
        orientation="h",
        title="Features Prepared by PreprocessingPipeline",
        labels={"x": "(Uniform — real importances computed in M3)", "y": "Feature"},
    )
    fig_feats.write_html("ex8_feature_list.html")
    print("Saved: ex8_feature_list.html")


# ══════════════════════════════════════════════════════════════════════
# TASK 7: Re-profile cleaned data — confirm quality improvements
# ══════════════════════════════════════════════════════════════════════
# The goal of cleaning is measurable: fewer alerts, lower null rates,
# no impossible values. Profiling after cleaning verifies the work.


async def profile_cleaned_data():
    """Profile cleaned data and compare alert counts with the raw profile."""

    # Same thresholds and same columns as the first profile, so that the two
    # alert counts can be compared fairly
    explorer = DataExplorer(alert_config=alert_config)

    sample = taxi_clean.sample(n=min(200_000, taxi_clean.height), seed=42)
    # TODO: Profile `sample`, keeping only the original columns: taxi_raw.columns
    profile_clean = await explorer.profile(sample.select(____))

    print(f"\n=== Data Quality: Before vs After Cleaning ===")
    print(f"  Alerts before: {len(profile_raw.alerts)}")
    print(f"  Alerts after:  {len(profile_clean.alerts)}")

    if profile_clean.alerts:
        print("\nRemaining alerts (investigate further):")
        for alert in profile_clean.alerts:
            print(
                f"  [{alert['severity'].upper()}] {alert['type']}: "
                f"{alert.get('column', 'N/A')}"
            )
    else:
        print("  No remaining alerts at these thresholds.")

    # Final HTML report combining statistics and charts
    report_html = await explorer.to_html(
        sample,
        title="Singapore Taxi Trips — Cleaned Data Profile",
    )
    with open("ex8_taxi_profile_clean.html", "w") as f:
        f.write(report_html)
    print("\nSaved: ex8_taxi_profile_clean.html")

    return profile_clean


try:
    profile_clean = asyncio.run(profile_cleaned_data())
except Exception as exc:
    print(f"\n[ERROR] Post-cleaning profile failed: {exc}")
    raise

# ── Pipeline summary ─────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"  END-TO-END PIPELINE SUMMARY")
print(f"{'=' * 60}")
print(f"  Stage 1 Load:       {taxi_raw.height:,} rows, {taxi_raw.width} cols")
print(f"  Stage 2 Profile:    {len(profile_raw.alerts)} alerts identified")
print(f"  Stage 3 Clean:      {taxi_clean.height:,} rows retained")
print(f"  Stage 4 Engineer:   {len(new_cols)} new features created")
if result is not None:
    print(
        f"  Stage 5 Preprocess: {result.train_data.shape[0]:,} train / "
        f"{result.test_data.shape[0]:,} test rows"
    )
print(f"  Stage 6 Visualise:  4 HTML charts saved")
print(f"  Stage 7 Verify:     {len(profile_clean.alerts)} alerts remaining")
print(f"{'=' * 60}")

print(
    "\n✓ Exercise 8 complete — full data pipeline: load → profile → clean → model-ready"
)
