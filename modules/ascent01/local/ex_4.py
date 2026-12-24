# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT01 — Exercise 4: Joins and Multi-Table Data
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Combine data from multiple tables using Polars joins, then
#   aggregate the enriched dataset to produce a district-level summary
#   that adds location features (MRT station spacing, number of schools).
#
# TASKS:
#   1. Inspect HDB, MRT, and school datasets independently
#   2. Enrich HDB transactions with spatial joins (left join on town)
#   3. Build a comprehensive district-level summary with group_by/agg
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import polars as pl

from shared import ASCENTDataLoader


# ── Data Loading ──────────────────────────────────────────────────────
loader = ASCENTDataLoader()

# Primary dataset: HDB resale transactions
hdb = loader.load("ascent01", "hdb_resale.parquet")

# Auxiliary datasets for spatial enrichment
# One row per MRT station and one row per school, each labelled with its town.
# distance_to_mrt_km is the distance from a station to the next nearest station
# (nearest_mrt). It is not the distance from a flat to a station.
mrt_stations = loader.load("ascent_assessment", "mrt_stations.parquet")
schools = loader.load("ascent_assessment", "schools.parquet")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Inspect each dataset independently
# ══════════════════════════════════════════════════════════════════════

# Before joining, always understand each table on its own:
# - What is the grain? (one row = one what?)
# - What are the key columns used for joining?
# - Are there nulls in the join keys?

print("=== HDB Resale Data ===")
print(f"Shape: {hdb.shape}")
print(f"Columns: {hdb.columns}")
print(hdb.head(5))

# Normalise join keys: HDB towns are UPPERCASE, MRT/school towns are Title Case.
# Always check join key formats before joining — case mismatches cause silent nulls.
mrt_stations = mrt_stations.with_columns(pl.col("town").str.to_uppercase())
schools = schools.with_columns(pl.col("town").str.to_uppercase())

print("\n=== MRT Stations ===")
print(f"Shape: {mrt_stations.shape}")
print(f"Columns: {mrt_stations.columns}")
print(mrt_stations.head(5))

print("\n=== Schools ===")
print(f"Shape: {schools.shape}")
print(f"Columns: {schools.columns}")
print(schools.head(5))

# Check join key overlap — how many HDB towns have MRT data?
hdb_towns = set(hdb["town"].unique().to_list())
mrt_towns = set(mrt_stations["town"].unique().to_list())
# TODO: matched = set intersection (towns in BOTH sets) — use the & operator
matched = ____
unmatched = hdb_towns - mrt_towns

print(f"\nJoin key check (town):")
print(f"  HDB towns:              {len(hdb_towns)}")
print(f"  MRT towns:              {len(mrt_towns)}")
print(f"  Matched (will join):    {len(matched)}")
print(f"  Unmatched (will be NULL after left join): {len(unmatched)}")
if unmatched:
    print(f"  Unmatched towns: {sorted(unmatched)}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Enrich HDB data with spatial joins
# ══════════════════════════════════════════════════════════════════════

# A left join keeps ALL rows from the left table (hdb) and adds
# matching columns from the right table (mrt_stations).
# Rows in hdb with no match in mrt_stations get NULL for the new columns.
#
# how="left"  → keep all HDB rows regardless of match
# on="town"   → match rows where hdb.town == mrt_stations.town
#
# A town can have several stations. Joining that table as it is would repeat
# every flat once per station (150,750 rows would become 567,223) and count each
# sale several times. So first reduce it to ONE row per town: sort the stations
# by distance, then keep the first (smallest) one in each town.
mrt_by_town = (
    mrt_stations.sort("distance_to_mrt_km")
    .group_by("town")
    .agg(
        pl.col("nearest_mrt").first(),
        pl.col("distance_to_mrt_km").first(),
    )
)

# TODO: Complete the join — use on="town" and how="left"
hdb_enriched = hdb.join(
    mrt_by_town,
    on="town",
    how=____,
)

# Aggregate school data to town level before joining
# (schools table has one row per school; we want a count per town)
# TODO: Group schools by "town" so we get one row per town
school_counts = schools.group_by(____).agg(
    pl.col("school_name").count().alias("school_count")
)

# TODO: Join hdb_enriched with school_counts using a LEFT join on "town"
hdb_enriched = hdb_enriched.join(
    school_counts,
    on=____,
    how="left",
)

# After a left join, unmatched rows have NULL school_count — fill with 0
# TODO: Replace null school_counts with 0 using fill_null()
hdb_enriched = hdb_enriched.with_columns(pl.col("school_count").fill_null(____))

# Add a price per sqm column — used in the district summary below
hdb_enriched = hdb_enriched.with_columns(
    # TODO: Compute price_per_sqm = resale_price / floor_area_sqm
    (pl.col("resale_price") / pl.col(____)).alias("price_per_sqm")
)

print(f"\n=== After Enrichment ===")
print(f"Shape: {hdb_enriched.shape}")
print(f"Same number of rows as before? {hdb_enriched.height == hdb.height}")
print(f"New columns: {[c for c in hdb_enriched.columns if c not in hdb.columns]}")
print(
    hdb_enriched.select(
        "town", "nearest_mrt", "distance_to_mrt_km", "school_count"
    ).head(5)
)

# Sanity check: null counts for the joined columns
for col in ("nearest_mrt", "distance_to_mrt_km", "school_count"):
    nc = hdb_enriched[col].null_count()
    pct = nc / hdb_enriched.height
    print(f"  {col} nulls: {nc:,} ({pct:.1%})")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: District-level summary with group_by/agg
# ══════════════════════════════════════════════════════════════════════

# Now that each transaction row carries spatial context, we can produce
# a district summary that mixes price statistics with location features.
#
# Key insight: spatial columns like distance_to_mrt_km are the same for
# every transaction in a town (they were joined from a town-level table),
# so .first() is the right aggregation — we just want one copy of the value.

district_summary = (
    # TODO: Group hdb_enriched by "town"
    hdb_enriched.group_by(____)
    .agg(
        # Volume
        pl.len().alias("total_transactions"),
        # Price statistics — use both mean and median
        # Mean is sensitive to outliers; median is more robust for skewed data
        pl.col("resale_price").median().alias("median_price"),
        pl.col("resale_price").mean().alias("mean_price"),
        pl.col("resale_price").std().alias("std_price"),
        # TODO: Compute the 25th percentile of resale_price
        pl.col("resale_price").quantile(____).alias("q25_price"),
        pl.col("resale_price").quantile(0.75).alias("q75_price"),
        # Price per sqm — normalised comparison across flat sizes
        pl.col("price_per_sqm").median().alias("median_price_sqm"),
        # Flat size
        pl.col("floor_area_sqm").median().alias("median_area_sqm"),
        # Spatial features — same value for every row in a town, so use .first()
        pl.col("nearest_mrt").first().alias("nearest_mrt"),
        # TODO: Aggregate distance_to_mrt_km with .first() (one value per town)
        pl.col("distance_to_mrt_km").____().alias("distance_to_mrt_km"),
        pl.col("school_count").first().alias("school_count"),
    )
    .sort("median_price", descending=True)
)

# Derived spread metrics
district_summary = district_summary.with_columns(
    # TODO: IQR = q75_price - q25_price (alias "iqr_price")
    (pl.col("q75_price") - pl.col(____)).alias("iqr_price"),
    (pl.col("std_price") / pl.col("mean_price") * 100).alias("cv_price_pct"),
)

print(f"\n=== District Summary (Top 10 by Median Price) ===")
print(
    district_summary.select(
        "town",
        "total_transactions",
        "median_price",
        "median_price_sqm",
        "distance_to_mrt_km",
        "school_count",
    ).head(10)
)

# Which towns have MRT stations closest together?
print(f"\n=== Towns With the Closest MRT Stations ===")
print(
    # nulls_last=True puts the towns without a distance at the end, not at the top
    district_summary.sort("distance_to_mrt_km", nulls_last=True)
    .select("town", "nearest_mrt", "distance_to_mrt_km", "median_price")
    .head(10)
)

# Is station spacing or the number of schools linked to price?
# Towns with no MRT match have a NULL distance, so they are left out of the first one.
# TODO: Compute the Pearson correlation of "distance_to_mrt_km" with "median_price"
#       (pl.corr takes the two column names, in that order)
corr_mrt_price = district_summary.select(pl.corr(____, ____)).item()
corr_school_price = district_summary.select(
    pl.corr("school_count", "median_price")
).item()
print(f"\nCorrelation: MRT distance ↔ median price: {corr_mrt_price:.3f}")
print(f"Correlation: school count ↔ median price:  {corr_school_price:.3f}")
print("(Positive school_count corr = more schools → higher price)")
print(
    "(Positive MRT distance corr = stations farther apart → higher price, negative = closer together → higher price)"
)

print("\n✓ Exercise 4 complete — joins and multi-table aggregation")
