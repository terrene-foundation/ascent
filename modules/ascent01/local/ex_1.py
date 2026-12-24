# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT01 — Exercise 1: Your First Data Exploration
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Learn Python's core building blocks — variables, strings,
#   numbers, and print() — then apply them immediately to synthetic
#   (made-up) Singapore weather data using Polars, the data library we use
#   throughout the course.
#
# TASKS:
#   1. Store data in variables (strings, numbers, f-strings)
#   2. Load the dataset and read its shape, columns, and first rows
#   3. Use describe() to get summary statistics
#   4. Find the hottest, coldest, and wettest days
#   5. Print a formatted summary report
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import polars as pl

from shared import ASCENTDataLoader


# ── Data Loading ──────────────────────────────────────────────────────
loader = ASCENTDataLoader()
df = loader.load("ascent01", "sg_weather.csv")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Python basics — variables, strings, numbers, f-strings
# ══════════════════════════════════════════════════════════════════════

# A variable stores a value. The name on the left, value on the right.
# Python figures out the type automatically — no need to declare it.

# TODO: Create a string variable holding the city name "Singapore"
city = ____
country = "Singapore"  # another string
# TODO: Create an integer variable for years of data (use 3: the data covers 2022 to 2024)
years_of_data = ____
latitude = 1.35  # float: a decimal number

# f-strings let you embed variables directly in text.
# Put the variable name inside curly braces {}  within an f"..." string.
print(f"Dataset: Weather data for {city}, {country}")
print(f"Coverage: {years_of_data} years of records")
print(f"Latitude: {latitude} degrees north")

# You can do arithmetic directly in f-strings
celsius_avg = 27.5
# TODO: Convert Celsius to Fahrenheit using the formula: C * 9/5 + 32
fahrenheit_avg = ____
print(f"Average temperature: {celsius_avg}°C / {fahrenheit_avg:.1f}°F")
# The :.1f means "show 1 decimal place" — we'll see more formatting later


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Load data and inspect its shape and structure
# ══════════════════════════════════════════════════════════════════════

# .shape returns a tuple: (number_of_rows, number_of_columns)
# A tuple is like a list but cannot be changed — (rows, cols)
# TODO: Unpack df.shape into two variables: rows and cols
rows, cols = ____
print(f"\n=== Dataset Overview ===")
print(f"Rows: {rows:,}")  # :, adds comma thousands separator
print(f"Columns: {cols}")

# .columns returns a list of the column names
print(f"\nColumn names:")
for col_name in df.columns:
    # This is a for loop — it runs the indented block once per item
    print(f"  - {col_name}")

# .dtypes returns the data type of each column
# Polars uses its own type system: Utf8=text, Float64=decimal, Int64=integer
print(f"\nData types:")
for col_name, dtype in zip(df.columns, df.dtypes):
    # zip() pairs two lists together: [(col1, dtype1), (col2, dtype2), ...]
    print(f"  {col_name}: {dtype}")

# .head(n) shows the first n rows — always look at raw data before analysis
print(f"\nFirst 5 rows:")
# TODO: Print the first 5 rows of df using .head(5)
print(____)


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Summary statistics with describe()
# ══════════════════════════════════════════════════════════════════════

# .describe() computes count, mean, std, min, max for every numeric column.
# This single call replaces writing 5 separate functions — that's the
# point of a data library: common operations should take one line.
print(f"\n=== Summary Statistics ===")
# TODO: Call df.describe() to get summary statistics
print(____)

# You can access a single column with df["column_name"]
# Then call aggregation methods directly on that column.
# The dataset has temperature_max and temperature_min — we compute the mean.
df = df.with_columns(
    ((pl.col("temperature_max") + pl.col("temperature_min")) / 2).alias(
        "mean_temperature_c"
    ),
)

# TODO: Compute the mean of the "mean_temperature_c" column
mean_temp = ____
min_temp = df["mean_temperature_c"].min()
# TODO: Compute the maximum of the "mean_temperature_c" column
max_temp = ____
std_temp = df["mean_temperature_c"].std()

print(f"\nTemperature details:")
print(f"  Average:  {mean_temp:.2f}°C")
print(f"  Minimum:  {min_temp:.2f}°C")
print(f"  Maximum:  {max_temp:.2f}°C")
print(f"  Std dev:  {std_temp:.2f}°C")
# std dev measures spread — a small std dev means values cluster around the mean

mean_rain = df["rainfall_mm"].mean()
max_rain = df["rainfall_mm"].max()
print(f"\nRainfall details:")
print(f"  Average:  {mean_rain:.1f} mm/day")
print(f"  Maximum:  {max_rain:.1f} mm/day")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Find extremes — hottest, coldest, and wettest days
# ══════════════════════════════════════════════════════════════════════

# .filter() keeps rows where a condition is True
# pl.col("column_name") refers to a column inside a Polars expression
# .max() returns the single highest value in a column

# The hottest day: filter where temperature equals the maximum temperature
# TODO: Filter df to the row where mean_temperature_c equals its max value
#       (hint: pl.col("mean_temperature_c") == df["mean_temperature_c"].max())
hottest_row = df.filter(____)

coldest_row = df.filter(pl.col("mean_temperature_c") == df["mean_temperature_c"].min())

# TODO: Filter df to the row where rainfall_mm equals its max value
wettest_row = df.filter(____)

# [0] gets the first (only) element from the filtered result
hottest_date = hottest_row["date"][0]
hottest_temp = hottest_row["mean_temperature_c"][0]

coldest_date = coldest_row["date"][0]
coldest_temp = coldest_row["mean_temperature_c"][0]

wettest_date = wettest_row["date"][0]
wettest_rain = wettest_row["rainfall_mm"][0]

print(f"\n=== Extreme Days ===")
print(f"Hottest:  {hottest_date} at {hottest_temp:.1f}°C")
print(f"Coldest:  {coldest_date} at {coldest_temp:.1f}°C")
print(f"Wettest:  {wettest_date} with {wettest_rain:.1f} mm")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Formatted summary report
# ══════════════════════════════════════════════════════════════════════

# Let's put it all together in a readable report
# "=" * 50 creates a string of 50 "=" characters — a simple separator
# TODO: Build a separator string of 50 "=" characters (use string * int)
separator = ____

print(f"\n{separator}")
print(f"  SINGAPORE WEATHER SUMMARY")
print(f"{separator}")
print(f"  Total records:   {rows:>6,}")
print(f"  Columns:         {cols:>6}")
print(f"")
print(f"  Temperature (°C)")
print(f"    Mean: {mean_temp:>8.2f}")
print(f"    Min:  {min_temp:>8.2f}  ({coldest_date})")
print(f"    Max:  {max_temp:>8.2f}  ({hottest_date})")
print(f"")
print(f"  Rainfall (mm/day)")
print(f"    Mean: {mean_rain:>8.1f}")
print(f"    Max:  {max_rain:>8.1f}  ({wettest_date})")
print(f"{separator}")

# The :>8 in format strings means "right-align in a field 8 chars wide"
# This keeps your numbers lined up in neat columns

print("\n✓ Exercise 1 complete — Python basics + first data exploration")
