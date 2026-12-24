# Module 1: Foundations — Statistics, Probability & Data Fluency

**Kailash**: kailash-ml (DataExplorer, PreprocessingPipeline, ModelVisualizer) | **Scaffolding**: 70%

## Lecture (3h)

- **1A** Statistical Foundations: exponential family, Bayesian estimation, MLE, hypothesis testing (power analysis, FDR), bootstrapping (BCa)
- **1B** Polars: Arrow backend, lazy evaluation, expression API, window functions
- **1C** EDA at Scale: DataExplorer (8 alert types, async profiling), PreprocessingPipeline, ModelVisualizer

## Lab (3h) — 8 Exercises

1. First data exploration: Polars basics on HDB resale data
2. Filtering and transforming HDB transactions
3. Functions, aggregation, and group-by analysis
4. Joins and multi-table data enrichment (MRT, schools)
5. Window functions and price trends over time
6. Interactive data visualization with ModelVisualizer
7. Automated data profiling with DataExplorer
8. Capstone: data cleaning and end-to-end EDA pipeline

## Datasets

All data is synthetic, written by a program, unless noted.

- `ascent01/sg_weather` (1,004 days, 1.1)
- `ascent01/hdb_resale` (150,750 flat sales, 1.2-1.6)
- `ascent_assessment/mrt_stations` (150) and `schools` (242): small reference tables of real places (1.4)
- `ascent01/sg_cpi`, `sg_employment` and `sg_fx_rates` (180, 60 and 3,912 rows, 1.7)
- `ascent01/sg_taxi_trips` (50,000 trips, 1.8)
