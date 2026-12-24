# ASCENT01 — Foundations: Statistics, Probability & Data Fluency

_Zero to productive. Learn Python with data from a Singapore setting._

| Attribute     | Value                                                   |
| ------------- | ------------------------------------------------------- |
| Certificate   | Foundation                                              |
| Position      | 1 / 10                                                  |
| Scaffolding   | ~70% (near-complete code with blanks for key arguments) |
| Prerequisites | None (zero Python prerequisite)                         |
| Time          | ~32 contact hours (8 exercises × 4h)                    |
| Quiz          | `modules/assessment/quizzes/quiz_ascent01.py`           |

## Learning Outcomes

On completing M1 a student can:

1. Read and inspect real CSV data with `polars`, including `shape`, `describe`, and type coercion
2. Filter, transform, and select rows/columns using polars expression API with boolean masks
3. Aggregate and group data with `group_by()`, `agg()`, and user-defined functions
4. Join multi-source data using left/inner/cross joins for enrichment patterns
5. Apply window functions and rolling operations for time-series basics
6. Produce interactive visualisations using `ModelVisualizer` (histogram, scatter, bar, heatmap, line)
7. Run automated data profiling with `DataExplorer`, configure alerts, and interpret `DataProfile` outputs
8. Build an end-to-end EDA pipeline on messy data using `DataExplorer` + `PreprocessingPipeline` + `ModelVisualizer`

## Lesson Inventory

| #   | Lesson                       | Theory / Python                                                       | Kailash SDK                                                | Exercise                                      |
| --- | ---------------------------- | --------------------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------- |
| 1.1 | First Data Exploration       | Polars Arrow backend, `pl.read_csv()`, `df.shape`, `df.describe()`    | polars expressions                                         | Singapore weather data exploration            |
| 1.2 | Filtering & Transforming     | Boolean masks, `filter()`, `with_columns()`, `select()`, type casting | polars expression API                                      | Filter and transform HDB transactions         |
| 1.3 | Functions & Aggregation      | `group_by()`, `agg()`, user-defined functions, lazy evaluation        | polars aggregation framework                               | District-level aggregation and custom metrics |
| 1.4 | Joins & Multi-Table Data     | Left/inner/cross joins, enrichment patterns, multi-source EDA         | polars join operations                                     | Enrich HDB with MRT and school proximity      |
| 1.5 | Window Functions & Trends    | `over()`, rolling windows, cumulative operations, time series basics  | polars window expressions                                  | Price trends and moving averages over time    |
| 1.6 | Data Visualization           | Interactive charts, distributions, scatter, heatmaps, line plots      | `ModelVisualizer` (histogram, scatter, bar, heatmap, line) | Interactive EDA visualisations on HDB data    |
| 1.7 | Automated Data Profiling     | Async profiling, alert types, correlation matrices, data quality      | `DataExplorer`, `AlertConfig`, `DataProfile`               | Profile dirty Singapore economic data         |
| 1.8 | Data Cleaning & EDA Capstone | Null handling, encoding, scaling, imputation, end-to-end pipeline     | `DataExplorer`, `PreprocessingPipeline`, `ModelVisualizer` | Clean messy data → full EDA report            |

## Datasets

All data is synthetic unless noted (see `datasets.md`, "What is committed today"):

- `ascent01/sg_weather` (1,004 days, 1.1)
- `ascent01/hdb_resale` (150,750 flat sales, 1.2-1.6)
- `ascent_assessment/mrt_stations` (150) and `schools` (242): small reference tables of real places (1.4)
- `ascent01/sg_cpi`, `sg_employment` and `sg_fx_rates` (180, 60 and 3,912 rows, 1.7)
- `ascent01/sg_taxi_trips` (50,000 trips, 1.8)

## Kailash Surface Area

Exercises touch `kailash-ml` only — no Core SDK primitives in M1. This is deliberate: `DataExplorer` / `ModelVisualizer` / `PreprocessingPipeline` let students do meaningful work before they meet `WorkflowBuilder` in M3.

| Package      | Floor     | Used for                                                                  |
| ------------ | --------- | ------------------------------------------------------------------------- |
| `kailash-ml` | `>=0.9.0` | `DataExplorer`, `PreprocessingPipeline`, `ModelVisualizer`, `DataProfile` |
| `polars`     | `>=1.0`   | Data loading and manipulation                                             |

## Scaffolding Guidance

M1 is the highest-scaffolding module in the programme (~70%). Blanks are placed on:

- Key arguments to `pl.read_csv()` (delimiter, dtypes, null_values)
- Predicate expressions in `filter()` calls
- Aggregation functions in `agg()` specifications
- `DataExplorer` alert configurations (`AlertConfig` parameters)

Blanks are NEVER placed on import statements, class instantiation structure, or outer loop constructs — those are given so that the student focuses on the key decision, not on syntax recall.

## Pedagogy Notes

- **Tangible results from Lesson 1**: 1.1 MUST start with `pl.read_csv()` on a real file and end with `df.shape` + `df.describe()`. No abstract setup.
- **Python through data**: every concept grounded in data manipulation. List comprehensions teach themselves while cleaning taxi rides, not while counting primes.
- **No pandas**: polars is the canonical API. Students never see `import pandas`.

## Prerequisites for downstream modules

M2 inherits from M1 the ability to run polars pipelines and use `ModelVisualizer`. If M1 doesn't land these, M2's statistics content becomes a tooling fight.

## Active Deferrals

None specific to M1.

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 1 for the original expanded brief.
