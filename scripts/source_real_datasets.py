# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
ASCENT Real-World Dataset Sourcing
==================================
Downloads and prepares real-world datasets to replace undersized synthetic
versions. Outputs schema-compatible parquet files.

Run with:
    .venv/bin/python scripts/source_real_datasets.py [--dataset NAME]

Available datasets:
    hdb         HDB resale transactions from data.gov.sg (~900K rows)
    cc_fraud    Credit card fraud from Kaggle (~284K rows)
    parliament  SG parliament speeches from parleh-mate/GitHub (~100K+ paragraphs)
    reviews     Product reviews from Amazon Reviews 2023 / HuggingFace (~200K)

Requirements (install first):
    pip install requests kagglehub  # hdb, cc_fraud
    pip install datasets            # reviews (HuggingFace)

The script only writes to data/.real_staging/. Nothing here has been cleared
for redistribution: check rights and personal data for each source, as
specs/datasets.md describes, before moving a file into data/ or to Drive.
"""

from __future__ import annotations

import argparse
import io
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent
STAGING = REPO_ROOT / "data" / ".real_staging"
RNG = np.random.default_rng(42)

# ── Git size threshold: once cleared, files above this need another host ──
GIT_THRESHOLD_MB = 10


# ---------------------------------------------------------------------------
# 1. HDB Resale Transactions — data.gov.sg
# ---------------------------------------------------------------------------

# data.gov.sg dataset IDs for each time period
_HDB_DATASETS = [
    # (resource_id, description)
    ("d_ebc5ab87086db484f88045b47411ebc5", "1990-1999 (approval date)"),
    ("d_2d5ff9ea31397b66239f245f57751537", "Mar 2012 - Dec 2014"),
    ("d_ea9ed51da2787afaf8e51f827c304208", "Jan 2015 - Dec 2016"),
    ("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", "Jan 2017 onwards"),
]


def source_hdb() -> pl.DataFrame:
    """Download all HDB resale CSVs from data.gov.sg and combine.

    Schema target (matches existing synthetic):
        month, town, flat_type, block, street_name, storey_range,
        floor_area_sqm, resale_price

    The real data has additional columns (flat_model, lease_commence_date,
    remaining_lease) which we keep — they add richness for exercises.
    """
    import requests

    frames = []
    for resource_id, desc in _HDB_DATASETS:
        logger.info("Fetching HDB: %s ...", desc)
        # data.gov.sg provides direct CSV download via the dataset page
        # Use the API endpoint that returns CSV
        url = f"https://data.gov.sg/api/action/datastore_search?resource_id={resource_id}&limit=500000"

        all_records = []
        offset = 0
        while True:
            page_url = f"{url}&offset={offset}"
            try:
                resp = requests.get(page_url, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                records = data["result"]["records"]
                if not records:
                    break
                all_records.extend(records)
                offset += len(records)
                total = data["result"].get("total", "?")
                logger.info("  ... fetched %d / %s records", len(all_records), total)
                if len(records) < 500000:
                    break
                time.sleep(0.5)  # rate limiting courtesy
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:
                    logger.warning("Rate limited, waiting 10s...")
                    time.sleep(10)
                    continue
                raise

        if all_records:
            df = pl.DataFrame(all_records)
            frames.append(df)
            logger.info("  %s: %d rows", desc, len(df))

    if not frames:
        logger.error(
            "No HDB data fetched. The data.gov.sg API may be rate-limiting.\n"
            "Alternative: download CSVs manually from https://data.gov.sg/collections/189/view\n"
            "Place them in data/.real_staging/hdb/ and re-run with --dataset hdb_local"
        )
        return pl.DataFrame()

    combined = pl.concat(frames, how="diagonal_relaxed")

    # Normalize column names to match existing schema
    col_map = {
        "month": "month",
        "town": "town",
        "flat_type": "flat_type",
        "block": "block",
        "street_name": "street_name",
        "storey_range": "storey_range",
        "floor_area_sqm": "floor_area_sqm",
        "resale_price": "resale_price",
        "flat_model": "flat_model",
        "lease_commence_date": "lease_commence_date",
        "remaining_lease": "remaining_lease",
    }
    # Keep only columns that exist in the data
    keep = [v for k, v in col_map.items() if k in combined.columns]
    combined = combined.select(keep)

    # Cast numeric columns
    if "floor_area_sqm" in combined.columns:
        combined = combined.with_columns(
            pl.col("floor_area_sqm").cast(pl.Float64, strict=False)
        )
    if "resale_price" in combined.columns:
        combined = combined.with_columns(
            pl.col("resale_price").cast(pl.Float64, strict=False)
        )

    logger.info(
        "HDB combined: %d rows, %d columns", len(combined), len(combined.columns)
    )
    return combined


def source_hdb_local() -> pl.DataFrame:
    """Combine manually-downloaded HDB CSVs from data/.real_staging/hdb/."""
    hdb_dir = STAGING / "hdb"
    if not hdb_dir.exists():
        logger.error(
            "Directory not found: %s\n"
            "Download CSVs from https://data.gov.sg/collections/189/view\n"
            "and place them in data/.real_staging/hdb/",
            hdb_dir,
        )
        return pl.DataFrame()

    frames = []
    for csv_file in sorted(hdb_dir.glob("*.csv")):
        logger.info("Reading %s ...", csv_file.name)
        df = pl.read_csv(csv_file, try_parse_dates=True)
        frames.append(df)
        logger.info("  %d rows", len(df))

    if not frames:
        logger.error("No CSV files found in %s", hdb_dir)
        return pl.DataFrame()

    combined = pl.concat(frames, how="diagonal_relaxed")

    # Cast numeric columns
    for col in ["floor_area_sqm", "resale_price"]:
        if col in combined.columns:
            combined = combined.with_columns(pl.col(col).cast(pl.Float64, strict=False))

    logger.info("HDB local combined: %d rows", len(combined))
    return combined


# ---------------------------------------------------------------------------
# 2. Credit Card Fraud — Kaggle (mlg-ulb/creditcardfraud)
# ---------------------------------------------------------------------------


def source_cc_fraud() -> pl.DataFrame:
    """Download the ULB credit card fraud dataset from Kaggle.

    Requires: pip install kagglehub
    And Kaggle API credentials (~/.kaggle/kaggle.json).

    Schema target (matches existing synthetic):
        transaction_id, v1-v28, amount, time_seconds, is_fraud

    The real dataset has columns: Time, V1-V28, Amount, Class.
    """
    try:
        import kagglehub
    except ImportError:
        logger.error(
            "kagglehub not installed. Run: pip install kagglehub\n"
            "Also need Kaggle API credentials: https://www.kaggle.com/docs/api"
        )
        return pl.DataFrame()

    logger.info("Downloading credit card fraud dataset from Kaggle...")
    path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
    csv_path = Path(path) / "creditcard.csv"

    if not csv_path.exists():
        # Check for alternative locations
        for candidate in Path(path).rglob("creditcard.csv"):
            csv_path = candidate
            break
        else:
            logger.error("creditcard.csv not found in %s", path)
            return pl.DataFrame()

    logger.info("Reading %s ...", csv_path)
    df = pl.read_csv(csv_path)
    logger.info("Raw shape: %s", df.shape)

    # Rename to match existing schema
    rename_map = {"Time": "time_seconds", "Amount": "amount", "Class": "is_fraud"}
    for i in range(1, 29):
        rename_map[f"V{i}"] = f"v{i}"

    df = df.rename(rename_map)

    # Add transaction_id
    df = df.with_row_index("transaction_id", offset=1).with_columns(
        pl.col("transaction_id").cast(pl.Int64)
    )

    # Reorder to match existing schema
    cols = (
        ["transaction_id"]
        + [f"v{i}" for i in range(1, 29)]
        + ["amount", "time_seconds", "is_fraud"]
    )
    df = df.select(cols)

    logger.info(
        "CC Fraud: %d rows, fraud rate: %.3f%%", len(df), df["is_fraud"].mean() * 100
    )
    return df


# ---------------------------------------------------------------------------
# 3. Singapore Parliament Speeches — parleh-mate/GitHub
# ---------------------------------------------------------------------------


def source_parliament() -> pl.DataFrame:
    """Download structured parliament speeches from parleh-mate/singapore-parliament-speeches.

    Schema target (matches existing synthetic):
        text, speaker, date, session
    """
    import requests

    repo_url = "https://raw.githubusercontent.com/parleh-mate/singapore-parliament-speeches/main"

    # Try the main data file — the repo typically has a combined CSV/parquet
    candidates = [
        f"{repo_url}/data/parliament_speeches.csv",
        f"{repo_url}/data/speeches.csv",
        f"{repo_url}/parliament_speeches.csv",
        f"{repo_url}/data/processed/speeches.csv",
    ]

    df = None
    for url in candidates:
        try:
            logger.info("Trying %s ...", url.split("/")[-1])
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                df = pl.read_csv(io.BytesIO(resp.content), try_parse_dates=True)
                logger.info("Found! %d rows", len(df))
                break
        except Exception:
            continue

    if df is None:
        # Fall back to GitHub API to list repo contents
        logger.info("Direct URLs failed. Checking repo structure via GitHub API...")
        api_url = "https://api.github.com/repos/parleh-mate/singapore-parliament-speeches/git/trees/main?recursive=1"
        try:
            resp = requests.get(api_url, timeout=15)
            if resp.status_code == 200:
                tree = resp.json().get("tree", [])
                csv_files = [f["path"] for f in tree if f["path"].endswith(".csv")]
                logger.info("CSV files in repo: %s", csv_files[:10])

                # Download the largest CSV file
                for csv_path in sorted(csv_files, key=lambda x: len(x)):
                    file_url = f"{repo_url}/{csv_path}"
                    try:
                        r = requests.get(file_url, timeout=60)
                        if r.status_code == 200 and len(r.content) > 1000:
                            df = pl.read_csv(
                                io.BytesIO(r.content), try_parse_dates=True
                            )
                            logger.info("Loaded %s: %d rows", csv_path, len(df))
                            break
                    except Exception:
                        continue
        except Exception as e:
            logger.warning("GitHub API failed: %s", e)

    if df is None:
        logger.error(
            "Could not fetch parliament speeches. Download manually from:\n"
            "  https://github.com/parleh-mate/singapore-parliament-speeches\n"
            "Place CSV in data/.real_staging/parliament/"
        )
        return pl.DataFrame()

    # Normalize to match existing schema: text, speaker, date, session
    # The parleh-mate dataset likely has: text, member_name, date, sitting_date, etc.
    col_mapping = {}
    for col in df.columns:
        col_lower = col.lower()
        if "text" in col_lower or "speech" in col_lower or "content" in col_lower:
            col_mapping[col] = "text"
        elif "speaker" in col_lower or "member" in col_lower or "name" in col_lower:
            col_mapping[col] = "speaker"
        elif "date" in col_lower and "session" not in col_lower:
            if "date" not in col_mapping.values():
                col_mapping[col] = "date"
        elif (
            "session" in col_lower
            or "sitting" in col_lower
            or "parliament" in col_lower
        ):
            col_mapping[col] = "session"

    if col_mapping:
        df = df.rename(col_mapping)

    # Ensure required columns exist
    required = {"text", "speaker", "date", "session"}
    missing = required - set(df.columns)
    if missing:
        logger.warning(
            "Missing columns after mapping: %s. Available: %s", missing, df.columns
        )
        for col in missing:
            df = df.with_columns(pl.lit(None).alias(col))

    # Select and return
    result = df.select(["text", "speaker", "date", "session"])
    logger.info("Parliament: %d speeches", len(result))
    return result


# ---------------------------------------------------------------------------
# 4. Product Reviews — Amazon Reviews 2023 (HuggingFace)
# ---------------------------------------------------------------------------


def source_reviews(n: int = 200_000) -> pl.DataFrame:
    """Download a subset of Amazon Reviews 2023 from HuggingFace.

    Requires: pip install datasets

    Schema target (matches existing synthetic):
        review_id, text, rating, product_category, date, helpful_votes
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error(
            "datasets library not installed. Run: pip install datasets\n"
            "This downloads from HuggingFace: McAuley-Lab/Amazon-Reviews-2023"
        )
        return pl.DataFrame()

    logger.info("Downloading Amazon Reviews 2023 (APAC-relevant categories)...")

    # Use streaming to avoid downloading the full 750GB dataset
    # Pick categories relevant to APAC e-commerce
    categories = [
        "Electronics",
        "Cell_Phones_and_Accessories",
        "Home_and_Kitchen",
        "Beauty_and_Personal_Care",
        "Clothing_Shoes_and_Jewelry",
    ]

    all_reviews = []
    per_category = n // len(categories)

    for cat in categories:
        logger.info("  Streaming %s (target: %d) ...", cat, per_category)
        try:
            ds = load_dataset(
                "McAuley-Lab/Amazon-Reviews-2023",
                f"raw_review_{cat}",
                split="full",
                streaming=True,
                trust_remote_code=True,
            )
            count = 0
            for item in ds:
                if count >= per_category:
                    break
                text = item.get("text", "") or ""
                if len(text) < 20:
                    continue
                all_reviews.append(
                    {
                        "text": text[:2000],  # cap length for storage
                        "rating": item.get("rating", 0),
                        "product_category": cat.replace("_", " "),
                        "date": item.get("timestamp", ""),
                        "helpful_votes": item.get("helpful_vote", 0),
                    }
                )
                count += 1

            logger.info("    Got %d reviews from %s", count, cat)
        except Exception as e:
            logger.warning("    Failed for %s: %s", cat, e)

    if not all_reviews:
        logger.error("No reviews fetched.")
        return pl.DataFrame()

    df = pl.DataFrame(all_reviews)
    df = df.with_row_index("review_id", offset=1).with_columns(
        pl.col("review_id").cast(pl.Int64)
    )

    logger.info("Reviews: %d total", len(df))
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

_SOURCES = {
    "hdb": ("HDB Resale (data.gov.sg)", source_hdb, "ascent01/hdb_resale_real.parquet"),
    "hdb_local": (
        "HDB Resale (local CSVs)",
        source_hdb_local,
        "ascent01/hdb_resale_real.parquet",
    ),
    "cc_fraud": (
        "Credit Card Fraud (Kaggle)",
        source_cc_fraud,
        "ascent04/credit_card_fraud_real.parquet",
    ),
    "parliament": (
        "Parliament Speeches (GitHub)",
        source_parliament,
        "ascent08/sg_parliament_speeches_real.parquet",
    ),
    "reviews": (
        "Product Reviews (HuggingFace)",
        source_reviews,
        "ascent08/sg_product_reviews_real.parquet",
    ),
}


def main():
    parser = argparse.ArgumentParser(description="ASCENT real-world dataset sourcing")
    parser.add_argument(
        "--dataset",
        choices=list(_SOURCES.keys()) + ["all"],
        default="all",
        help="Which dataset to source (default: all)",
    )
    args = parser.parse_args()

    STAGING.mkdir(parents=True, exist_ok=True)

    targets = list(_SOURCES.keys()) if args.dataset == "all" else [args.dataset]

    results = []
    for name in targets:
        desc, fn, rel_path = _SOURCES[name]
        logger.info("=" * 60)
        logger.info("Sourcing: %s", desc)
        logger.info("=" * 60)

        df = fn()
        if df is None or len(df) == 0:
            logger.warning("Skipped %s (no data)", name)
            results.append((name, 0, "FAILED"))
            continue

        # Write to staging
        out_dir = STAGING / Path(rel_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = STAGING / rel_path
        df.write_parquet(str(out_path), compression="zstd")
        size_mb = out_path.stat().st_size / (1024 * 1024)

        tier = "GIT" if size_mb < GIT_THRESHOLD_MB else "DRIVE"
        results.append((name, len(df), f"{size_mb:.1f} MB → {tier}"))
        logger.info(
            "Written: %s (%d rows, %.1f MB, %s)", out_path, len(df), size_mb, tier
        )

    # Summary
    print("\n" + "=" * 60)
    print("SOURCING SUMMARY")
    print("=" * 60)
    for name, rows, status in results:
        desc = _SOURCES[name][0]
        print(f"  {desc:<45} {rows:>8} rows  {status}")

    print("\nNext steps:")
    print("  1. Review files in data/.real_staging/")
    print("  2. STOP: clear redistribution rights and personal data for each source")
    print("     and record the result in specs/datasets.md. If unclear, keep the")
    print("     synthetic file.")
    print("  3. Cleared GIT-tier files: move to data/ascentNN/ (ordinary git files)")
    print("  4. Cleared DRIVE-tier files: need a public address that the data loader can read")
    print("  5. Update shared/data_loader.py if column schemas changed")
    print("  6. Run: .venv/bin/python -m pytest tests/ -x")


if __name__ == "__main__":
    main()
