# Dataset Catalogue

Authoritative inventory of every dataset ASCENT exercises depend on — with source, size, hosting, and module usage.

## Design Principles

1. **Singapore / APAC bias where possible.** Relevance over novelty — students working with local context engage harder than with yet another Iris or Titanic run.
2. **Messy over clean.** Real pipelines deal with missing values, inconsistent dtypes, and timezone pain. Curated toy datasets teach patterns students then discover are wrong on real data.
3. **Synthetic, public-domain or permissively licensed.** No dataset may have redistribution restrictions incompatible with Apache-2.0 / CC-BY-4.0. Rights and personal-data checks come before any real data enters the repo or the shared Drive.
4. **Sized for the module's scaffolding level.** Foundation modules use smaller datasets (<500K rows); Advanced modules may use larger corpora where needed for DL / NLP.
5. **Deterministic loading.** Every dataset loads through `shared.data_loader.ASCENTDataLoader`. Exercises never hand-roll a path.

## Catalogue

This table describes the target catalogue: the real-world source or style each dataset stands for, and its intended size. It is not a statement about the files in `data/`. For those, see "What is committed today".

| Name                          | Size             | Source                   | Used in     | Notes                                       |
| ----------------------------- | ---------------- | ------------------------ | ----------- | ------------------------------------------- |
| HDB Resale Transactions       | 15M+ rows        | data.gov.sg              | M1, M2      | Messy: town aliases, block prefix noise     |
| Singapore Economic Indicators | ~2K rows         | SingStat + MAS           | M1          | Monthly macro series with mixed cadences    |
| Taxi Trips                    | ~2M rows         | LTA DataMall             | M1          | Timezones, trip anomalies                   |
| E-commerce Experiment         | 500K users       | Public dataset           | M2, M4      | A/B test sample, SRM quirks                 |
| Healthcare ICU                | 60K stays        | Synthetic, MIMIC-style   | M2          | DiD case study; contains no MIMIC data      |
| Singapore Credit Scoring      | 100K apps        | Public de-identified     | M3          | 12% default rate, imbalance workshop        |
| Lending Club                  | 300K+            | Lending Club public      | M3          | Full loan lifecycle for production pipeline |
| Credit Card Fraud             | 284K tx          | Public PCA-anonymised    | M4          | Extreme imbalance for IsolationForest / LOF |
| Singapore News Corpus         | ~50K docs        | CommonCrawl + sg domains | M4, M8      | Topic modelling + sentiment                 |
| ChestX-ray14 sample           | ~10K images      | NIH public               | M4, M7      | CNN training, ONNX export                   |
| Kailash SDK Docs              | n/a              | This repo + upstream     | M5          | RAG corpus (dogfooding the SDK)             |
| Singapore AI Verify corpus    | ~500 docs        | IMDA public              | M5, M6, M10 | Governance + RAG exercises                  |
| SFT Preference Q&A            | 1000 pairs       | Curated                  | M6, M9      | LoRA / DPO alignment                        |
| Preference Pairs              | 500 pairs        | Curated                  | M6, M9      | DPO Bradley-Terry                           |
| Gymnasium environments        | n/a              | Gymnasium library        | M6, M10     | Inventory management RL                     |
| MNIST / Fashion-MNIST sample  | ~10K images each | Public                   | M7          | DL foundations                              |
| Synthetic spirals             | parametric       | Generated                | M7          | XOR / decision boundary teaching            |
| Singapore Parliament speeches | ~100K docs       | parliament.gov.sg        | M8          | NLP: sequence models, sentiment             |
| Product reviews               | ~200K reviews    | Public APAC e-commerce   | M8          | Sentiment, transfer learning                |
| Singapore company reports     | n/a              | SGX public               | M9          | RAG + agent exercises                       |
| Singapore regulations         | ~1K docs         | MAS / IMDA               | M9, M10     | RAG + governance                            |

## What is committed today

Every data file under `data/` is synthetic, apart from the reference tables listed below. `scripts/generate_datasets.py` and `scripts/generate_m9_m10_datasets.py` write them, with one exception noted below. That includes files whose names suggest a real source: ICU, credit card fraud, HDB resale, news, parliament speeches, product reviews, company reports, regulations, MNIST and Fashion-MNIST. Points to keep in mind when teaching with them:

- `mrt_stations`, `schools` and `sg_cooling_measures` are small hand-written reference tables of real places and policy events. Check them against an official source before relying on a detail.
- `sg_company_reports`, `sg_regulations`, `sg_parliament_speeches` and the news files name real companies, regulators or ministerial roles, but their text and figures are invented. Never present them as real filings, rules or statements.

**Exception:** `data/ascent01/sg_weather.csv` is synthetic too, but its generator was not kept in this repo. The data shows it: each day has one random station, one day has almost no link to the next, and rainfall follows the weather label. Never present it as real weather records.

## Hosting

- **Small datasets** (<10 MB): committed to the repo under `data/ascentNN/` with Git LFS. After cloning, run `git lfs install` and `git lfs pull`. Without that, the files are small text pointers, and `ASCENTDataLoader` stops with a message telling you to run `git lfs pull`.
- **Medium datasets** (10-200 MB): hosted on the Terrene Foundation Google Drive, downloaded via `gdown` on first access. The `ASCENTDataLoader` caches locally after first download.
- **Large datasets** (>200 MB): hosted on the Terrene Foundation Google Drive, with `ASCENTDataLoader` supporting partial downloads and column-selective reads.

## Dataset Size Status (updated 2026-04-14)

### Resolved — scaled up in generate_datasets.py

| Dataset              | Before           | After                             | Spec Target | Status                        |
| -------------------- | ---------------- | --------------------------------- | ----------- | ----------------------------- |
| Healthcare ICU       | 1,500 admissions | 60,000 admissions                 | 60K stays   | Met                           |
| E-commerce Customers | 50,000           | 100,000 (capped; t-SNE is O(n^2)) | 200K        | Partial — full 200K via Drive |
| Inventory Demand     | 90 rows          | 3,650 rows (10 SKUs × 365 days)   | Real-world  | Met                           |

### Pending — real-world data sourcing via `scripts/source_real_datasets.py`

| Dataset                | Current (synthetic) | Spec Target  | Real Source                                         | Blocker                                           |
| ---------------------- | ------------------- | ------------ | --------------------------------------------------- | ------------------------------------------------- |
| HDB Resale             | 150K (synthetic)    | 1M+ (real)   | data.gov.sg collections/189                         | API rate limits; manual CSV download works        |
| Credit Card Fraud      | 50K (synthetic)     | 284K (real)  | Kaggle mlg-ulb/creditcardfraud                      | Needs Kaggle API credentials                      |
| SG Parliament Speeches | 500 (synthetic)     | 100K+ (real) | parleh-mate/singapore-parliament-speeches on GitHub | Direct download, needs schema alignment           |
| Product Reviews        | 2K (synthetic)      | 200K (real)  | McAuley-Lab/Amazon-Reviews-2023 on HuggingFace      | Needs `datasets` library, streaming download      |
| SG News Corpus         | 5K (synthetic)      | 50K (real)   | CommonCrawl News filtered to .sg domains            | No ready-made dataset; extraction pipeline needed |

### Sourcing workflow

1. Run `scripts/source_real_datasets.py --dataset <name>` for each dataset. It only writes to `data/.real_staging/`, which must never be committed.
2. Clear rights and privacy before the data goes anywhere else. Record in the table under "Licensing" the licence or terms, who checked them and when, and whether the data holds personal information, including names or free text people wrote.
3. If either check fails or is unclear, keep the synthetic file.
4. Only after clearance, choose storage by size: under 10 MB, replace the synthetic file in `data/ascentNN/` through Git LFS; larger files go to the shared Google Drive folder that `shared/data_loader.py` reads.
5. `ASCENTDataLoader` reads the local file first and uses Drive only when no local file exists.

## Licensing

The generated files are the Foundation's own synthetic data. Real sources have **not** been cleared for redistribution. Status of each candidate:

| Candidate source                            | Rights to redistribute                                                                                  | Personal data                          | Cleared |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------- | -------------------------------------- | ------- |
| data.gov.sg HDB resale                      | Not yet checked against the site's current terms                                                        | None expected                          | No      |
| Kaggle mlg-ulb/creditcardfraud              | Not yet checked; look for share-alike terms                                                             | Anonymised by the publisher            | No      |
| parleh-mate/singapore-parliament-speeches   | Not yet checked, for the repo and for the underlying Hansard text                                       | Named speakers, public record          | No      |
| McAuley-Lab/Amazon-Reviews-2023             | The maintainers say they cannot assign a licence ([discussion](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1)) | Free text written by reviewers         | No      |
| CommonCrawl news, .sg domains               | Not yet checked; publishers hold the copyright                                                          | Named people in articles               | No      |

MIMIC data must never be used here: it is available only under PhysioNet's credentialed access terms, which restrict sharing.

## Verification

`tests/test_datasets.py` asserts that every dataset referenced in exercise code can be loaded via `ASCENTDataLoader` against the currently-committed or currently-hosted copy. This is the "declared = reachable" invariant for data, parallel to the "declared = imported" rule for code.
