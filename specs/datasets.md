# Dataset Catalogue

Authoritative inventory of every dataset ASCENT exercises depend on — with source, size, hosting, and module usage.

## Design Principles

1. **Singapore / APAC bias where possible.** Relevance over novelty — students working with local context engage harder than with yet another Iris or Titanic run.
2. **Messy over clean.** Real pipelines deal with missing values, inconsistent dtypes, and timezone pain. Curated toy datasets teach patterns students then discover are wrong on real data.
3. **Public-domain or permissively licensed.** No dataset may have redistribution restrictions incompatible with Apache-2.0 / CC-BY-4.0.
4. **Sized for the module's scaffolding level.** Foundation modules use smaller datasets (<500K rows); Advanced modules may use larger corpora where needed for DL / NLP.
5. **Deterministic loading.** Every dataset loads through `shared.data_loader.ASCENTDataLoader`. Exercises never hand-roll a path.

## Catalogue

| Name                          | Size             | Source                   | Used in     | Notes                                       |
| ----------------------------- | ---------------- | ------------------------ | ----------- | ------------------------------------------- |
| HDB Resale Transactions       | 15M+ rows        | data.gov.sg              | M1, M2      | Messy: town aliases, block prefix noise     |
| Singapore Economic Indicators | ~2K rows         | SingStat + MAS           | M1          | Monthly macro series with mixed cadences    |
| Taxi Trips                    | ~2M rows         | LTA DataMall             | M1          | Timezones, trip anomalies                   |
| E-commerce Experiment         | 500K users       | Public dataset           | M2, M4      | A/B test sample, SRM quirks                 |
| Healthcare ICU                | 60K stays        | MIMIC-derived            | M2          | DiD case study, deidentified                |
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

## Hosting

- **Small datasets** (<10 MB): committed to the repo under `data/ascentNN/`.
- **Medium datasets** (10-200 MB): hosted on the Terrene Foundation Google Drive, downloaded via `gdown` on first access. The `ASCENTDataLoader` caches locally after first download.
- **Large datasets** (>200 MB): hosted on the Terrene Foundation Google Drive, with `ASCENTDataLoader` supporting partial downloads and column-selective reads.

## Known Size Gaps

Some datasets documented in the curriculum v5 brief are currently undersized in the repo vs the specified target. Per memory note `project_data_hosting.md`: 8 datasets are 5-100× smaller than curriculum spec. This is a KNOWN GAP with the disposition **hosting infrastructure upgrade in progress**. The affected exercises run correctly at the current sizes; the curriculum gains statistical richness once the larger files land.

## Licensing

Every dataset in the catalogue has been verified as public-domain or permissively licensed. No dataset carries a share-alike requirement that would conflict with Apache-2.0 code or CC-BY-4.0 specs.

## Verification

`tests/test_datasets.py` asserts that every dataset referenced in exercise code can be loaded via `ASCENTDataLoader` against the currently-committed or currently-hosted copy. This is the "declared = reachable" invariant for data, parallel to the "declared = imported" rule for code.
