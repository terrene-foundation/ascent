# ASCENT08 — NLP & Transformers

_From raw text to transformers. The journey from bag-of-words to attention._

| Attribute     | Value                                                          |
| ------------- | -------------------------------------------------------------- |
| Certificate   | Advanced                                                       |
| Position      | 8 / 10                                                         |
| Scaffolding   | ~30% (structure + imports given, most implementation stripped) |
| Prerequisites | Foundation Certificate, ASCENT07                               |
| Time          | ~32 contact hours (8 exercises × 4h)                           |
| Quiz          | `modules/assessment/quizzes/quiz_ascent08.py`                  |

## Learning Outcomes

On completing M8 a student can:

1. Build a text preprocessing pipeline with tokenisation (word, BPE, WordPiece), stemming, lemmatisation, n-grams
2. Implement Bag-of-Words and TF-IDF for document search, compare with BM25
3. Train Word2Vec (skip-gram), try analogies, understand CBOW and GloVe
4. Implement RNN, LSTM and bidirectional cells, and compare how their gradients fade
5. Implement scaled dot-product attention and multi-head attention with visualisation
6. Build a transformer encoder from scratch: positional encoding, LayerNorm, attention
7. Train a TF-IDF baseline, search classical models with `AutoMLEngine`, register via `ModelRegistry`
8. Ship an end-to-end NLP pipeline that names the category of a news article: preprocess → TF-IDF → classify → export

## Lesson Inventory

| #   | Lesson                                | Theory                                                                | Kailash SDK                                     | Exercise                                  |
| --- | ------------------------------------- | --------------------------------------------------------------------- | ----------------------------------------------- | ----------------------------------------- |
| 8.1 | Text Preprocessing                    | Tokenisation (word, BPE, WordPiece), stemming, lemmatisation, n-grams | `PreprocessingPipeline`                         | Text preprocessing pipeline               |
| 8.2 | BoW & TF-IDF                          | Bag of Words, TF-IDF formula, BM25, document search                   | `DataExplorer`                                  | BoW and TF-IDF on document corpus         |
| 8.3 | Word Embeddings                       | Word2Vec (skip-gram, CBOW), GloVe, analogy tasks                      | `DimReductionEngine` (t-SNE), `ModelVisualizer` | Word2Vec training and visualisation       |
| 8.4 | Sequence Models                       | RNNs, LSTMs, gating mechanisms, bidirectional models                  | `ModelVisualizer`                               | RNN / LSTM gradient flow                  |
| 8.5 | Attention Mechanisms                  | Scaled dot-product, multi-head attention, visualisation               | `ModelVisualizer`                               | Attention mechanism implementation        |
| 8.6 | Transformer Architecture              | Positional encoding, encoder / decoder, LayerNorm                     | Manual implementation                           | Build transformer encoder from components |
| 8.7 | TF-IDF Baseline + AutoMLEngine Search | BERT, GPT, fine-tuning, decoding strategies                           | `AutoMLEngine`, `ModelRegistry`                 | TF-IDF Baseline + AutoMLEngine Search     |
| 8.8 | NLP Pipeline Capstone                 | End-to-end: preprocess → TF-IDF → classify → export                   | Full M8 toolkit                                 | Full NLP pipeline with ONNX export        |

## Datasets

All data is synthetic unless noted (see `datasets.md`, "What is committed today"):

- `ascent08/sg_news_articles` (5,000 articles, 8.1, 8.3, 8.6 and 8.8)
- `ascent08/sg_parliament_speeches` (500 speeches with invented text, 8.2)
- `ascent08/sg_product_reviews` (2,000 reviews, 8.4, 8.5 and 8.7)

## Kailash Surface Area

| Package      | Floor     | Used for                                                                                                      |
| ------------ | --------- | ------------------------------------------------------------------------------------------------------------- |
| `kailash`    | `>=2.8.5` | `ConnectionManager` for stored models                                                                         |
| `kailash-ml` | `>=0.9.0` | `PreprocessingPipeline`, `ModelVisualizer`, `TrainingPipeline`, `AutoMLEngine`, `ModelRegistry`, `OnnxBridge` |

## 8.7 Title Lock

Lesson 8.7 was historically titled "Transfer Learning with Transformers." As of 2026-04-13 (red-team round 4 fix) the title is **"TF-IDF Baseline + AutoMLEngine Search"** to honestly reflect the exercise body, which uses a logistic regression baseline and an AutoMLEngine search over its three fixed models (random forest, gradient boosting, logistic regression) — not a raw transformer fine-tune.

**Why**: the curriculum claim must match the code the student runs. The transformer-fine-tune form requires `transformers` + `peft` + `trl` which are covered by the `kailash-align` path, not kailash-ml's current search surface. The honest title is load-bearing.

Any restoration of the original title MUST either (a) add a real transformer fine-tune path, or (b) be rejected as reverting a red-team finding.

## Pedagogy Notes

- **Feature Engineering Spectrum: Learned & Contextual stage.** M8's attention mechanisms (8.5, 8.6) are where learned, context-dependent features become the teaching focus. Self-attention is the feature engineer.
- **Manual attention, framework classification**: 8.5-8.6 require scratch implementation of attention; 8.7-8.8 hand the result to `AutoMLEngine` and `OnnxBridge`. Same inversion rationale as M7.

## Active Deferrals

None specific to M8. Real transformer fine-tuning lives in M9/M10 where `kailash-align` owns the surface.

## Prerequisites for downstream modules

- M9 depends on M8 transformer fluency for LLM architecture
- M10 depends on M8 tokenisation and M8.7's transfer-learning framing for alignment exercises

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 8.
