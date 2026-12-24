# ASCENT04 — Unsupervised ML, Anomaly Detection & NLP

_Clustering, dimensionality reduction, anomaly detection, NLP intro, and production drift monitoring._

| Attribute     | Value                                         |
| ------------- | --------------------------------------------- |
| Certificate   | Foundation                                    |
| Position      | 4 / 10                                        |
| Scaffolding   | ~40% (setup + calls + logic stripped)         |
| Prerequisites | ASCENT01, ASCENT02, ASCENT03                  |
| Time          | ~32 contact hours (8 exercises × 4h)          |
| Quiz          | `modules/assessment/quizzes/quiz_ascent04.py` |

## Learning Outcomes

On completing M4 a student can:

1. Run K-means, spectral clustering, HDBSCAN and select `k` with `ClusteringEngine.sweep_k`
2. Apply the EM algorithm via GMM with BIC model selection and soft assignments
3. Reduce dimensionality with PCA, t-SNE, UMAP and interpret explained variance / perplexity
4. Build an anomaly detection ensemble combining IsolationForest + LOF via `EnsembleEngine` (`blend`, `stack`, `bag`, `boost`)
5. Apply NLP basics (TF-IDF, BM25, Word2Vec, BERTopic) with NPMI coherence evaluation
6. Watch a model's data with `DriftMonitor` and detect PSI / KS drift in production
7. Understand DL foundations (backprop, gradient flow, CNN, ResBlock, BatchNorm) and export to ONNX
8. Ship an `InferenceServer` via a `Nexus` capstone with two channels (web API + command line)

## Lesson Inventory

| #   | Lesson                        | Theory                                             | Kailash SDK                                                 | Exercise                                 |
| --- | ----------------------------- | -------------------------------------------------- | ----------------------------------------------------------- | ---------------------------------------- |
| 4.1 | Clustering                    | K-means, spectral, HDBSCAN, gap statistic          | `ClusteringEngine`, `ModelVisualizer`                       | Clustering comparison on customer data   |
| 4.2 | EM & Gaussian Mixture Models  | EM algorithm, GMM, BIC selection, soft assignments | `ModelVisualizer`, `ClusteringEngine`                       | GMM on e-commerce customer segmentation  |
| 4.3 | Dimensionality Reduction      | PCA, t-SNE, UMAP, explained variance, perplexity   | `ModelVisualizer` for embeddings                            | PCA / t-SNE / UMAP comparison            |
| 4.4 | Anomaly Detection & Ensembles | IsolationForest, LOF, score blending, ensembles    | `EnsembleEngine` (`blend()`, `stack()`, `bag()`, `boost()`) | Anomaly detection with ensemble scoring  |
| 4.5 | NLP: Text to Topics           | TF-IDF, BM25, Word2Vec, BERTopic, NPMI coherence   | `ModelVisualizer` for topics                                | Topics in a synthetic news corpus        |
| 4.6 | Drift Monitoring              | PSI, KS test, performance degradation, monitoring  | `DriftMonitor`, `ConnectionManager`                         | Simulate drift in credit data, detect it |
| 4.7 | Deep Learning Foundations     | Backprop, gradient flow, CNN, ResBlock, BatchNorm  | `ModelVisualizer.training_history()`; `OnnxBridge` check    | CNN with ONNX export through PyTorch     |
| 4.8 | Capstone: Inference + Nexus   | Model serving, `InferenceServer`, multi-channel    | `ModelRegistry`, `InferenceServer`, `Nexus`                 | InferenceServer + Nexus: web API + CLI   |

## Datasets

All data is synthetic (see `datasets.md`, "What is committed today"):

- `ascent04/ecommerce_customers` (100,000 customers, clustering + segmentation, 4.1-4.3)
- `ascent04/credit_card_fraud` (50,000 payments, 0.5% fraud, anomaly detection, 4.4)
- `ascent04/sg_news_corpus` (5,000 articles, topic modelling, 4.5)
- `ascent03/sg_credit_scoring` (100,000 applications, 4.6 and 4.8)
- 4.7 makes 5,000 random-noise images with random labels, in the shape of small X-rays, in the exercise itself

## Kailash Surface Area

| Package         | Floor     | Used for                                                                              |
| --------------- | --------- | ------------------------------------------------------------------------------------- |
| `kailash`       | `>=2.8.5` | `ConnectionManager` for drift persistence                                             |
| `kailash-ml`    | `>=0.9.0` | `ClusteringEngine`, `EnsembleEngine`, `DriftMonitor`, `InferenceServer`, `OnnxBridge` |
| `kailash-nexus` | `>=2.0.1` | `Nexus` multi-channel deployment capstone                                             |

## Pedagogy Notes

- **Feature Engineering Spectrum: Automated stage.** After the manual features of M2-M3, M4 lets the algorithm find structure in the data: clusters, components and topics. `ClusteringEngine` compares clustering settings in one call. `AutoMLEngine` is not used here: it supports only classification and regression.
- **DriftMonitor is the production mindset flip.** 4.6 is the first lesson where "running in production" becomes a concept students handle — they simulate drift in the data that a model receives, then detect it. This mindset carries forward.
- **Capstone = web API + command line from one registration.** 4.8 is the first use of Nexus. Students register a function once and can call it in two ways. In the installed version (2.0.1) AI agents cannot reach it over MCP, although the log says so; Module 5 teaches `MCPServer` for that.

## Active Deferrals

See `deferrals.md` § D1. M4 is the module most affected by the sklearn deferral:

- 4.1 `sklearn.cluster.KMeans`, `SpectralClustering`, `sklearn.mixture.GaussianMixture`, `sklearn.metrics` silhouette, `sklearn.preprocessing.StandardScaler`
- 4.2 `sklearn.mixture.GaussianMixture`
- 4.3 `sklearn.decomposition.PCA`, `sklearn.manifold.TSNE`
- 4.4 `sklearn.ensemble.IsolationForest`, `sklearn.neighbors.LocalOutlierFactor`
- 4.5 `sklearn.feature_extraction.text.TfidfVectorizer`, `CountVectorizer`, `sklearn.decomposition.NMF`
- 4.7 `import torch`, `torch.nn`, `torch.optim`, `torch.utils.data.DataLoader` (pending kailash-ml DL engine expansion)

When `AutoMLEngine` ships explicit clustering / DR / anomaly-ensemble branches that cover the full surface, these exercises retrofit.

## Prerequisites for downstream modules

- M5 depends on Nexus fluency from 4.8
- M6 depends on DriftMonitor from 4.6 (monitoring is re-used in the governance exercises)
- M7 depends on the CNN / ONNX foundation from 4.7-4.8

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 4.
