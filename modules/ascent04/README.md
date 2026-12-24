# Module 4: Unsupervised ML, Anomaly Detection & NLP

**Kailash**: kailash-ml (ClusteringEngine, EnsembleEngine, DriftMonitor, InferenceServer), Nexus | **Scaffolding**: 40%

## Lecture (3h)

- **4A** Unsupervised ML: spectral clustering, HDBSCAN, GMM (EM algorithm), PCA/t-SNE/UMAP, anomaly detection (Isolation Forest, LOF)
- **4B** NLP: TF-IDF/BM25, Word2Vec/GloVe, LDA/NMF/BERTopic, sentiment analysis
- **4C** Deep Learning: universal approximation, residual connections, attention mechanism, BatchNorm/LayerNorm, CNN, LSTM/GRU, training dynamics

## Lab (3h) — 8 Exercises

1. Clustering comparison: K-means, spectral, HDBSCAN with ClusteringEngine
2. EM algorithm and Gaussian Mixture Models on customer data
3. Dimensionality reduction: PCA, t-SNE, UMAP comparison
4. Anomaly detection with EnsembleEngine score blending
5. NLP: topics in a synthetic Singapore news corpus (BERTopic or NMF) and how they change over time
6. DriftMonitor: simulate drift, detect with PSI + KS test
7. Deep learning foundations: CNN on made-up X-ray-sized images with ONNX export
8. Capstone: put a credit model into service with InferenceServer + Nexus

## Datasets

All data is synthetic, written by a program: e-commerce customers (100,000), card payments with 0.5% fraud (50,000), news articles in Singapore style (5,000), and the credit applications of Module 3 (100,000). Exercise 7 makes 5,000 random-noise images in the shape of small X-rays
