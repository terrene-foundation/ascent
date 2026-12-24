# Module 8: NLP & Transformers

**Kailash**: kailash-ml (ModelVisualizer, DimReductionEngine, AutoMLEngine, TrainingPipeline, ModelRegistry, OnnxBridge) | **Scaffolding**: 30%

## Lecture (3h)

- **8A-B** Text Foundations: tokenization (word, BPE, WordPiece), stemming, lemmatization, n-grams, BoW, TF-IDF, BM25
- **8C-D** Embeddings & Sequences: Word2Vec (skip-gram, CBOW), GloVe, ELMo, RNNs, LSTMs, bidirectional models, vanishing gradients in sequences
- **8E-H** Attention & Transformers: scaled dot-product attention, multi-head attention, positional encoding, transformer encoder/decoder, BERT, GPT, transfer learning, NLP tasks, decoding strategies

## Lab (3h) — 8 Exercises

1. Text preprocessing pipeline (tokenization, BPE, stemming, lemmatization, n-grams)
2. Bag of Words and TF-IDF (BoW, TF-IDF formula, BM25, document search)
3. Word embeddings (Word2Vec skip-gram, analogies, t-SNE visualization)
4. Sequence models — RNNs and LSTMs (gating mechanisms, vanishing gradients)
5. Attention mechanisms (scaled dot-product, multi-head, attention charts)
6. Transformer architecture (positional encoding, encoder layer, LayerNorm)
7. TF-IDF baseline and AutoMLEngine search (TrainingPipeline, ModelRegistry)
8. Capstone: full NLP pipeline (preprocessing → TF-IDF → classifier → OnnxBridge)

## Datasets

All data is synthetic, written by a program, unless noted.

- `ascent08/sg_news_articles` (5,000 articles, 8.1, 8.3, 8.6 and 8.8)
- `ascent08/sg_parliament_speeches` (500 speeches with invented text, 8.2)
- `ascent08/sg_product_reviews` (2,000 reviews, 8.4, 8.5 and 8.7)
