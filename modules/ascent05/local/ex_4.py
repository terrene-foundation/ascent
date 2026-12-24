# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT05 — Exercise 4: RAG Systems
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build a RAGResearchAgent that answers from six short documents on
#   the Kailash SDK and Singapore AI rules. Check the answers with two rough
#   scores, and compare dense with hybrid retrieval.
#
# TASKS:
#   1. Split the documents into overlapping chunks
#   2. Build a RAGResearchAgent that searches only these chunks
#   3. Write two rough scores: faithfulness and relevance
#   4. Compare dense with hybrid retrieval on the same questions
#   5. Read what the four RAGAS metrics measure
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

from kaizen.retrieval.vector_store import HybridVectorStore
from kaizen_agents.agents.specialized.rag_research import RAGResearchAgent

from shared.kailash_helpers import setup_environment

setup_environment()

model = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))
if not model or not os.environ.get("OPENAI_API_KEY"):
    print("Set OPENAI_API_KEY and DEFAULT_LLM_MODEL in .env to run this exercise")
    raise SystemExit(0)

# The document search needs this package. The first run downloads a model of about 90 MB.
try:
    import sentence_transformers  # noqa: F401
except ImportError:
    raise SystemExit("sentence-transformers is missing. Run: uv sync --extra full")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Split the documents into chunks
# ══════════════════════════════════════════════════════════════════════

# Short summaries written for this exercise. A real system would load full documents.
sdk_docs = [
    {
        "title": "DataExplorer — Automated Data Profiling",
        "content": "DataExplorer provides async profiling of polars DataFrames. Key methods: profile() returns DataProfile with column statistics, correlation matrices (Pearson, Spearman, Cramer's V), and data quality alerts. AlertConfig lets you configure thresholds for 8 alert types: high_nulls, constant, high_skewness, high_zeros, high_cardinality, high_correlation, duplicates, imbalanced.",
        "source": "kailash-ml docs",
    },
    {
        "title": "TrainingPipeline — Model Training Lifecycle",
        "content": "TrainingPipeline orchestrates model training with ModelSpec (model class + hyperparameters), EvalSpec (metrics, split strategy), and FeatureSchema. Supports sklearn, LightGBM, and PyTorch Lightning frameworks. Integrated with ExperimentTracker for logging and ModelRegistry for artifact storage.",
        "source": "kailash-ml docs",
    },
    {
        "title": "DriftMonitor — Production Model Monitoring",
        "content": "DriftMonitor detects data drift using PSI (Population Stability Index) and KS (Kolmogorov-Smirnov) tests. PSI > 0.1 indicates moderate drift, > 0.25 indicates severe drift. DriftSpec sets which features to check and the thresholds to use. Integrates with ModelRegistry for model lifecycle management.",
        "source": "kailash-ml docs",
    },
    {
        "title": "Singapore AI Verify Framework",
        "content": "AI Verify is Singapore's AI governance testing framework. It assesses AI systems across 11 principles: transparency, explainability, repeatability, safety, security, robustness, fairness, data governance, accountability, human agency and oversight, and inclusive growth with societal and environmental well-being. Using it is voluntary: organisations test themselves with technical tests and process checks. It is not a licence.",
        "source": "IMDA Singapore",
    },
    {
        "title": "MAS on AI in Financial Services",
        "content": "The Monetary Authority of Singapore (MAS) published the FEAT principles in 2018: fairness, ethics, accountability and transparency. They are principles, not a law. On 7 October 2026 MAS issued Guidelines on Artificial Intelligence Risk Management for all financial institutions. They take effect in steps from 7 October 2027. MAS expects a responsible board, a list of all AI uses, and controls over the whole life cycle, such as explainability, human oversight and monitoring for drift.",
        "source": "MAS publications",
    },
    {
        "title": "PACT Governance Framework",
        "content": "PACT (Principles for Accountable Compute Trust) uses D/T/R (Department/Team/Role) addressing for access control. GovernanceEngine enforces operating envelopes with monotonic tightening — child contexts cannot exceed parent permissions. GovernanceContext is a frozen dataclass: agents receive but cannot modify their governance.",
        "source": "kailash-pact docs",
    },
]

# A long document covers many topics, so RAG systems split documents into chunks and
# search the chunks. Real chunks often have a few hundred words. These documents are
# short, so 30 words are enough here. Neighbouring chunks share some words, so that a
# sentence cut at the end of one chunk keeps some of its context in the next.
def split_into_chunks(text: str, size: int = 30, overlap: int = 8) -> list[str]:
    """Split text into chunks of at most `size` words; neighbours share `overlap` words."""
    # TODO: Implement split_into_chunks():
    #   1. words = text.split()
    #   2. Each chunk starts size - overlap words after the one before it. Use
    #      range(0, max(len(words) - overlap, 1), size - overlap) for the start positions,
    #      so that no chunk holds only words that the one before it already has
    #   3. Return a list with " ".join(words[start : start + size]) for each start
    ____
    ____
    ____


# TODO: Make one list with every chunk of every document. For document number i (d) and
#   part number j (part) of split_into_chunks(d["content"]), add the dictionary
#   {"id": f"doc{i}-part{j}", "title": d["title"], "content": part, "metadata": {}}
chunks = ____  # Hint: a list with two for loops, over enumerate(sdk_docs) and enumerate(split_into_chunks(d["content"]))

print(f"=== Document Corpus ===")
print(f"Documents: {len(sdk_docs)}, chunks: {len(chunks)}")
for d in sdk_docs:
    print(f"  [{d['source']}] {d['title']}")
print(f"The first two chunks share a few words:")
for chunk in chunks[:2]:
    print(f"  {chunk['id']}: {chunk['content']}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Build RAGResearchAgent
# ══════════════════════════════════════════════════════════════════════


questions = [
    "How does Kailash detect data drift in production models?",
    "What does Singapore's AI Verify framework check in an AI system?",
    "How does PACT ensure agents cannot exceed their governance boundaries?",
]


# The agent reads its fields from JSON, so tell the model to answer in JSON.
# Without this setting, this version of Kaizen offers the model extra tools, and
# the model may call a tool instead of answering.
JSON_ANSWER = {"type": "json_object"}


def build_rag_agent():
    # TODO: Implement build_rag_agent():
    #   1. Create store = HybridVectorStore(), then
    #      RAGResearchAgent(model=model, vector_store=store, provider_config=JSON_ANSWER).
    #      Without your own store the agent starts with five sample documents, and its
    #      answers could use them.
    #   2. Call store.add_documents(chunks)
    #   3. For each q in questions: call agent.run(query=q). A failed agent returns its error
    #      in the result and does not raise it, so raise RuntimeError when "error" is in the
    #      result or "answer" is missing.
    #   4. Print the answer, the sources and the confidence ("not given" when it is missing),
    #      and append the result to a list. "sources" holds the ids of the chunks that the
    #      agent retrieved.
    #   5. Return (store, results)
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____


store, rag_results = build_rag_agent()


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Evaluate retrieval quality (RAGAS-style)
# ══════════════════════════════════════════════════════════════════════


# These two scores only compare words, so they are rough. The real RAGAS metrics
# ask a model whether each claim is supported.
def evaluate_faithfulness(answer: str, context: str) -> float:
    """Share of answer sentences that have a longer word in common with the context."""
    # TODO: Split answer on "." into sentences with len > 10;
    #   count sentences where any word (len > 4) appears in context (lowercased)
    #   return supported / len(sentences). Return 0.0 if there are no sentences:
    #   an empty answer must not get a good score.
    ____
    ____
    ____
    ____


def evaluate_relevance(question: str, answer: str) -> float:
    """Share of question words that also appear in the answer, doubled, up to 1."""
    # TODO: Compute word overlap: q_words & a_words (both lowercased sets from split())
    #   return min(overlap_ratio * 2, 1.0)
    ____
    ____
    ____


print(f"\n=== RAGAS-style Evaluation ===")

# TODO: For each (question, rag_result) pair:
#   - Read the answer from result["answer"], and confidence = result.get("confidence")
#   - Build relevant_docs: join the "content" of the chunks whose "id" is in result["sources"]
#   - Call evaluate_faithfulness(answer, relevant_docs) and evaluate_relevance(q, answer)
#   - Print Q{i+1}, faithfulness, relevance, and the self-rated confidence. When the model
#     gave no number, print "not given": do not invent one.
____
____
____
____
____
____
____
____
____
____


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Retrieval strategy comparison
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Retrieval Strategy Comparison ===")
for q in questions:
    dense = store.search(q, top_k=3, similarity_threshold=0.0)
    hybrid = store.hybrid_search(q, top_k=3)
    print(f"\nQ: {q}")
    print(f"  Dense:  {[d['title'] for d in dense]}")
    print(f"  Hybrid: {[d['title'] for d in hybrid]}")
print("A title that appears twice stands for two chunks of the same document.")
print("With so few chunks the two lists can be the same.")

print(
    """
Dense retrieval (embedding similarity):
  + Captures semantic meaning ("data drift" matches "distribution shift")
  - Expensive to compute, requires embedding model
  - Can hallucinate relevance for semantically similar but factually unrelated docs

Sparse retrieval (BM25/TF-IDF):
  + Fast, exact keyword matching
  + No embedding model needed
  - Misses synonyms ("drift" won't match "shift")
  - No semantic understanding

Hybrid (dense + sparse):
  + Finds documents by meaning and by exact words
  + Can be followed by re-ranking with a cross-encoder for precision
  - More complex and slower than either one alone
  → Many production RAG systems use it
"""
)


# ══════════════════════════════════════════════════════════════════════
# TASK 5: RAGAS metrics explained
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== RAGAS Framework (Industry Standard) ===")
print(
    """
1. Faithfulness: Are claims in the answer grounded in retrieved context?
   - Low faithfulness = model is hallucinating beyond the documents
   - Fix: better retrieval, stricter prompting, Corrective RAG

2. Answer Relevance: Does the answer actually address the question?
   - Low relevance = model is regurgitating context without answering
   - Fix: better question-answer alignment in the prompt

3. Context Precision: Is the retrieved context relevant to the question?
   - Low precision = retriever is pulling irrelevant documents
   - Fix: better embeddings, re-ranking, hybrid retrieval

4. Context Recall: Does the retrieved context cover all needed info?
   - Low recall = important documents are being missed
   - Fix: more documents, better chunking, parent-document retrieval

Your RAG system is only as good as its weakest metric.
High relevance + low faithfulness = confident hallucination (dangerous!)
"""
)

print("\n✓ Exercise 4 complete — RAGResearchAgent with retrieval evaluation")
