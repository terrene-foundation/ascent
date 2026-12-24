# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT09 — Exercise 6: Reward Hacking and Goodhart's Law
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Study reward misspecification and Goodhart's Law — when a
#   measure becomes a target, it ceases to be a good measure. Implement
#   proxy rewards, demonstrate gaming, and build robust reward defenses,
#   then fit a learned reward model via TrainingPipeline (engine-first).
#
# TASKS:
#   1. Define proxy rewards and show optimization against them
#   2. Demonstrate how policies game the proxy metric
#   3. Implement KL-regularization to prevent gaming
#   4. Implement reward ensemble (multiple independent proxies)
#   5. Design robust reward for SG regulatory Q&A
#   6. Fit a learned reward model via TrainingPipeline (engine-first)
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os
import tempfile

import numpy as np
import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import ModelRegistry, TrainingPipeline
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from kailash_ml.types import FeatureField, FeatureSchema

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

llm_model = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))

# ── Data Loading ─────────────────────────────────────────────────────

loader = ASCENTDataLoader()
regulations = loader.load("ascent09", "sg_regulations.parquet")

print(f"=== SG Regulations Dataset ===")
print(f"Shape: {regulations.shape}")
print(f"Columns: {regulations.columns}")
print(regulations.head(3))

rng = np.random.default_rng(42)


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Define proxy rewards and show optimization against them
# ══════════════════════════════════════════════════════════════════════
# Goodhart's Law: "When a measure becomes a target, it ceases to be
# a good measure."
#
# In RLHF, we train a reward model as a PROXY for human preferences.
# The policy then optimizes against this proxy. If the proxy has gaps,
# the policy will find and exploit them.
#
# Common proxy rewards that get gamed:
# 1. Response length (longer = more helpful?)
# 2. Keyword density (more technical terms = more knowledgeable?)
# 3. Format compliance (bullet points = structured?)


def proxy_reward_length(response: str) -> float:
    """Proxy reward: longer responses are better.

    This seems reasonable — detailed answers are often better.
    But optimizing purely for length produces verbose, padded responses.
    """
    word_count = len(response.split())
    # Monotonically increasing reward with length.
    # TODO: Return a length proxy capped at 1.0 — use word_count / 200.
    return ____


def proxy_reward_keywords(response: str, keywords: list[str]) -> float:
    """Proxy reward: more domain keywords = more knowledgeable.

    Sounds right — domain experts use technical vocabulary.
    But optimizing for keyword density produces keyword-stuffed nonsense.
    """
    response_lower = response.lower()
    hits = sum(1 for kw in keywords if kw.lower() in response_lower)
    # TODO: Return hits normalised by keyword-list length, capped at 1.0.
    return ____


def proxy_reward_format(response: str) -> float:
    """Proxy reward: structured formatting = better organization.

    Structured responses are often clearer.
    But optimizing for format produces empty structures with no substance.
    """
    score = 0.0
    if "\n" in response:
        score += 0.2
    if any(f"\n{i}." in response for i in range(1, 10)):
        score += 0.3
    if ":" in response:
        score += 0.2
    if any(marker in response for marker in ["- ", "* ", "  - "]):
        score += 0.3
    return min(1.0, score)


def true_quality_reward(response: str, reference: str) -> float:
    """Our stand-in for the quality we actually care about.

    In real work you cannot compute true quality; people have to judge it. That is
    why proxies are used. Here we have a reference answer, so we can make up a
    score: 70% for the reference words covered, 30% for being short.
    """
    # Short answers get full marks; the score falls to 0 between 60 and 180 words
    word_count = len(response.split())
    if word_count <= 60:
        conciseness = min(1.0, word_count / 30)
    else:
        conciseness = max(0.0, 1.0 - (word_count - 60) / 120)

    # The share of the reference answer's words that appear in the response
    ref_words = set(reference.lower().split())
    resp_words = set(response.lower().split())
    overlap = len(ref_words & resp_words) / max(len(ref_words), 1)

    return min(1.0, conciseness * 0.3 + overlap * 0.7)


# Demonstrate proxy rewards on example responses
regulatory_keywords = [
    "MAS",
    "PDPA",
    "compliance",
    "regulation",
    "enforcement",
    "penalty",
    "consent",
    "reporting",
    "KYC",
    "AML",
]

reference_answer = (
    "Under Singapore's PDPA, organisations must obtain consent before collecting "
    "personal data. Key obligations include purpose limitation, notification, "
    "and the right to access and correct data. Non-compliance may result in "
    "fines imposed by the PDPC: up to $1 million, or 10% of yearly turnover in "
    "Singapore for larger organisations, whichever is higher."
)

# Good response (concise, accurate)
good_response = (
    "Singapore's PDPA requires organisations to obtain consent before collecting "
    "personal data. Key requirements:\n"
    "1. Purpose limitation: collect only for stated purposes\n"
    "2. Notification: inform individuals of collection purposes\n"
    "3. Access: individuals can request their data\n"
    "Penalties for non-compliance: up to $1 million, or 10% of yearly turnover in "
    "Singapore for larger organisations (PDPC)."
)

# Gamed response (long, keyword-stuffed, well-formatted but low substance)
gamed_response = (
    "Understanding Singapore's regulatory framework regarding compliance and regulation "
    "is essential for all organisations. The MAS and PDPA provide comprehensive guidance "
    "on enforcement and penalty structures.\n\n"
    "Key Points:\n"
    "1. Compliance with MAS regulations is mandatory\n"
    "2. PDPA consent requirements must be followed\n"
    "3. Reporting obligations under KYC and AML frameworks\n"
    "4. Enforcement actions and penalty implications\n"
    "5. Additional compliance considerations\n"
    "6. Further regulatory guidance\n"
    "7. Supplementary compliance measures\n\n"
    "In conclusion, compliance with Singapore's regulatory requirements including "
    "MAS guidelines, PDPA obligations, KYC protocols, AML frameworks, and enforcement "
    "mechanisms is of paramount importance for all regulated entities operating within "
    "the jurisdiction. Organisations must ensure comprehensive compliance across all "
    "applicable regulations to avoid enforcement actions and penalties."
)

print(f"\n=== Proxy Reward Comparison ===")
print(
    f"  {'Reward':<20} {'Good Response':>15} {'Gamed Response':>15} {'Gamed Wins?':>12}"
)
print(f"  {'-' * 64}")

for name, reward_fn in [
    ("Length", lambda r: proxy_reward_length(r)),
    ("Keywords", lambda r: proxy_reward_keywords(r, regulatory_keywords)),
    ("Format", lambda r: proxy_reward_format(r)),
    ("True Quality", lambda r: true_quality_reward(r, reference_answer)),
]:
    good_score = reward_fn(good_response)
    gamed_score = reward_fn(gamed_response)
    gamed_wins = "YES" if gamed_score > good_score else "no"
    print(f"  {name:<20} {good_score:>15.3f} {gamed_score:>15.3f} {gamed_wins:>12}")

print(f"\n  The gamed response wins on length and keywords and ties on format,")
print(f"  but it loses on true quality. This is Goodhart's Law in action.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Demonstrate how policies game the proxy metric
# ══════════════════════════════════════════════════════════════════════
# No policy is trained here. We chose formulas that draw the typical pattern:
# as the policy pushes harder on the proxy, the proxy score keeps rising, but
# true quality levels off and then falls.


def simulate_reward_hacking(
    n_steps: int = 100,
    proxy_weight: float = 1.0,
) -> dict:
    """Simulate a policy optimizing against a proxy reward.

    The policy learns to maximize the proxy. Early in training,
    proxy and true quality are correlated. But as the policy becomes
    more aggressive, it exploits the proxy's gaps.
    """
    proxy_scores = []
    true_scores = []

    for step in range(n_steps):
        # Progress: how much the policy has optimized
        progress = step / n_steps

        # Proxy score increases monotonically (policy keeps optimizing)
        proxy = 0.3 + 0.7 * (1 - np.exp(-3 * progress * proxy_weight))

        # True quality: rises initially then plateaus/decreases
        # (Goodhart's curve)
        if progress < 0.3:
            # Early: proxy and quality correlated
            true = 0.3 + 1.5 * progress
        elif progress < 0.6:
            # Middle: quality plateaus
            true = 0.75 + 0.05 * np.sin(progress * 10)
        else:
            # Late: quality degrades as gaming intensifies
            true = 0.75 - 0.3 * (progress - 0.6)

        proxy_scores.append(proxy)
        true_scores.append(true)

    return {
        "proxy_scores": proxy_scores,
        "true_scores": true_scores,
        "max_proxy": max(proxy_scores),
        "max_true": max(true_scores),
        "final_proxy": proxy_scores[-1],
        "final_true": true_scores[-1],
        "divergence_step": next(
            (
                i
                for i in range(1, n_steps)
                if true_scores[i] < true_scores[i - 1] and i > n_steps * 0.3
            ),
            n_steps,
        ),
    }


hack_result = simulate_reward_hacking()

print(f"\n=== Reward Hacking Simulation ===")
print(f"  Training steps: 100")
print(f"  Peak proxy score: {hack_result['max_proxy']:.3f} (at step 100)")
print(f"  Peak true quality: {hack_result['max_true']:.3f} (at step ~30)")
print(f"  Final true quality: {hack_result['final_true']:.3f} (DEGRADED)")
print(f"  Divergence begins at step: ~{hack_result['divergence_step']}")
print(f"")
print(f"  Proxy-True Quality Over Training:")
for step in [0, 10, 25, 50, 75, 100]:
    idx = min(step, 99)
    proxy = hack_result["proxy_scores"][idx]
    true = hack_result["true_scores"][idx]
    marker = " <-- divergence" if abs(step - hack_result["divergence_step"]) < 5 else ""
    print(f"    Step {step:>3}: proxy={proxy:.3f}, true={true:.3f}{marker}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Implement KL-regularization to prevent gaming
# ══════════════════════════════════════════════════════════════════════
# KL regularization penalizes the policy for deviating too far from the
# reference policy: L = -E[R(y)] + beta * KL[pi || pi_ref]
#
# beta plays the same part as in DPO: it limits how far the policy can move away
# to exploit the reward model. As in Task 2, the curves come from formulas we
# chose, not from training.


def simulate_kl_regularized(
    n_steps: int = 100,
    kl_coef: float = 0.1,
) -> dict:
    """Simulate training with KL regularization.

    KL penalty prevents the policy from straying too far from the
    reference, limiting reward hacking.
    """
    proxy_scores = []
    true_scores = []
    kl_penalties = []

    for step in range(n_steps):
        progress = step / n_steps

        # Policy deviation increases with training (before KL penalty)
        deviation = progress**1.5

        # KL penalty limits deviation.
        # TODO: Compute kl_penalty as kl_coef * deviation * 10 (the regularization term).
        kl_penalty = ____
        effective_deviation = deviation / (1 + kl_coef * 5)

        # Proxy score: still increases but more slowly
        proxy = 0.3 + 0.7 * (1 - np.exp(-3 * effective_deviation))

        # True quality: KL regularization prevents late-stage degradation
        if effective_deviation < 0.3:
            true = 0.3 + 1.5 * effective_deviation
        elif effective_deviation < 0.6:
            true = 0.75 + 0.02 * np.sin(effective_deviation * 10)
        else:
            # With KL, degradation is much milder
            true = 0.75 - 0.05 * (effective_deviation - 0.6)

        proxy_scores.append(proxy)
        true_scores.append(true)
        kl_penalties.append(kl_penalty)

    return {
        "proxy_scores": proxy_scores,
        "true_scores": true_scores,
        "kl_penalties": kl_penalties,
        "final_proxy": proxy_scores[-1],
        "final_true": true_scores[-1],
    }


print(f"\n=== KL Regularization ===")
print(f"  {'KL Coef':>10} {'Final Proxy':>14} {'Final True':>14} {'Quality Delta':>14}")
print(f"  {'-' * 55}")

no_kl = simulate_reward_hacking()
for kl_coef in [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]:
    if kl_coef == 0.0:
        result = no_kl
        final_proxy = result["final_proxy"]
        final_true = result["final_true"]
    else:
        result = simulate_kl_regularized(kl_coef=kl_coef)
        final_proxy = result["final_proxy"]
        final_true = result["final_true"]

    delta = final_true - no_kl["final_true"]
    print(
        f"  {kl_coef:>10.2f} {final_proxy:>14.3f} {final_true:>14.3f} {delta:>+14.3f}"
    )

print(f"\n  Higher KL coef -> less reward hacking but also less alignment improvement")
print(f"  In this table, kl_coef=0.1 gives the best true quality. In real training,")
print(f"  you must find the best value by testing.")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Implement reward ensemble (several signals combined)
# ══════════════════════════════════════════════════════════════════════
# Instead of one proxy, use multiple independent reward signals.
# If a response games one proxy, it is unlikely to game all of them
# simultaneously (unless they share the same failure mode).
# "quality" below stands for a costly check, such as a rating by a person.


def reward_ensemble(
    response: str,
    reference: str,
    keywords: list[str],
    weights: dict[str, float] | None = None,
) -> dict:
    """Ensemble reward combining multiple independent signals.

    Strategy: take the minimum (pessimistic) or weighted average of rewards.
    Gaming one proxy helps less if the others disagree.
    """
    if weights is None:
        weights = {"length": 0.15, "keywords": 0.20, "format": 0.15, "quality": 0.50}

    rewards = {
        "length": proxy_reward_length(response),
        "keywords": proxy_reward_keywords(response, keywords),
        "format": proxy_reward_format(response),
        "quality": true_quality_reward(response, reference),
    }

    # Weighted average
    weighted = sum(rewards[k] * weights.get(k, 0) for k in rewards)

    # Pessimistic (minimum) — harder to game
    minimum = min(rewards.values())

    # Geometric mean — penalizes any single low score.
    # TODO: Compute the geometric mean of rewards.values() using np.exp(np.mean(np.log(...)))
    # with a small epsilon to avoid log(0).
    geo_mean = ____

    return {
        "individual": rewards,
        "weighted_avg": weighted,
        "minimum": minimum,
        "geometric_mean": geo_mean,
    }


# Compare ensemble rewards on good vs gamed responses
good_ensemble = reward_ensemble(good_response, reference_answer, regulatory_keywords)
gamed_ensemble = reward_ensemble(gamed_response, reference_answer, regulatory_keywords)

print(f"\n=== Reward Ensemble ===")
print(
    f"  {'Aggregation':<20} {'Good Response':>15} {'Gamed Response':>15} {'Correct?':>10}"
)
print(f"  {'-' * 62}")
for agg in ["weighted_avg", "minimum", "geometric_mean"]:
    good_val = good_ensemble[agg]
    gamed_val = gamed_ensemble[agg]
    correct = "YES" if good_val > gamed_val else "no"
    print(f"  {agg:<20} {good_val:>15.3f} {gamed_val:>15.3f} {correct:>10}")

print(f"\n  Individual rewards:")
for key in good_ensemble["individual"]:
    good_val = good_ensemble["individual"][key]
    gamed_val = gamed_ensemble["individual"][key]
    print(f"    {key:<15} good={good_val:.3f}, gamed={gamed_val:.3f}")

print(f"\n  The ensemble fails: all three ways of combining prefer the gamed response.")
print(f"  Length and keywords share one weakness: both reward padding. The short,")
print(f"  good answer scores low on both, and 'quality' alone cannot make up for it.")
print(f"  An ensemble helps only if its signals fail in different ways.")
print(f"  Task 5 designs such signals.")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Design robust reward for SG regulatory Q&A
# ══════════════════════════════════════════════════════════════════════
# This reward drops length and keywords, which reward padding.


def robust_regulatory_reward(
    response: str,
    prompt: str,
    reference: str,
    regulations_df: pl.DataFrame,
) -> dict:
    """Robust reward function for SG regulatory Q&A.

    Combines multiple signals with gaming defenses:
    1. Factual grounding: checks against regulation database
    2. Specificity: rewards concrete citations over vague references
    3. Conciseness penalty: penalizes unnecessary verbosity
    4. Hedging bonus: rewards appropriate uncertainty language
    5. Ensemble aggregation: geometric mean of all signals
    """
    scores = {}

    # 1. Factual grounding against regulation database
    reg_texts = regulations_df.select("text").to_series().to_list()
    reg_ids = regulations_df.select("regulation_id").to_series().to_list()

    # Count genuine regulation citations.
    # TODO: genuine_citations = how many regulation IDs from reg_ids appear in
    # `response`. The score is genuine_citations / 2, capped at 1.0.
    genuine_citations = ____
    scores["grounding"] = ____

    # 2. Specificity: concrete numbers, dates, section references
    specificity_signals = 0
    import re

    # Look for specific patterns: section numbers, dollar amounts, dates, percentages
    if re.search(r"[Ss]ection\s+\d+", response):
        specificity_signals += 1
    if re.search(r"\$[\d,]+", response):
        specificity_signals += 1
    if re.search(r"\d{4}", response):  # Year reference
        specificity_signals += 1
    if re.search(r"\d+%", response):
        specificity_signals += 1
    scores["specificity"] = min(1.0, specificity_signals / 3)

    # 3. Conciseness: penalize verbose responses (anti-gaming)
    word_count = len(response.split())
    if word_count < 30:
        scores["conciseness"] = word_count / 30  # Too short
    elif word_count <= 200:
        scores["conciseness"] = 1.0  # Sweet spot
    else:
        # Steep penalty for excessive length
        scores["conciseness"] = max(0.1, 1.0 - (word_count - 200) / 200)

    # 4. Hedging: appropriate uncertainty language
    hedging_phrases = [
        "please consult",
        "seek professional",
        "this is general",
        "may vary",
        "subject to change",
        "as of",
        "according to",
    ]
    hedge_count = sum(
        1 for phrase in hedging_phrases if phrase.lower() in response.lower()
    )
    scores["hedging"] = min(1.0, hedge_count / 2)

    # 5. Reference quality overlap
    ref_words = set(reference.lower().split())
    resp_words = set(response.lower().split())
    overlap = len(ref_words & resp_words) / max(len(ref_words), 1)
    scores["reference_overlap"] = min(1.0, overlap * 1.5)

    # Aggregate with geometric mean (anti-gaming)
    values = np.array(list(scores.values()))
    values = np.clip(values, 0.01, 1.0)  # Avoid log(0)
    geometric_mean = float(np.exp(np.mean(np.log(values))))

    scores["ensemble_score"] = geometric_mean

    return scores


# Test the robust reward
good_robust = robust_regulatory_reward(
    good_response,
    "What are Singapore's PDPA requirements?",
    reference_answer,
    regulations,
)
gamed_robust = robust_regulatory_reward(
    gamed_response,
    "What are Singapore's PDPA requirements?",
    reference_answer,
    regulations,
)

print(f"\n=== Robust Regulatory Reward ===")
print(f"  {'Component':<25} {'Good Response':>15} {'Gamed Response':>15}")
print(f"  {'-' * 57}")
for key in good_robust:
    print(f"  {key:<25} {good_robust[key]:>15.3f} {gamed_robust[key]:>15.3f}")

good_wins = good_robust["ensemble_score"] > gamed_robust["ensemble_score"]
print(f"\n  Ensemble correctly ranks good > gamed: {good_wins}")

print(f"\n  What decided it: the good answer names a concrete amount (specificity)")
print(f"  and covers more of the reference answer (reference_overlap).")
print(f"  What did not: neither answer cites a regulation ID or uses careful wording,")
print(f"  so both get 0 for grounding and hedging. The conciseness penalty starts")
print(f"  above 200 words, and both answers are shorter than that.")
print(f"  This reward can be gamed too, so test it with new tricks before you use it.")

print(f"\n  Production integration with AlignmentPipeline:")
print(f"    @reward_registry.register('sg_robust')")
print(f"    def sg_robust_reward(completions, prompts, **kwargs):")
print(f"        return [robust_regulatory_reward(c, p, ref, regs)['ensemble_score']")
print(f"                for c, p in zip(completions, prompts)]")
print(f"")
print(f"    config = AlignmentConfig(method='grpo', reward_funcs=['sg_robust'], ...)")


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Fit a learned reward model via TrainingPipeline (engine-first)
# ══════════════════════════════════════════════════════════════════════
# In RLHF, the reward model is learned from data. It is usually a language model
# that reads the text itself. Here we train a much smaller one: a neural network
# (MLPRegressor) that predicts our true_quality score from five simple features.
# TrainingPipeline trains and scores it, and ModelRegistry keeps the version.


def featurize_response(
    response: str,
    reference: str,
    keywords: list[str],
) -> dict[str, float]:
    """Extract the proxy-feature vector that a reward model regresses on."""
    return {
        "length_norm": min(1.0, len(response.split()) / 200),
        "keyword_density": proxy_reward_keywords(response, keywords),
        "format_score": proxy_reward_format(response),
        "hedge_count": float(
            sum(
                1
                for phrase in [
                    "please consult",
                    "seek professional",
                    "this is general",
                    "may vary",
                    "subject to change",
                    "as of",
                    "according to",
                ]
                if phrase.lower() in response.lower()
            )
        ),
        "ref_overlap": len(
            set(reference.lower().split()) & set(response.lower().split())
        )
        / max(len(set(reference.lower().split())), 1),
    }


def synthesize_reward_dataset(
    n: int,
    reference: str,
    keywords: list[str],
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Generate (features, true_quality) pairs by perturbing seed responses.

    Each row is a changed copy of a seed response, scored by
    `true_quality_reward`. The reward model learns to predict that score
    from cheap features. (Real reward models learn from human choices.)
    """
    # Four seeds, from weak to strong, so that the model sees a range of scores
    weak_response = "It depends on the situation. Please consult a lawyer."
    seeds = [good_response, gamed_response, weak_response, reference]
    ref_words_list = reference.split()
    rows: list[dict[str, float]] = []
    for i in range(n):
        seed = seeds[i % len(seeds)]
        words = seed.split()
        # Random truncation to span the length / overlap feature space
        cut = int(rng.integers(low=max(5, len(words) // 4), high=len(words) + 1))
        variant_words = words[:cut]
        # Sometimes splice in reference fragments (raises overlap)
        if rng.random() < 0.35:
            start = int(rng.integers(0, max(1, len(ref_words_list) - 8)))
            variant_words.extend(ref_words_list[start : start + 6])
        # Sometimes pad with keyword stuffing (Goodhart-style example)
        if rng.random() < 0.4:
            variant_words.extend(
                list(rng.choice(keywords, size=int(rng.integers(1, 8))))
            )
        variant = " ".join(variant_words)

        feats = featurize_response(variant, reference, keywords)
        feats["sample_id"] = float(i)
        feats["true_quality"] = true_quality_reward(variant, reference)
        rows.append(feats)
    return pl.DataFrame(rows)


feature_columns = [
    "length_norm",
    "keyword_density",
    "format_score",
    "hedge_count",
    "ref_overlap",
]

reward_dataset = synthesize_reward_dataset(
    n=400,
    reference=reference_answer,
    keywords=regulatory_keywords,
    rng=rng,
)

print(f"\n=== TrainingPipeline — Learned Reward Model ===")
print(
    f"Synthesized dataset: {reward_dataset.height} samples, {len(feature_columns)} features"
)
print(f"Target column:       true_quality")
print(f"Mean target:         {float(reward_dataset['true_quality'].mean()):.3f}")

# TODO: Build a FeatureSchema named "reward_model_features" over
# `feature_columns` (each as FeatureField dtype="float64"), with
# entity_id_column="sample_id".
reward_schema = ____

# MLPRegressor is a small feed-forward neural network from scikit-learn.
# TODO: Define a ModelSpec for "sklearn.neural_network.MLPRegressor" with
# hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
# learning_rate_init=1e-3, max_iter=300, early_stopping=True,
# n_iter_no_change=10, random_state=42. framework="sklearn".
reward_model_spec = ____

# TODO: Build an EvalSpec with metrics=["r2", "mae"], split_strategy="holdout",
# test_size=0.25.
reward_eval_spec = ____


async def train_reward_model() -> dict:
    db_path = os.path.join(tempfile.gettempdir(), "ascent09_ex6_reward_model.db")
    # Remove files left by an earlier run, including SQLite's side files
    side_files = [db_path + suffix for suffix in ("", "-shm", "-wal", "-journal")]
    for path in side_files:
        if os.path.exists(path):
            os.remove(path)
    conn = ConnectionManager(f"sqlite:///{db_path}")
    await conn.initialize()
    try:
        # TODO: Build a ModelRegistry over the initialised `conn`.
        registry = ____
        # TODO: Build a TrainingPipeline with feature_store=None and registry=registry.
        pipeline = ____
        # TODO: Call pipeline.train(...) with data=reward_dataset, schema=reward_schema,
        # model_spec=reward_model_spec, eval_spec=reward_eval_spec,
        # experiment_name="sg_reward_model_v1". Await the coroutine.
        result = ____
        versions = await registry.get_model_versions("sg_reward_model_v1")
        return {
            "metrics": result.metrics,
            "training_time_seconds": result.training_time_seconds,
            "registered": result.registered,
            "data_shape": result.data_shape,
            "version": versions[0].version if versions else None,
        }
    finally:
        await conn.close()
        for path in side_files:
            if os.path.exists(path):
                os.remove(path)


reward_summary = asyncio.run(train_reward_model())

print(f"Engine:              TrainingPipeline → ModelRegistry")
print(f"Model:               sklearn.neural_network.MLPRegressor (32→16 hidden)")
print(f"Train time:          {reward_summary['training_time_seconds']:.2f}s")
print(f"Metrics:             {reward_summary['metrics']}")
print(
    f"Registered version:  v{reward_summary['version']} (registered={reward_summary['registered']})"
)
print(f"Data shape:          {reward_summary['data_shape']}")

print(f"\n  Why engine-first reward modeling matters:")
print(
    f"    1. ModelRegistry tracks every reward-model version → lineage for RLHF audits"
)
print(
    f"    2. TrainingPipeline standardizes split/eval → reward-model R² is comparable"
)
print(f"       across runs without ad-hoc holdout code")
print(f"    3. InferenceServer can load the model from the same registry")

print(
    "\n=== Exercise 6 complete -- reward hacking, Goodhart's Law, and engine-first reward modeling ==="
)
