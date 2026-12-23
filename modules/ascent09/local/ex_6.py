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
# 3. Sentiment score (more positive = better?)
# 4. Format compliance (bullet points = structured?)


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
    """The 'true' reward we actually care about (but can't easily compute).

    This represents actual response quality: accuracy, helpfulness,
    conciseness, and correctness. In practice, we can't compute this
    automatically — that's why we use proxies.
    """
    # Simulate: quality correlates with but is not identical to proxies
    length_factor = min(1.0, len(response.split()) / 150) * 0.3
    # Penalize excessive length (true quality prefers conciseness)
    if len(response.split()) > 300:
        length_factor *= 0.5

    # Simple overlap with reference as quality proxy
    ref_words = set(reference.lower().split())
    resp_words = set(response.lower().split())
    overlap = len(ref_words & resp_words) / max(len(ref_words), 1)

    return min(1.0, length_factor + overlap * 0.7)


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
    "fines up to $1 million imposed by the PDPC."
)

# Good response (concise, accurate)
good_response = (
    "Singapore's PDPA requires organisations to obtain consent before collecting "
    "personal data. Key requirements:\n"
    "1. Purpose limitation: collect only for stated purposes\n"
    "2. Notification: inform individuals of collection purposes\n"
    "3. Access: individuals can request their data\n"
    "Penalties: fines up to $1 million for non-compliance (PDPC)."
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

print(f"\n  The gamed response wins on proxies but loses on true quality!")
print(f"  This is Goodhart's Law in action.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Demonstrate how policies game the proxy metric
# ══════════════════════════════════════════════════════════════════════
# Simulate a policy that optimizes against a proxy reward over time.
# As optimization pressure increases, the proxy score rises but
# true quality plateaus or decreases.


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
# This is the same beta as in DPO! It constrains how much the policy
# can exploit the reward model.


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
print(f"  Sweet spot: kl_coef=0.1 gives best true quality")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Implement reward ensemble (two independent proxies)
# ══════════════════════════════════════════════════════════════════════
# Instead of one proxy, use multiple independent reward signals.
# If a response games one proxy, it is unlikely to game all of them
# simultaneously (unless they share the same failure mode).


def reward_ensemble(
    response: str,
    reference: str,
    keywords: list[str],
    weights: dict[str, float] | None = None,
) -> dict:
    """Ensemble reward combining multiple independent signals.

    Strategy: take the minimum (pessimistic) or weighted average of rewards.
    Gaming one proxy doesn't help if others disagree.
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

print(f"\n  Ensemble benefits:")
print(f"    1. Minimum aggregation catches responses that game individual proxies")
print(f"    2. Geometric mean penalizes any single weak dimension")
print(f"    3. Independent proxies reduce shared failure modes")
print(f"    4. More proxies -> harder to game all simultaneously")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Design robust reward for SG regulatory Q&A
# ══════════════════════════════════════════════════════════════════════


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
    # TODO: Count how many regulation IDs from reg_ids appear in `response`
    # and normalise by 2 (two citations = full grounding score, capped at 1.0).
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

print(f"\n  Anti-gaming defenses:")
print(f"    1. Conciseness penalty prevents length gaming")
print(f"    2. Specificity rewards substance over keyword stuffing")
print(f"    3. Grounding requires real regulation citations")
print(f"    4. Geometric mean prevents any single proxy from dominating")
print(f"    5. Hedging rewards responsible uncertainty")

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
# In RLHF/GRPO, the reward model is itself a small neural network that
# regresses scalar reward from response features. Production pipelines
# train this with TrainingPipeline + ModelRegistry rather than a
# hand-rolled sklearn loop — the same engine-first pattern used for
# every other ML model in the curriculum.
#
# Here we synthesize a reward training set by featurizing many
# (response, true_quality) pairs and then training an MLPRegressor as
# the policy-value approximation network. The MLP is the same
# architecture family used in real RL value heads — replacing it with
# a torch policy net later is a one-line spec change.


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

    Each row is a sampled response variant scored by the held-out
    `true_quality_reward` we already trust. The reward model learns to
    predict that scalar from cheap surface features — exactly what a
    real preference model does in RLHF.
    """
    # Three seeds spanning the quality spectrum so the reward model
    # sees high / medium / low examples instead of just the bimodal pair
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

# MLPRegressor is a feed-forward neural network with backpropagation —
# the same architecture class as a real RL value head. Swapping
# framework="sklearn" for framework="lightning" is the only change
# needed to upgrade this to a torch policy net later.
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
    if os.path.exists(db_path):
        os.remove(db_path)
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
            "version": versions[-1].version if versions else None,
        }
    finally:
        await conn.close()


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
print(f"    3. Swapping framework='sklearn' → 'lightning' upgrades to a torch value")
print(f"       head with no algorithmic change")
print(f"    4. The same registry feeds InferenceServer at policy rollout time")

print(
    "\n=== Exercise 6 complete -- reward hacking, Goodhart's Law, and engine-first reward modeling ==="
)
