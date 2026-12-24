# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT09 — Exercise 3: GRPO and Group Relative Policy Optimization
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Understand GRPO (the algorithm behind DeepSeek-R1) —
#   implement group-relative advantage estimation, verifiable reward
#   functions, and the clipped GRPO update. Compare its baseline with
#   the one PPO uses.
#
# TASKS:
#   1. Implement GRPO objective (group-relative advantages)
#   2. Implement verifiable reward function for SG regulatory Q&A
#   3. Implement clipped GRPO update
#   4. Compare the GRPO and PPO baselines on made-up rewards
#   5. Set up AlignmentPipeline(method="grpo") with your reward function
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

import numpy as np
import polars as pl

from kaizen_agents import Delegate

from kailash_align import (
    AlignmentConfig,
    AlignmentPipeline,
    AdapterRegistry,
    GRPOConfig,
)
from kailash_align.config import LoRAConfig
from kailash_align.registry import AdapterSignature
from kailash_align.rewards import reward_registry

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

base_model = os.environ.get("SFT_BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
llm_model = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))

# ── Data Loading ─────────────────────────────────────────────────────

loader = ASCENTDataLoader()
regulations = loader.load("ascent09", "sg_regulations.parquet")

print(f"=== SG Regulations Dataset ===")
print(f"Shape: {regulations.shape}")
print(f"Columns: {regulations.columns}")
print(regulations.head(3))


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Implement GRPO objective (group-relative advantages)
# ══════════════════════════════════════════════════════════════════════
# GRPO generates G completions per prompt, uses group statistics as baseline.
# A_i = (r_i - mean(r_group)) / std(r_group) — no value network needed.

rng = np.random.default_rng(42)


def compute_grpo_advantages(
    rewards: np.ndarray,
    group_size: int,
) -> np.ndarray:
    """Compute group-relative advantages for GRPO.

    Args:
        rewards: (n_prompts * group_size,) flat array
        group_size: completions per prompt (G)

    Returns:
        advantages: (n_prompts * group_size,) normalized
    """
    n_total = len(rewards)
    n_prompts = n_total // group_size

    # TODO: Reshape to (n_prompts, group_size), compute per-group mean/std,
    #   normalize: (grouped - means) / max(stds, 1e-8), flatten
    ____
    ____
    ____
    ____
    return ____


# TODO: Make up rewards for 20 prompts x 8 completions.
#   n_total = the number of completions in all.
#   prompt_difficulty = n_prompts values from rng.uniform(0.2, 0.8, n_prompts):
#   the average reward of each prompt (some prompts are easier than others).
n_prompts = 20
group_size = 8
n_total = ____
prompt_difficulty = ____
raw_rewards = np.zeros(n_total)
for i in range(n_prompts):
    # TODO: fill raw_rewards[i * group_size : (i + 1) * group_size] with
    #   rng.normal(prompt_difficulty[i], 0.2, group_size)
    ____

# TODO: call compute_grpo_advantages
advantages = ____

print(f"\n=== GRPO Advantages ===")
print(f"  Prompts: {n_prompts}, Group size: {group_size}")
print(f"  Raw rewards: mean={raw_rewards.mean():.3f}, std={raw_rewards.std():.3f}")
print(f"  Advantages: mean={advantages.mean():.6f}, std={advantages.std():.3f}")

# TODO: Reshape advantages to (n_prompts, group_size); each row should average 0
grouped_adv = ____
print(f"  Per-group max|mean|={np.max(np.abs(grouped_adv.mean(axis=1))):.2e}")

print(f"\n  Example group (prompt 0):")
print(f"    Rewards:    {raw_rewards[:group_size].round(3)}")
print(f"    Advantages: {advantages[:group_size].round(3)}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Implement verifiable reward function for SG regulatory Q&A
# ══════════════════════════════════════════════════════════════════════
# Verifiable rewards: programmatically computable, no learned reward model.

reg_ids = regulations.select("regulation_id").to_series().to_list()

# TODO: Write a list of 5 or 6 keywords for each category. For example, financial
#   can include "MAS", "capital" and "liquidity"; data_protection can include
#   "PDPA", "consent", "personal data", "breach" and "notification".
regulatory_keywords = {
    "general": ____,
    "financial": ____,
    "data_protection": ____,
    "employment": ____,
}


def regulatory_reward(
    completion: str,
    prompt: str,
    regulation_ids: list[str],
    keywords: dict[str, list[str]],
) -> dict:
    """Verifiable reward: citation + format + keywords + length (each 0-1)."""
    scores = {}

    # TODO: Citation — count reg IDs found in completion, min(hits/2, 1.0)
    ____
    scores["citation"] = ____

    # TODO: Format: count how many of these occur in completion.lower():
    #   ":", "\n-", "\n1.", "\n2.", "section", "article"; score = min(hits/3, 1.0)
    ____
    scores["format"] = ____

    # TODO: Keywords: put all keyword lists into one, count the keywords found
    #   (compare in lower case), min(hits/5, 1.0)
    ____
    scores["keywords"] = ____

    # TODO: Length: words / 50 below 50 words; 1.0 from 50 to 500 words; above that
    #   1.0 - (words - 500) / 500, but not below 0.0
    ____
    scores["length"] = ____

    scores["total"] = sum(scores.values())
    scores["max_possible"] = 4.0
    return scores


# The regulations in this dataset are practice texts with made-up IDs. A citation
# counts only if it is one of these IDs, because that is what code can check.
pdpc_ids = [reg_id for reg_id in reg_ids if reg_id.startswith("PDPC")]

# TODO: Write a good completion: several sentences about the PDPA with a numbered
#   list ("\n1. ..."), at least 5 of your keywords, and two real IDs from
#   pdpc_ids, put in with an f-string: {pdpc_ids[0]}. Then write a poor
#   completion: one vague sentence with no ID.
good_completion = ____
poor_completion = ____
sample_prompt = "What are the key data protection requirements in Singapore?"

# TODO: call regulatory_reward(completion, sample_prompt, reg_ids,
#   regulatory_keywords) for each completion
good_scores = ____
poor_scores = ____

print(f"\n=== Verifiable Reward Function ===")
print(f"  Good: {good_scores['total']:.2f}/{good_scores['max_possible']:.0f}")
print(f"  Poor: {poor_scores['total']:.2f}/{poor_scores['max_possible']:.0f}")
print(f"  Gap: {good_scores['total'] - poor_scores['total']:.2f}")
print(f"  The reward checks form, not truth: a wrong answer that has the right IDs,")
print(f"  keywords and layout would score just as well.")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Implement clipped GRPO update
# ══════════════════════════════════════════════════════════════════════
# L^CLIP = min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)
# r_t = pi_theta(y|x) / pi_old(y|x) is the importance ratio.


def grpo_clipped_loss(
    log_probs_new: np.ndarray,
    log_probs_old: np.ndarray,
    advantages: np.ndarray,
    clip_epsilon: float = 0.2,
    kl_coef: float = 0.001,
    log_probs_ref: np.ndarray | None = None,
) -> dict:
    """Clipped GRPO objective with optional KL penalty."""
    # TODO: ratio = exp(log_new - log_old)
    ratio = ____
    # TODO: surr1 = ratio * advantages
    surr1 = ____
    # TODO: clipped_ratio = clip(ratio, 1-eps, 1+eps); surr2 = clipped * advantages
    clipped_ratio = ____
    surr2 = ____
    # TODO: policy_loss = -mean(min(surr1, surr2))
    policy_loss = ____

    # TODO: kl_div = mean(log_new - log_ref) if log_probs_ref is given, else 0.0
    kl_div = ____

    # TODO: total_loss = policy_loss + kl_coef * kl_div
    total_loss = ____
    # TODO: the share of ratios further than clip_epsilon from 1.0
    clip_fraction = ____

    # TODO: Return a dict of floats with the keys total_loss, policy_loss,
    #   kl_penalty (kl_coef * kl_div), kl_divergence (kl_div), clip_fraction,
    #   mean_ratio and mean_advantage
    return ____


# TODO: Make up one GRPO update.
#   log_probs_old = n_total values from rng.normal(-3.0, 0.5, n_total)
#   log_probs_ref = a copy of log_probs_old
#   log_probs_new = log_probs_old + advantages * 0.1
#   grpo_result = grpo_clipped_loss(...) with these, clip_epsilon=0.2,
#   kl_coef=0.001 and log_probs_ref=log_probs_ref
log_probs_old = ____
log_probs_ref = ____
log_probs_new = ____

grpo_result = ____

print(f"\n=== Clipped GRPO Update ===")
for key, val in grpo_result.items():
    print(f"  {key}: {val:.6f}")

# TODO: call grpo_clipped_loss again with clip_epsilon=eps
print(f"\n  Effect of clip_epsilon:")
for eps in [0.05, 0.1, 0.2, 0.3, 0.5]:
    result = ____
    print(
        f"    eps={eps:.2f} -> loss={result['total_loss']:.6f}, clip={result['clip_fraction']:.4f}"
    )


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Compare the GRPO and PPO baselines on made-up rewards
# ══════════════════════════════════════════════════════════════════════
# This simulation trains nothing. It draws random rewards and compares two ways to
# turn them into advantages: GRPO compares each completion with its own group;
# our stand-in for PPO compares it with one noisy guess for the whole batch.


def simulate_training_comparison(
    n_steps: int = 50,
    n_prompts_per_step: int = 10,
    group_size: int = 8,
) -> dict:
    """Compute the GRPO-style and PPO-style loss on the same random rewards."""
    grpo_losses, ppo_losses = [], []

    for step in range(n_steps):
        # TODO: the number of completions in one step
        n = ____
        # TODO: rewards that rise step by step, kept between 0 and 1:
        #   rng.normal(0.3 + step / n_steps * 0.5, 0.3, n).clip(0, 1)
        rewards = ____

        # TODO: GRPO. grpo_adv = compute_grpo_advantages(rewards, group_size);
        #   grpo_log_old = rng.normal(-3, 0.3, n);
        #   grpo_log_new = grpo_log_old + grpo_adv * 0.05;
        #   grpo_res = grpo_clipped_loss(new, old, advantages)
        grpo_adv = ____
        grpo_log_old = ____
        grpo_log_new = ____
        grpo_res = ____

        # TODO: PPO. value_baseline = rewards.mean() + rng.normal(0, 0.1);
        #   ppo_adv = rewards - value_baseline; then normalise ppo_adv over the
        #   whole batch (subtract its mean, divide by its std + 1e-8);
        #   the last three lines are as for GRPO
        value_baseline = ____
        ppo_adv = ____
        ppo_adv = ____
        ppo_log_old = ____
        ppo_log_new = ____
        ppo_res = ____

        # TODO: append the "total_loss" of each result
        grpo_losses.append(____)
        ppo_losses.append(____)

    return {"grpo_losses": grpo_losses, "ppo_losses": ppo_losses}


comparison = simulate_training_comparison()

# TODO: np.mean and np.var of the last 10 values of each list
grpo_final = ____
ppo_final = ____
grpo_var = ____
ppo_var = ____

print(f"\n=== GRPO vs PPO Comparison ===")
print(f"  GRPO final loss: {grpo_final:.6f} (var={grpo_var:.6f})")
print(f"  PPO  final loss: {ppo_final:.6f} (var={ppo_var:.6f})")
print(
    f"\n  The two losses are close, because both start from the same rewards and both"
)
print(f"  scale them to mean 0 and spread 1. This does not show which method trains")
print(f"  a better model.")
print(f"\n  GRPO: no value network to train, but several completions for each prompt")
print(f"  PPO:  one completion per prompt can do, but it trains a value network too")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Set up AlignmentPipeline(method="grpo") with your reward function
# ══════════════════════════════════════════════════════════════════════

registry = AdapterRegistry()


# GRPO scores completions with functions from a reward registry. We add ours under
# the name "sg_regulatory", so that the configuration below can refer to it.
@reward_registry.register("sg_regulatory")
def sg_regulatory(completions, prompts, **kwargs):
    """Score each completion with the reward function from Task 2."""
    return [
        regulatory_reward(c, p, reg_ids, regulatory_keywords)["total"]
        for c, p in zip(completions, prompts)
    ]


# TODO: AlignmentConfig with method="grpo", base_model_id=base_model,
#   GRPOConfig(num_generations=4, temperature=0.7, kl_coef=0.001,
#     max_completion_length=512, per_device_train_batch_size=2,
#     gradient_accumulation_steps=4, learning_rate=1e-5),
#   LoRAConfig(rank=16, alpha=32, dropout=0.05, target_modules=("q_proj","v_proj")),
#   reward_funcs=["sg_regulatory"], experiment_dir="./grpo_output"
grpo_config = AlignmentConfig(
    method=____,
    base_model_id=____,
    grpo=GRPOConfig(____),
    lora=LoRAConfig(____),
    reward_funcs=____,
    experiment_dir=____,
)

# TODO: AlignmentPipeline(grpo_config, adapter_registry=registry)
pipeline = ____

print(f"\n=== AlignmentPipeline (GRPO) ===")
print(f"  Method: {grpo_config.method}")
print(f"  Generations/prompt: {grpo_config.grpo.num_generations}")
print(f"  Temperature: {grpo_config.grpo.temperature}")
print(f"  Reward functions: {grpo_config.reward_funcs}")

print(f"\nThe training call. It does not run with the installed versions, because")
print(f"kailash-align 0.3.1 passes settings that trl 1.0.0 no longer accepts:")
print(f"  result = await pipeline.train(dataset=prompts, adapter_name='sg_grpo_v1')")
print(f"DeepSeek-R1 used GRPO with checkable rewards, such as correct maths answers.")

print("\n=== Exercise 3 complete ===")
