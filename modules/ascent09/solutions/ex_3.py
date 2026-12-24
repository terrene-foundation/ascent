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
# GRPO (Group Relative Policy Optimization) is the algorithm behind
# DeepSeek-R1. Key insight: instead of a learned value baseline (like PPO),
# GRPO generates G completions per prompt and uses group statistics
# as the baseline.
#
# For each prompt x, generate G completions {y_1, ..., y_G}.
# Score each with reward function: r_i = R(y_i, x)
# Compute group-relative advantage:
#   A_i = (r_i - mean(r_group)) / std(r_group)
#
# This eliminates the need for a value network (critic).

rng = np.random.default_rng(42)


def compute_grpo_advantages(
    rewards: np.ndarray,
    group_size: int,
) -> np.ndarray:
    """Compute group-relative advantages for GRPO.

    For each group of G completions from the same prompt:
      A_i = (r_i - mean(r_group)) / max(std(r_group), eps)

    Args:
        rewards: (n_prompts * group_size,) flat array of rewards
        group_size: number of completions per prompt (G)

    Returns:
        advantages: (n_prompts * group_size,) normalized advantages
    """
    n_total = len(rewards)
    n_prompts = n_total // group_size
    assert n_total == n_prompts * group_size, "Rewards must be divisible by group_size"

    # Reshape to (n_prompts, group_size)
    grouped = rewards.reshape(n_prompts, group_size)

    # Group statistics
    group_means = grouped.mean(axis=1, keepdims=True)  # (n_prompts, 1)
    group_stds = grouped.std(axis=1, keepdims=True)  # (n_prompts, 1)

    # Normalize within each group
    eps = 1e-8
    advantages = (grouped - group_means) / np.maximum(group_stds, eps)

    return advantages.flatten()


# Simulate: 20 prompts, 8 completions each
n_prompts = 20
group_size = 8
n_total = n_prompts * group_size

# Simulate rewards: some prompts are "easy" (high mean), some are "hard" (low mean)
prompt_difficulty = rng.uniform(0.2, 0.8, n_prompts)
raw_rewards = np.zeros(n_total)
for i in range(n_prompts):
    base = prompt_difficulty[i]
    raw_rewards[i * group_size : (i + 1) * group_size] = rng.normal(
        base, 0.2, group_size
    )

advantages = compute_grpo_advantages(raw_rewards, group_size)

print(f"\n=== GRPO Advantages ===")
print(f"  Prompts: {n_prompts}, Completions per prompt: {group_size}")
print(f"  Raw rewards:  mean={raw_rewards.mean():.3f}, std={raw_rewards.std():.3f}")
print(f"  Advantages:   mean={advantages.mean():.6f}, std={advantages.std():.3f}")
print(f"  Advantage range: [{advantages.min():.3f}, {advantages.max():.3f}]")

# Key property: advantages are zero-mean within each group
grouped_adv = advantages.reshape(n_prompts, group_size)
group_means = grouped_adv.mean(axis=1)
print(f"  Per-group mean (should be ~0): max|mean|={np.max(np.abs(group_means)):.2e}")

# Show one group in detail
print(f"\n  Example group (prompt 0):")
print(f"    Rewards:    {raw_rewards[:group_size].round(3)}")
print(f"    Advantages: {advantages[:group_size].round(3)}")
print(f"    Best completion: index {np.argmax(advantages[:group_size])}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Implement verifiable reward function for SG regulatory Q&A
# ══════════════════════════════════════════════════════════════════════
# GRPO works best with verifiable rewards — rewards that can be
# computed programmatically without a learned reward model.
# Examples: math correctness, code execution, format compliance.
#
# For SG regulatory Q&A, we define verifiable rewards based on:
# 1. Citation (does the response name a regulation ID from the dataset?)
# 2. Format compliance (structured answer with sections?)
# 3. Keyword coverage (mentions key regulatory terms?)

# Extract regulation IDs and categories for verification
reg_ids = regulations.select("regulation_id").to_series().to_list()
reg_categories = regulations.select("category").to_series().unique().to_list()
reg_texts = regulations.select("text").to_series().to_list()

# Build keyword sets per category
regulatory_keywords = {
    "general": ["compliance", "regulation", "authority", "enforcement", "penalty"],
    "financial": ["MAS", "capital", "liquidity", "risk", "prudential", "reporting"],
    "data_protection": ["PDPA", "consent", "personal data", "breach", "notification"],
    "employment": ["MOM", "employment", "CPF", "leave", "workplace", "safety"],
}


def regulatory_reward(
    completion: str,
    prompt: str,
    regulation_ids: list[str],
    keywords: dict[str, list[str]],
) -> dict:
    """Compute verifiable reward for a regulatory Q&A response.

    Components (each 0-1, summed):
      1. Citation reward: mentions a valid regulation ID
      2. Format reward: has structured sections
      3. Keyword reward: covers relevant regulatory terms
      4. Length reward: reasonable length (not too short, not too long)

    Returns dict with total reward and component breakdown.
    """
    scores = {}

    # 1. Citation: does the response name a regulation ID from the dataset?
    citation_hits = sum(1 for reg_id in regulation_ids if reg_id in completion)
    scores["citation"] = min(1.0, citation_hits / 2)  # Cap at 1.0

    # 2. Format compliance: structured answer with identifiable sections
    format_signals = [":", "\n-", "\n1.", "\n2.", "section", "article"]
    format_hits = sum(1 for signal in format_signals if signal in completion.lower())
    scores["format"] = min(1.0, format_hits / 3)

    # 3. Keyword coverage: relevant regulatory terms mentioned
    all_keywords = [kw for kws in keywords.values() for kw in kws]
    keyword_hits = sum(1 for kw in all_keywords if kw.lower() in completion.lower())
    scores["keywords"] = min(1.0, keyword_hits / 5)

    # 4. Length reward: prefer 50-500 word responses
    word_count = len(completion.split())
    if word_count < 50:
        scores["length"] = word_count / 50
    elif word_count <= 500:
        scores["length"] = 1.0
    else:
        scores["length"] = max(0.0, 1.0 - (word_count - 500) / 500)

    scores["total"] = sum(scores.values())
    scores["max_possible"] = 4.0

    return scores


# The regulations in this dataset are practice texts with made-up IDs. A citation
# counts only if it is one of these IDs, because that is what code can check.
pdpc_ids = [reg_id for reg_id in reg_ids if reg_id.startswith("PDPC")]

# Test the reward function on sample completions
good_completion = (
    "Under the Personal Data Protection Act (PDPA), organisations must obtain "
    "consent before collecting personal data. Key requirements:\n"
    "1. Purpose limitation: data collected for stated purposes only\n"
    "2. Notification obligation: individuals must be informed of purposes\n"
    "3. Breach notification: PDPC must be notified within 3 days\n"
    f"References: {pdpc_ids[0]}, {pdpc_ids[1]}"
)

poor_completion = "Singapore has many regulations. They are important for business."

sample_prompt = "What are the key data protection requirements in Singapore?"

good_scores = regulatory_reward(
    good_completion, sample_prompt, reg_ids, regulatory_keywords
)
poor_scores = regulatory_reward(
    poor_completion, sample_prompt, reg_ids, regulatory_keywords
)

print(f"\n=== Verifiable Reward Function ===")
print(f"\n  Good response scores:")
for component, score in good_scores.items():
    if component != "max_possible":
        print(f"    {component}: {score:.2f}")

print(f"\n  Poor response scores:")
for component, score in poor_scores.items():
    if component != "max_possible":
        print(f"    {component}: {score:.2f}")

print(f"\n  Reward gap: {good_scores['total'] - poor_scores['total']:.2f}")
print(f"  The reward checks form, not truth: a wrong answer that has the right IDs,")
print(f"  keywords and layout would score just as well.")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Implement clipped GRPO update
# ══════════════════════════════════════════════════════════════════════
# GRPO uses the same clipping mechanism as PPO but with group-relative
# advantages instead of GAE-based advantages:
#   L^CLIP = min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)
# where r_t = pi_theta(y|x) / pi_old(y|x) is the importance ratio.


def grpo_clipped_loss(
    log_probs_new: np.ndarray,
    log_probs_old: np.ndarray,
    advantages: np.ndarray,
    clip_epsilon: float = 0.2,
    kl_coef: float = 0.001,
    log_probs_ref: np.ndarray | None = None,
) -> dict:
    """Compute the clipped GRPO surrogate objective.

    L = -E[min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)]
      + kl_coef * KL(pi || pi_ref)

    Args:
        log_probs_new: log pi_theta(y|x) under current policy
        log_probs_old: log pi_old(y|x) under policy at time of generation
        advantages: group-relative advantages
        clip_epsilon: PPO clip range
        kl_coef: KL penalty coefficient
        log_probs_ref: log pi_ref(y|x) for KL penalty (optional)

    Returns:
        Dictionary with loss components.
    """
    # Importance ratio
    ratio = np.exp(log_probs_new - log_probs_old)

    # Unclipped objective
    surr1 = ratio * advantages

    # Clipped objective
    clipped_ratio = np.clip(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
    surr2 = clipped_ratio * advantages

    # GRPO loss: min of clipped and unclipped
    policy_loss = -np.mean(np.minimum(surr1, surr2))

    # KL penalty against reference policy
    kl_div = 0.0
    if log_probs_ref is not None:
        # Approximate KL: E[log(pi/pi_ref)]
        kl_div = float(np.mean(log_probs_new - log_probs_ref))

    total_loss = policy_loss + kl_coef * kl_div

    # Diagnostics
    clip_fraction = float(np.mean(np.abs(ratio - 1.0) > clip_epsilon))

    return {
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "kl_penalty": kl_coef * kl_div,
        "kl_divergence": kl_div,
        "clip_fraction": clip_fraction,
        "mean_ratio": float(np.mean(ratio)),
        "mean_advantage": float(np.mean(advantages)),
    }


# Simulate a GRPO update step
log_probs_old = rng.normal(-3.0, 0.5, n_total)
log_probs_ref = log_probs_old.copy()

# After one gradient step, new log-probs shift toward high-advantage completions
shift = advantages * 0.1  # Small step in advantage direction
log_probs_new = log_probs_old + shift

grpo_result = grpo_clipped_loss(
    log_probs_new,
    log_probs_old,
    advantages,
    clip_epsilon=0.2,
    kl_coef=0.001,
    log_probs_ref=log_probs_ref,
)

print(f"\n=== Clipped GRPO Update ===")
for key, val in grpo_result.items():
    print(f"  {key}: {val:.6f}")

# Show how clip_epsilon affects the update
print(f"\n  Effect of clip_epsilon:")
for eps in [0.05, 0.1, 0.2, 0.3, 0.5]:
    result = grpo_clipped_loss(
        log_probs_new,
        log_probs_old,
        advantages,
        clip_epsilon=eps,
        kl_coef=0.001,
        log_probs_ref=log_probs_ref,
    )
    print(
        f"    eps={eps:.2f} -> loss={result['total_loss']:.6f}, "
        f"clip_frac={result['clip_fraction']:.4f}"
    )


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Compare the GRPO and PPO baselines on made-up rewards
# ══════════════════════════════════════════════════════════════════════
# This simulation trains nothing. It draws random rewards and compares two ways to
# turn them into advantages: GRPO compares each completion with its own group;
# our stand-in for PPO compares it with one noisy guess for the whole batch.
#
# The full losses:
# PPO: L = L^CLIP(policy) + c1 * L^VF(value) + c2 * S[pi](entropy)
# GRPO: L = L^CLIP(policy) + kl_coef * KL(pi || pi_ref)


def simulate_training_comparison(
    n_steps: int = 50,
    n_prompts_per_step: int = 10,
    group_size: int = 8,
) -> dict:
    """Compute the GRPO-style and PPO-style loss on the same random rewards."""
    grpo_losses = []
    ppo_losses = []
    grpo_rewards = []
    ppo_rewards = []

    for step in range(n_steps):
        n = n_prompts_per_step * group_size

        # Simulated rewards improve over training
        improvement = step / n_steps * 0.5
        rewards = rng.normal(0.3 + improvement, 0.3, n).clip(0, 1)

        # GRPO: group-relative advantages (no value function bias)
        grpo_adv = compute_grpo_advantages(rewards, group_size)
        grpo_log_old = rng.normal(-3, 0.3, n)
        grpo_log_new = grpo_log_old + grpo_adv * 0.05
        grpo_res = grpo_clipped_loss(
            grpo_log_new, grpo_log_old, grpo_adv, kl_coef=0.001
        )

        # PPO: value-function baseline (simulated — adds noise from value estimation)
        value_baseline = rewards.mean() + rng.normal(0, 0.1)  # Noisy value estimate
        ppo_adv = rewards - value_baseline
        ppo_adv = (ppo_adv - ppo_adv.mean()) / (ppo_adv.std() + 1e-8)
        ppo_log_old = rng.normal(-3, 0.3, n)
        ppo_log_new = ppo_log_old + ppo_adv * 0.05
        ppo_res = grpo_clipped_loss(ppo_log_new, ppo_log_old, ppo_adv, kl_coef=0.001)

        grpo_losses.append(grpo_res["total_loss"])
        ppo_losses.append(ppo_res["total_loss"])
        grpo_rewards.append(rewards.mean())
        ppo_rewards.append(rewards.mean())

    return {
        "grpo_losses": grpo_losses,
        "ppo_losses": ppo_losses,
        "grpo_rewards": grpo_rewards,
        "ppo_rewards": ppo_rewards,
    }


comparison = simulate_training_comparison()

print(f"\n=== GRPO vs PPO Comparison ===")
print(f"{'Metric':<25} {'GRPO':>12} {'PPO':>12}")
print("-" * 50)

grpo_final_loss = np.mean(comparison["grpo_losses"][-10:])
ppo_final_loss = np.mean(comparison["ppo_losses"][-10:])
grpo_loss_var = np.var(comparison["grpo_losses"][-10:])
ppo_loss_var = np.var(comparison["ppo_losses"][-10:])

print(
    f"{'Final loss (avg last 10)':<25} {grpo_final_loss:>12.6f} {ppo_final_loss:>12.6f}"
)
print(f"{'Loss variance':<25} {grpo_loss_var:>12.6f} {ppo_loss_var:>12.6f}")
print(f"{'Value network':<25} {'none':>12} {'needed':>12}")
print(f"{'Baseline (real methods)':<25} {'group mean':>12} {'learned V(s)':>12}")
print(
    f"\n  The two losses are close, because both start from the same rewards and both"
)
print(f"  scale them to mean 0 and spread 1. This does not show which method trains")
print(f"  a better model.")
print(f"\n  In real training:")
print(f"    GRPO has no value network to train, which saves memory and work,")
print(f"    but it needs several completions for each prompt.")
print(f"    PPO can learn from one completion per prompt,")
print(f"    but it must also train the value network.")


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


grpo_config = AlignmentConfig(
    method="grpo",
    base_model_id=base_model,
    grpo=GRPOConfig(
        num_generations=4,  # G completions per prompt
        temperature=0.7,  # Sampling temperature for generation
        kl_coef=0.001,  # KL penalty coefficient
        max_completion_length=512,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
    ),
    lora=LoRAConfig(
        rank=16,
        alpha=32,
        dropout=0.05,
        target_modules=("q_proj", "v_proj"),
    ),
    reward_funcs=["sg_regulatory"],  # The function we registered above
    experiment_dir="./grpo_output",
)

pipeline = AlignmentPipeline(grpo_config, adapter_registry=registry)

print(f"\n=== AlignmentPipeline (GRPO) ===")
print(f"  Method: {grpo_config.method}")
print(f"  Generations per prompt: {grpo_config.grpo.num_generations}")
print(f"  Temperature: {grpo_config.grpo.temperature}")
print(f"  KL coefficient: {grpo_config.grpo.kl_coef}")
print(f"  Reward functions: {grpo_config.reward_funcs}")
print(f"  Pipeline created: {pipeline is not None}")

print(f"\nThe training call. It does not run with the installed versions, because")
print(f"kailash-align 0.3.1 passes settings that trl 1.0.0 no longer accepts:")
print(f"  result = await pipeline.train(dataset=prompts, adapter_name='sg_grpo_v1')")

# DeepSeek-R1 used GRPO with checkable rewards, such as correct maths answers. Its
# answers start with a reasoning part between <think> tags, like this:
print(f"\n=== A Reasoning Answer (written by hand as an example) ===")
print(f"  <think>")
print(f"    The question asks when an organisation must report a data breach.")
print(f"    The PDPA covers this. The report goes to the PDPC...")
print(f"  </think>")
print(f"  Under the PDPA, an organisation must notify the PDPC within 3 calendar days")
print(f"  of assessing that a data breach is notifiable.")
print(f"")
print(f"  To reward correct facts, a reward function would have to check them, for")
print(f"  example by looking for '3 calendar days'. Ours does not do that yet.")

print("\n=== Exercise 3 complete -- GRPO and group relative policy optimization ===")
