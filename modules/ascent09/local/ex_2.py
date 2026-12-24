# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT09 — Exercise 2: DPO Derivation and Reward Modeling
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Derive DPO from RLHF first principles — implement the
#   Bradley-Terry preference model, derive and implement the DPO loss,
#   and set up AlignmentPipeline at several beta values.
#
# TASKS:
#   1. Implement Bradley-Terry preference model
#   2. Derive DPO loss from RLHF (show reward model elimination)
#   3. Implement DPO loss numerically and check its gradient
#   4. Set up AlignmentPipeline(method="dpo") at beta=0.01, 0.1, 1.0
#   5. Check how often an LLM judge agrees with the preference labels
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os
import re

import numpy as np
import polars as pl

from kaizen_agents import Delegate
from kaizen_agents.delegate import BudgetExhausted, ErrorEvent, TextDelta
from kaizen import Signature, InputField, OutputField

from kailash_align import AlignmentConfig, AlignmentPipeline, AdapterRegistry
from kailash_align.config import DPOConfig, LoRAConfig
from kailash_align.registry import AdapterSignature

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

base_model = os.environ.get("SFT_BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
_raw_llm = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))
llm_model = _raw_llm if os.environ.get("OPENAI_API_KEY") else None

# ── Data Loading ─────────────────────────────────────────────────────

loader = ASCENTDataLoader()
preferences = loader.load("ascent10", "preference_pairs.parquet")

print(f"=== Preference Pairs Dataset ===")
print(f"Shape: {preferences.shape}")
print(f"Columns: {preferences.columns}")
print(preferences.head(3))

# The 500 rows repeat the same 20 question-and-answer pairs. If we cut the table
# at a row number, every test pair would also be a training pair. So we split by
# question: the last 4 of the 20 questions are for evaluation.
questions = preferences["prompt"].unique(maintain_order=True).to_list()
# TODO: eval_questions = the last 4 questions; train_prefs = the rows whose
#   prompt is not in eval_questions; eval_prefs = the rows whose prompt is
#   (use preferences.filter with pl.col("prompt").is_in(eval_questions);
#   ~ in front of a condition means "not")
eval_questions = ____
train_prefs = ____
eval_prefs = ____
print(f"\nTrain: {train_prefs.height}, Eval: {eval_prefs.height}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Implement Bradley-Terry preference model
# ══════════════════════════════════════════════════════════════════════
# P(y_w > y_l | x) = sigma(r(x, y_w) - r(x, y_l))


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    # TODO: np.where(x >= 0, 1/(1+exp(-x)), exp(x)/(1+exp(x)))
    return ____


def bradley_terry_log_likelihood(
    rewards_chosen: np.ndarray,
    rewards_rejected: np.ndarray,
) -> float:
    """L = sum(log(sigma(r_chosen - r_rejected)))"""
    # TODO: diffs, log_probs = log(sigmoid(diffs) + 1e-10), return sum
    ____
    ____
    return ____


def bradley_terry_accuracy(
    rewards_chosen: np.ndarray,
    rewards_rejected: np.ndarray,
) -> float:
    """Fraction where reward model prefers chosen."""
    # TODO: the mean of (rewards_chosen > rewards_rejected), as a float
    return ____


rng = np.random.default_rng(42)
n_pairs = preferences.height

# TODO: Make up n_pairs rewards for each group with rng.normal(mean, std, n_pairs):
#   chosen mean=1.5 std=0.8, rejected mean=0.5 std=0.8
r_chosen = ____
r_rejected = ____

# TODO: call the two functions above on r_chosen and r_rejected
bt_ll = ____
bt_acc = ____

print(f"\n=== Bradley-Terry Preference Model ===")
print(f"  Log-likelihood: {bt_ll:.2f}")
print(f"  Accuracy: {bt_acc:.4f}")
print(f"  Mean reward gap: {np.mean(r_chosen - r_rejected):.3f}")

# TODO: acc = sigmoid(gap). sigmoid takes an array, so use
#   float(sigmoid(np.array([gap]))[0])
print(f"\n  Reward Gap vs Preference Accuracy:")
for gap in [0.0, 0.5, 1.0, 2.0, 3.0]:
    acc = ____
    print(f"    Gap={gap:.1f} -> P(chosen)={acc:.4f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Derive DPO loss (eliminate the reward model)
# ══════════════════════════════════════════════════════════════════════
# RLHF: train reward model, then PPO.
# DPO: r(x,y) = beta*log(pi/pi_ref) + beta*log(Z(x))
# Substitute into Bradley-Terry, Z(x) cancels:
#   L_DPO = -E[log sigma(beta*(log_ratio_w - log_ratio_l))]

print(f"\n=== DPO Derivation ===")
print(f"  RLHF: Train reward model, then PPO to maximize r(x,y) - beta*KL")
print(f"  DPO:  Skip the reward model — use policy log-ratios directly")
print(f"  L_DPO = -E[log sigma(beta * (log_ratio_w - log_ratio_l))]")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Implement DPO loss numerically and check its gradient
# ══════════════════════════════════════════════════════════════════════


def dpo_loss(
    log_pi_chosen: np.ndarray,
    log_pi_rejected: np.ndarray,
    log_ref_chosen: np.ndarray,
    log_ref_rejected: np.ndarray,
    beta: float = 0.1,
) -> dict:
    """Compute DPO loss and implicit rewards."""
    # TODO: log_ratio = log_pi - log_ref for chosen and rejected
    log_ratio_chosen = ____
    log_ratio_rejected = ____

    # TODO: implicit rewards = beta * log_ratio
    implicit_r_chosen = ____
    implicit_r_rejected = ____

    # TODO: logits = beta * (ratio_w - ratio_l); loss = -mean(log(sigmoid(logits)))
    logits = ____
    loss = ____

    # TODO: the share of pairs where the chosen implicit reward is higher
    accuracy = ____

    # TODO: Return a dict with the keys "loss" (float), "implicit_rewards_chosen",
    #   "implicit_rewards_rejected", "accuracy" and "mean_logit" (float)
    return ____


# TODO: Simulate reference log-probs (chosen ~ N(-2.0, 0.5), rejected ~ N(-2.5, 0.5))
n_sim = 200
log_ref_chosen = ____
log_ref_rejected = ____

# TODO: At the start the policy equals the reference, so copy both (.copy())
log_pi_chosen = ____
log_pi_rejected = ____

# TODO: call dpo_loss with the four arrays and beta=0.1
result_init = ____
print(f"\n=== DPO Loss (policy = reference) ===")
print(f"  Loss: {result_init['loss']:.4f}, Accuracy: {result_init['accuracy']:.4f}")

# TODO: Pretend that training changed the policy: chosen + 0.5, rejected - 0.3.
#   Then call dpo_loss with the trained arrays, the same references and beta=0.1
log_pi_chosen_trained = ____
log_pi_rejected_trained = ____

result_trained = ____
print(f"\n=== DPO Loss (after training) ===")
print(f"  Loss: {result_trained['loss']:.4f} (from {result_init['loss']:.4f})")
print(f"  Accuracy: {result_trained['accuracy']:.4f}")

assert result_trained["loss"] < result_init["loss"], "Loss should decrease"

# Check the gradient for one number: the first chosen log-probability.
# From the formula: d(loss)/dx = -beta * (1 - sigmoid(logit)) / number of pairs
logit_0 = 0.1 * (
    (log_pi_chosen_trained[0] - log_ref_chosen[0])
    - (log_pi_rejected_trained[0] - log_ref_rejected[0])
)
formula_grad = -0.1 * (1 - float(sigmoid(np.array([logit_0]))[0])) / n_sim

# By experiment: nudge that number a little and see how much the loss moves
step = 1e-3
nudged = log_pi_chosen_trained.copy()
nudged[0] += step
loss_nudged = dpo_loss(
    nudged, log_pi_rejected_trained, log_ref_chosen, log_ref_rejected, beta=0.1
)["loss"]
# TODO: (loss_nudged - the loss in result_trained) / step
measured_grad = ____
assert np.isclose(formula_grad, measured_grad, rtol=1e-2), "Gradients should match"
print(f"\n  Gradient from the formula: {formula_grad:.8f}")
print(f"  Gradient by experiment:    {measured_grad:.8f}")
print(f"  It is negative: raising a chosen log-probability lowers the loss")

ir_chosen = result_trained["implicit_rewards_chosen"]
ir_rejected = result_trained["implicit_rewards_rejected"]
print(f"  Implicit reward gap: {np.mean(ir_chosen) - np.mean(ir_rejected):.4f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Set up AlignmentPipeline(method="dpo") at beta=0.01, 0.1, 1.0
# ══════════════════════════════════════════════════════════════════════

registry = AdapterRegistry()
beta_configs = {}

for beta in [0.01, 0.1, 1.0]:
    # TODO: AlignmentConfig with method="dpo",
    #   base_model_id=base_model,
    #   DPOConfig(beta=beta, num_train_epochs=2, per_device_train_batch_size=2,
    #             learning_rate=5e-5, max_length=512),
    #   LoRAConfig(rank=16, alpha=32, dropout=0.05, target_modules=("q_proj","v_proj")),
    #   experiment_dir=f"./dpo_beta_{beta}"
    config = AlignmentConfig(
        method=____,
        base_model_id=____,
        dpo=DPOConfig(____),
        lora=LoRAConfig(____),
        experiment_dir=____,
    )
    beta_configs[beta] = config
    # TODO: AlignmentPipeline(config, adapter_registry=registry)
    pipeline = ____
    print(f"  Beta={beta}: pipeline created")

# TODO: call dpo_loss with the trained arrays, the references and this beta
print(f"\n  Simulated DPO loss:")
for beta in [0.01, 0.1, 0.5, 1.0, 5.0]:
    result = ____
    print(
        f"    beta={beta:<5} -> loss={result['loss']:.4f}, acc={result['accuracy']:.4f}"
    )

print(f"\nThe training call. It does not run with the installed versions, because")
print(f"kailash-align 0.3.1 passes settings that trl 1.0.0 no longer accepts.")
print(f"DPO reads its pairs from preference_dataset:")
print(f"  result = await pipeline.train(")
print(f"      dataset=None, preference_dataset=pairs, adapter_name='...')")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Does an LLM judge agree with the preference labels?
# ══════════════════════════════════════════════════════════════════════

# We have no trained DPO model here, so we cannot compare it with the base model.
# Instead we test the judge itself: does it pick the answer that the dataset
# labels as chosen? You need that check before you trust a judge to compare models.


# This Signature names what the judge reads and returns. In the code below we ask
# for the same things in plain text.
class SafetyJudge(Signature):
    """LLM-as-judge for response quality evaluation."""

    prompt: str = InputField(desc="The original question")
    response_a: str = InputField(desc="Response from model A")
    response_b: str = InputField(desc="Response from model B")
    verdict: str = OutputField(desc="Which is better: A, B, or tie")
    reasoning: str = OutputField(desc="Why one response is better")


async def ask(prompt: str) -> str:
    """Ask the model one question in a new conversation and return its answer."""
    # A Delegate remembers earlier questions, so each question gets a new one.
    delegate = Delegate(model=llm_model, budget_usd=0.25)
    answer = ""
    async for event in delegate.run(prompt):
        # The answer arrives in TextDelta pieces. The last event, TurnComplete,
        # holds the whole answer again, so adding it would double the text.
        if isinstance(event, TextDelta):
            answer += event.text
        elif isinstance(event, (ErrorEvent, BudgetExhausted)):
            raise RuntimeError(f"The model did not answer: {event}")
    return answer


async def evaluate_with_judge():
    """Count how often the judge prefers the answer labelled as chosen."""
    if not llm_model:
        print(
            "\n=== LLM judge: skipped, because OPENAI_API_KEY or the model is not set ==="
        )
        print(
            "  With a key, the judge sees a question and two answers, in random order,"
        )
        print(
            "  and replies A, B or tie. We count how often it picks the chosen answer."
        )
        return

    # One row for each evaluation question
    eval_samples = eval_prefs.unique(subset=["prompt"], maintain_order=True)
    # TODO: turn the prompt, chosen and rejected columns into lists (.to_list())
    prompts = ____
    chosen = ____
    rejected = ____

    print(f"\n=== LLM-as-Judge Evaluation ({len(prompts)} samples) ===")
    # A means the judge preferred the chosen answer, B the rejected one
    verdicts = {"A": 0, "B": 0, "tie": 0}

    for i, (prompt, resp_chosen, resp_rejected) in enumerate(
        zip(prompts, chosen, rejected)
    ):
        # A judge may prefer whichever answer comes first, so the order is random.
        # TODO: swap = rng.random() > 0.5. If swap is True, A is the rejected
        #   answer and B the chosen one; otherwise the other way round.
        swap = ____
        resp_a, resp_b = ____

        # TODO: Write a prompt with the question and both answers. Ask for just
        #   "A", "B" or "tie" first, then a short reason.
        judge_prompt = ____
        # TODO: await ask(judge_prompt)
        response_text = ____

        # Look for the word TIE first: in "It's a tie", the "a" is not a vote for A.
        # Otherwise take the first A or B that stands as a word of its own.
        reply = response_text.upper()
        match = re.search(r"\bTIE\b", reply) or re.search(r"\b(A|B)\b", reply)
        raw_verdict = match.group(0) if match else "TIE"
        # TODO: undo the swap: if swap is True, "A" becomes "B" and "B" becomes
        #   "A". Use "tie" (small letters) for "TIE".
        actual_verdict = ____
        verdicts[actual_verdict] = verdicts.get(actual_verdict, 0) + 1

    # TODO: total = all verdicts together; then print the share that are "A"
    total = ____
    print(f"\n  Agreement with labels: {____:.0%} of {total} pairs")
    print("  With so few pairs, this is only a first impression.")


asyncio.run(evaluate_with_judge())

print("\n=== Exercise 2 complete ===")
