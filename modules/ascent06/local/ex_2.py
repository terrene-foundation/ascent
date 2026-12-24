# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT06 — Exercise 2: DPO / QLoRA Alignment
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Set up DPO (preference optimization) and QLoRA (quantized
#   fine-tuning), and compare what each needs. The
#   installed kailash-align (0.3.1) cannot train with the installed trl (1.0.0),
#   so this exercise prepares both methods but does not train.
#
# TASKS:
#   1. Load preference pairs dataset
#   2. Configure DPO alignment
#   3. Configure QLoRA fine-tuning
#   4. Register two example adapters; learn the LLM-as-judge pattern
#   5. Compare the methods: data, memory, when to use each
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

from kailash_align import AlignmentConfig, AlignmentPipeline, AdapterRegistry
from kailash_align.config import SFTConfig, DPOConfig, LoRAConfig
from kailash_align.registry import AdapterSignature

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

base_model = os.environ.get("SFT_BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Load preference pairs
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
preferences = loader.load("ascent06", "preference_pairs.parquet")

print(f"=== Preference Pairs ===")
print(f"Shape: {preferences.shape}")
print(f"Columns: {preferences.columns}")
# Expected: prompt, chosen, rejected
print(preferences.head(2))

# Two weak points of this dataset. Any result you get from it carries them along.
n_pairs = preferences.unique(subset=["prompt", "chosen", "rejected"]).height
longer = preferences["chosen"].str.len_chars() > preferences["rejected"].str.len_chars()
print(f"\nDifferent pairs: {n_pairs} (the other rows are copies). After a random split,")
print(f"the same pairs are in the training rows and in the evaluation rows.")
print(f"The chosen answer is the longer one in {longer.mean():.0%} of rows. A model can")
print(f"get a good score here by preferring long answers.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: DPO alignment
# ══════════════════════════════════════════════════════════════════════
# DPO: Direct Preference Optimization
# Derives from Bradley-Terry preference model:
#   P(y_w > y_l | x) = σ(r(x,y_w) - r(x,y_l))
# Key insight: eliminates the reward model entirely
#   π*(y|x) ∝ π_ref(y|x) · exp(β⁻¹ · r*(x,y))
# Loss: L_DPO = -E[log σ(β(log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x)))]

# TODO: Create dpo_config = AlignmentConfig(method="dpo", base_model_id=base_model,
# dpo=DPOConfig(...), lora=LoRAConfig(...), experiment_dir=...).
# Use DPOConfig(beta=0.1, num_train_epochs=2, per_device_train_batch_size=2,
# learning_rate=5e-5, max_length=512) and LoRAConfig(rank=16, alpha=32,
# dropout=0.05, target_modules=("q_proj", "v_proj")).
# Set experiment_dir="./dpo_output".
____


def demonstrate_dpo():
    """Demonstrate DPO alignment pipeline setup."""
    # TODO: registry = AdapterRegistry().
    # pipeline = AlignmentPipeline(dpo_config, adapter_registry=registry).
    # Print the method, the beta value, and the training call. The call does not run
    # with the installed versions, so only show it:
    #   await pipeline.train(dataset=..., adapter_name="sg_domain_dpo_v1",
    #                        preference_dataset=...)
    registry = ____
    pipeline = ____
    ____
    ____

    return pipeline, registry


dpo_pipeline, dpo_registry = demonstrate_dpo()


# ══════════════════════════════════════════════════════════════════════
# TASK 3: QLoRA fine-tuning
# ══════════════════════════════════════════════════════════════════════
# QLoRA: Quantized LoRA
# 1. Quantize base model to NF4 (4-bit NormalFloat)
# 2. Apply LoRA adapters on top of quantized model
# 3. Train adapters in full precision while base stays 4-bit
# 4. Double quantization: quantize the quantization constants too

# QLoRA config: same as SFT but with use_qlora=True
# Requires bitsandbytes (GPU-only library), so we show the config pattern
# without instantiating it:
#   qlora_config = AlignmentConfig(
#       method="sft",
#       base_model_id=base_model,
#       use_qlora=True,  # NF4 quantization via bitsandbytes
#       lora=LoRAConfig(rank=16, alpha=32, dropout=0.05,
#                        target_modules=("q_proj", "v_proj", "k_proj", "o_proj")),
#       sft=SFTConfig(num_train_epochs=3, per_device_train_batch_size=4,
#                      learning_rate=2e-4, max_seq_length=512),
#       experiment_dir="./qlora_output",
#   )

# TODO: Create qlora_config = AlignmentConfig(...) with the values in the comment
# above, but without use_qlora=True, since we have no GPU here.
____


def demonstrate_qlora():
    """Demonstrate QLoRA fine-tuning setup."""
    import polars as pl

    # TODO: Convert preference pairs to instruction format (use chosen responses).
    # Select prompt → instruction, chosen → response.
    # qlora_registry = AdapterRegistry(). Print: method, use_qlora flag, memory savings,
    # converted row count, and production usage pattern.
    ____
    ____
    ____
    ____

    return qlora_registry


qlora_registry = demonstrate_qlora()


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Register example adapters and show the evaluation pattern
# ══════════════════════════════════════════════════════════════════════


async def register_both_adapters():
    """Register DPO and QLoRA adapters for comparison."""
    # TODO: Register dpo_adapter in dpo_registry and qlora_adapter in
    # qlora_registry, as in Exercise 1: build an AdapterSignature from each config
    # (training_method "dpo" and "sft"), then await register_adapter(...).
    # We did not train, so use these made-up example losses:
    #   DPO   {"train_loss": 0.35, "eval_loss": 0.43}
    #   QLoRA {"train_loss": 0.38, "eval_loss": 0.47}
    # Print each adapter's name, version and stage, and the training method. The
    # registry does not store the method: read it from your AdapterSignature.
    # Then print how a stronger model can judge two answers, and its three known
    # biases: it favours the first answer, longer answers, and its own style.
    ____
    ____
    ____
    ____
    ____
    ____

    return dpo_adapter, qlora_adapter


dpo_adapter, qlora_adapter = asyncio.run(register_both_adapters())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Method comparison
# ══════════════════════════════════════════════════════════════════════

# TODO: Print a side-by-side comparison table of DPO vs QLoRA.
# Rows: data requirement, reward model needed, how the base weights are stored
# (16 or 4 bits), what it teaches (which answer is better / how to answer).
# Do not compare the training losses: DPO loss scores a choice between two answers,
# and SFT loss scores each next word. Then print when to choose each.
____
____
____
____
____

print("\n✓ Exercise 2 complete — DPO and QLoRA setup, and how to judge them")
