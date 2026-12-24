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

dpo_config = AlignmentConfig(
    method="dpo",
    base_model_id=base_model,
    # DPO-specific
    dpo=DPOConfig(
        beta=0.1,  # Temperature — controls deviation from reference policy
        num_train_epochs=2,
        per_device_train_batch_size=2,
        learning_rate=5e-5,
        max_length=512,
    ),
    # LoRA (DPO still uses LoRA for efficient training)
    lora=LoRAConfig(
        rank=16,
        alpha=32,
        dropout=0.05,
        target_modules=("q_proj", "v_proj"),
    ),
    experiment_dir="./dpo_output",
)


def demonstrate_dpo():
    """Demonstrate DPO alignment pipeline setup."""
    registry = AdapterRegistry()
    pipeline = AlignmentPipeline(dpo_config, adapter_registry=registry)

    print(f"\n=== DPO AlignmentPipeline ===")
    print(f"Method: {dpo_config.method}")
    print(f"β = {dpo_config.dpo.beta} (higher β = stay closer to reference)")
    print()
    print(f"The training call (it does not run with the installed versions):")
    print(f"  result = await pipeline.train(")
    print(f"      dataset=sft_dataset,")
    print(f'      adapter_name="sg_domain_dpo_v1",')
    print(f"      preference_dataset=pref_dataset,")
    print(f"  )")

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

# For this exercise, use a standard SFT config (non-quantized) to demonstrate
# the same API surface without requiring bitsandbytes
qlora_config = AlignmentConfig(
    method="sft",
    base_model_id=base_model,
    # use_qlora=True would enable NF4 quantization (requires bitsandbytes + GPU)
    lora=LoRAConfig(
        rank=16,
        alpha=32,
        dropout=0.05,
        target_modules=("q_proj", "v_proj", "k_proj", "o_proj"),
    ),
    sft=SFTConfig(
        num_train_epochs=3,
        per_device_train_batch_size=4,
        learning_rate=2e-4,
        max_seq_length=512,
    ),
    experiment_dir="./qlora_output",
)


def demonstrate_qlora():
    """Demonstrate QLoRA fine-tuning setup."""
    import polars as pl

    # Convert preference pairs to instruction format (use chosen responses)
    sft_from_prefs = preferences.select(
        pl.col("prompt").alias("instruction"),
        pl.col("chosen").alias("response"),
    )

    qlora_registry = AdapterRegistry()

    print(f"\n=== QLoRA Configuration ===")
    print(f"Method: {qlora_config.method}")
    print(f"QLoRA flag: use_qlora=True (requires bitsandbytes + GPU)")
    print(f"Quantization: NF4 via bitsandbytes")
    print(f"Memory for the base weights: about 75% less than 16-bit (4 bits, not 16)")
    print(f"Converted {sft_from_prefs.height} preference pairs to instruction format")
    print()
    print(f"The training call (it does not run with the installed versions):")
    print(f'  qlora_config = AlignmentConfig(method="sft", use_qlora=True, ...)')
    print(f"  pipeline = AlignmentPipeline(qlora_config, adapter_registry=registry)")
    print(
        f'  result = await pipeline.train(dataset=hf_dataset, adapter_name="sg_domain_qlora_v1")'
    )

    return qlora_registry


qlora_registry = demonstrate_qlora()


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Register example adapters and show the evaluation pattern
# ══════════════════════════════════════════════════════════════════════


async def register_both_adapters():
    """Register DPO and QLoRA adapters for comparison."""
    # We did not train, so the losses below are made-up examples
    # Register DPO adapter
    dpo_sig = AdapterSignature(
        base_model_id=base_model,
        adapter_type="lora",
        rank=dpo_config.lora.rank,
        alpha=dpo_config.lora.alpha,
        target_modules=dpo_config.lora.target_modules,
        training_method="dpo",
    )
    dpo_adapter = await dpo_registry.register_adapter(
        name="sg_domain_dpo_v1",
        adapter_path="./dpo_output/sg_domain_dpo_v1",
        signature=dpo_sig,
        training_metrics={"train_loss": 0.35, "eval_loss": 0.43},
        tags=["singapore", "domain-qa", "dpo"],
    )

    # Register QLoRA adapter
    qlora_sig = AdapterSignature(
        base_model_id=base_model,
        adapter_type="lora",
        rank=qlora_config.lora.rank,
        alpha=qlora_config.lora.alpha,
        target_modules=qlora_config.lora.target_modules,
        training_method="sft",
    )
    qlora_adapter = await qlora_registry.register_adapter(
        name="sg_domain_qlora_v1",
        adapter_path="./qlora_output/sg_domain_qlora_v1",
        signature=qlora_sig,
        training_metrics={"train_loss": 0.38, "eval_loss": 0.47},
        tags=["singapore", "domain-qa", "qlora"],
    )

    print(f"\n=== Registered Adapters ===")
    # The registry does not store the training method, so read it from the signature
    for a, sig in [(dpo_adapter, dpo_sig), (qlora_adapter, qlora_sig)]:
        print(
            f"  {a.adapter_name} v{a.version}: method={sig.training_method}, "
            f"stage={a.stage}"
        )

    # LLM-as-judge evaluation pattern (requires API keys)
    print(f"\n=== LLM-as-Judge Pattern ===")
    print(f"In production, evaluate with a stronger model as judge:")
    print(f"  judge = Delegate(model=os.environ['DEFAULT_LLM_MODEL'])")
    print(
        f"  judge_prompt = 'Compare Response A vs Response B on accuracy, clarity...'"
    )
    print()
    print(f"  Known biases in LLM-as-judge:")
    print(f"    1. Position bias: prefers Response A (first position)")
    print(f"    2. Verbosity bias: prefers longer responses")
    print(f"    3. Self-enhancement: prefers responses similar to its own style")
    print(f"    Mitigation: swap positions, control length, use multiple judges")

    return dpo_adapter, qlora_adapter


dpo_adapter, qlora_adapter = asyncio.run(register_both_adapters())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Method comparison
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== DPO vs QLoRA Comparison ===")
print(f"{'Aspect':<25} {'DPO':>15} {'QLoRA':>15}")
print("─" * 58)
print(f"{'Data requirement':<25} {'preference pairs':>15} {'instruction pairs':>15}")
print(f"{'Reward model needed':<25} {'No (eliminated)':>15} {'No':>15}")
print(f"{'Base weights stored in':<25} {'16 bits':>15} {'4 bits (NF4)':>15}")
print(f"{'What it teaches':<25} {'which is better':>15} {'how to answer':>15}")
print(f"\nDo not rank the two by their losses. DPO loss scores a choice between two")
print(f"answers, and SFT loss scores each next word, so the numbers do not compare.")
print(f"To find the better model, judge the answers of both on the same questions.")
print(f"\nWhen to choose:")
print(f"  DPO: when you have preference data and want alignment")
print(f"  QLoRA: when you have instruction data and limited GPU memory")
print(f"  Both: can be combined (QLoRA for SFT, then DPO for alignment)")

print("\n✓ Exercise 2 complete — DPO and QLoRA setup, and how to judge them")
