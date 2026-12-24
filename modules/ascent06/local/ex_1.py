# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT06 — Exercise 1: SFT Fine-Tuning with Kailash Align
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Configure AlignmentConfig and AlignmentPipeline for supervised
#   fine-tuning (SFT) of a small model. Track an adapter in AdapterRegistry.
#   Dataset: Singapore domain Q&A pairs. The installed kailash-align (0.3.1) cannot
#   train with the installed trl (1.0.0), the library that does the training, so
#   this exercise sets everything up and shows the training call, but does not train.
#
# TASKS:
#   1. Load SFT dataset (instruction-response pairs)
#   2. Configure AlignmentConfig for SFT
#   3. Create the AlignmentPipeline
#   4. Register adapter in AdapterRegistry
#   5. Plan the evaluation, and count the LoRA parameters
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

from kailash_align import AlignmentConfig, AlignmentPipeline, AdapterRegistry
from kailash_align.config import SFTConfig, LoRAConfig
from kailash_align.registry import AdapterSignature

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Load SFT dataset
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
sft_data = loader.load("ascent06", "sg_domain_qa.parquet")

print(f"=== SFT Dataset ===")
print(f"Shape: {sft_data.shape}")
print(f"Columns: {sft_data.columns}")
print(f"\nSample:")
print(sft_data.head(3))

# SFT expects instruction-response format
# Columns: instruction, response (and optionally: context, category)
n_train = int(sft_data.height * 0.9)
train_data = sft_data[:n_train]
eval_data = sft_data[n_train:]
print(f"\nTrain: {train_data.height}, Eval: {eval_data.height}")

# Does the evaluation part hold anything new? Look before you trust the split.
seen = eval_data["response"].is_in(train_data["response"].to_list()).mean()
print(f"Different answers in all rows: {sft_data['response'].n_unique()}")
print(f"Evaluation answers that are also in the training rows: {seen:.0%}")
print(f"So a good evaluation score here would show memory, not understanding.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Configure AlignmentConfig
# ══════════════════════════════════════════════════════════════════════

base_model = os.environ.get("SFT_BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# TODO: Create config = AlignmentConfig(method="sft", base_model_id=base_model,
# lora=LoRAConfig(...), sft=SFTConfig(...), experiment_dir=...).
# LoRAConfig: rank=16, alpha=32, dropout=0.05,
#   target_modules=("q_proj", "v_proj").
# SFTConfig: num_train_epochs=3, per_device_train_batch_size=4,
#   learning_rate=2e-4, warmup_ratio=0.1, max_seq_length=512,
#   gradient_accumulation_steps=4.
# Set experiment_dir="./sft_output".
config = ____

print(f"\n=== AlignmentConfig ===")
print(f"Method: {config.method}")
print(f"Base model: {config.base_model_id}")
print(f"LoRA rank: {config.lora.rank} (W = W₀ + BA where B∈ℝ^{{d×r}}, A∈ℝ^{{r×k}})")
print(f"Target modules: {config.lora.target_modules}")
print(f"Training: {config.sft.num_train_epochs} epochs, lr={config.sft.learning_rate}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Create the AlignmentPipeline
# ══════════════════════════════════════════════════════════════════════


def demonstrate_pipeline():
    """Demonstrate AlignmentPipeline API.

    This is the training call. It does not run with the installed versions:
        pipeline = AlignmentPipeline(config, adapter_registry=registry)
        result = await pipeline.train(dataset=hf_dataset, adapter_name="sg_domain_sft_v1")

    The pipeline:
    1. Loads the base model and applies LoRA adapters
    2. Trains on the dataset for the configured epochs
    3. Saves adapter weights to experiment_dir
    4. Registers the adapter in AdapterRegistry (if provided)
    5. Returns AlignmentResult with adapter_name, adapter_path, metrics
    """
    # TODO: registry = AdapterRegistry().
    # pipeline = AlignmentPipeline(config, adapter_registry=registry). With the
    # registry attached, training would register the adapter by itself.
    # Print the pipeline's method and confirm the registry is attached.
    registry = ____
    pipeline = ____
    ____
    ____
    ____

    return pipeline, registry


pipeline, adapter_registry = demonstrate_pipeline()


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Register adapter in AdapterRegistry
# ══════════════════════════════════════════════════════════════════════


async def register_adapter():
    """Register an adapter in AdapterRegistry (simulating post-training registration)."""
    # TODO: sig = AdapterSignature(base_model_id=base_model, adapter_type="lora",
    # rank=..., alpha=..., target_modules=... (these three from config.lora),
    # training_method="sft").
    # adapter = await adapter_registry.register_adapter(name="sg_domain_sft_v1",
    # adapter_path="./sft_output/sg_domain_sft_v1", signature=sig,
    # training_metrics={"train_loss": 0.42, "eval_loss": 0.51}, tags=[...]).
    # We did not train, so these two losses are made-up examples.
    sig = ____
    adapter = ____

    print(f"\n=== Adapter Registered ===")
    print(f"  Name: {adapter.adapter_name}")
    print(f"  Version: {adapter.version}")
    print(f"  Stage: {adapter.stage}")
    print(f"  Base model: {adapter.base_model_id}")
    print(f"  Path: {adapter.adapter_path}")
    print(f"  LoRA config: {adapter.lora_config}")

    # TODO: adapters = await adapter_registry.list_adapters().
    adapters = ____
    print(f"\nAll registered adapters: {len(adapters)}")
    for a in adapters:
        print(
            f"  {a.adapter_name} v{a.version}: base={a.base_model_id} stage={a.stage}"
        )

    return adapter


sft_adapter = asyncio.run(register_adapter())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Plan the evaluation, and count the LoRA parameters
# ══════════════════════════════════════════════════════════════════════


def evaluate():
    # TODO: Implement evaluate().
    # Print 3 Singapore-domain questions you would ask both models after training.
    # Then count the LoRA parameters. Each adapted module gets two matrices:
    # A (rank x inputs) and B (outputs x rank), so rank * (inputs + outputs) values.
    # In TinyLlama, q_proj has 2048 inputs and 2048 outputs, and v_proj has 2048
    # inputs and 256 outputs. Compute lora_params_per_layer for both together at
    # config.lora.rank, and compare it with the values they hold already
    # (inputs * outputs each).
    ____
    ____
    ____
    ____
    ____
    ____


evaluate()

print("\n✓ Exercise 1 complete — SFT setup with LoRA + AdapterRegistry")
