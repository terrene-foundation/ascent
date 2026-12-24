# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT06 — Exercise 4: LoRA Adapter Merging and Evaluation
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Register SFT and DPO adapters, learn to merge an adapter into its
#   base model using AdapterMerger, and compare merged vs adapter-loaded
#   inference. Understand the adapter lifecycle: train → register → merge.
#   A real merge needs trained weights, so here we study the steps only.
#
# TASKS:
#   1. Register SFT and DPO adapters in AdapterRegistry
#   2. Learn what AdapterMerger does (LoRA merge into base model)
#   3. Understand merging strategies (TIES, DARE) conceptually
#   4. Compare adapter-loaded vs merged inference trade-offs
#   5. Manage adapter lifecycle: staging → production → merged
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

import polars as pl

from kailash_align import (
    AlignmentConfig,
    AlignmentPipeline,
    AdapterRegistry,
)
from kailash_align.config import SFTConfig, DPOConfig, LoRAConfig
from kailash_align.registry import AdapterSignature
from kailash_align.merge import AdapterMerger

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

base_model = os.environ.get("SFT_BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")


# ── Evaluation Dataset ────────────────────────────────────────────────

eval_prompts = [
    {
        "prompt": "What is the HDB resale flat application procedure in Singapore?",
        "category": "housing",
        "reference": (
            "The HDB resale process involves: (1) buyer gets an HDB Flat Eligibility (HFE) "
            "letter, seller registers an intent to sell, (2) seller grants an Option to "
            "Purchase, (3) buyer has 21 days to exercise it, (4) both submit the resale "
            "application, (5) HDB processes it in about 8 weeks, (6) completion appointment."
        ),
    },
    {
        "prompt": "Explain CPF contribution rates for Singapore employees aged 35-45.",
        "category": "cpf",
        "reference": (
            "For employees above 35 to 45, CPF contributions are: employer 17%, employee "
            "20%, total 37%. Allocation: OA 21%, SA 7%, MA 9% (approximate). Contributions "
            "apply to ordinary wages up to a monthly ceiling ($8,000 from January 2026) and "
            "additional wages up to an annual limit."
        ),
    },
    {
        "prompt": "How does MAS regulate AI systems used in financial services?",
        "category": "regulation",
        "reference": (
            "MAS published the FEAT principles in 2018 (Fairness, Ethics, Accountability, "
            "Transparency). They are guidance, not law. In October 2026 it issued Guidelines on "
            "AI Risk Management for all financial institutions, in effect in steps from October "
            "2027. They expect a responsible board, a list of all AI uses, and controls over the "
            "whole life cycle, such as testing, explainability, human oversight and monitoring."
        ),
    },
    {
        "prompt": "What is Singapore's SingPass MyInfo system and how does it work?",
        "category": "digital_gov",
        "reference": (
            "MyInfo is a government-managed personal data platform. Citizens store verified "
            "personal data once; services retrieve it with consent. Data includes NRIC details, "
            "income records, CPF balances, and property ownership. Authentication via SingPass "
            "with 2FA. Pre-fills forms for banking, insurance, and government applications."
        ),
    },
    {
        "prompt": "Explain the key differences between HDB BTO, SBF, and resale flats.",
        "category": "housing",
        "reference": (
            "BTO (Build-To-Order): new flats built to demand, 3-5 year wait, subsidised price. "
            "SBF (Sale of Balance Flats): unsold BTO flats, shorter wait, similar subsidy. "
            "Resale: existing flats on open market, immediate occupancy, market price + CPF grant "
            "if eligible. BTO/SBF require citizenship and income ceiling; resale has fewer restrictions."
        ),
    },
]

print(f"=== LoRA Adapter Merging Exercise ===")
print(f"Base model: {base_model}")
print(f"Evaluation prompts: {len(eval_prompts)}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Register SFT and DPO adapters in AdapterRegistry
# ══════════════════════════════════════════════════════════════════════


async def register_adapters():
    """Register SFT and DPO adapters (simulating output from Ex1 and Ex2)."""
    # TODO: Implement register_adapters.
    # 1. Create AdapterRegistry().
    # 2. Register an SFT adapter: AdapterSignature(base_model_id, adapter_type="lora",
    #    rank=16, alpha=32, target_modules=("q_proj","v_proj"), training_method="sft").
    #    Call registry.register_adapter(name="sg_domain_sft_v1",
    #    adapter_path="./sft_output/sg_domain_sft_v1", signature=sft_sig,
    #    training_metrics={"train_loss":0.42,"eval_loss":0.51}, tags=[...]).
    # 3. Register a DPO adapter with training_method="dpo",
    #    metrics {"train_loss":0.35,"eval_loss":0.43}. We did not train, so all
    #    these losses are made-up examples.
    # 4. List all adapters and print name, version, stage, merge_status.
    # 5. Return (registry, sft_adapter, dpo_adapter).
    ____
    ____
    ____
    ____
    ____
    ____

    return registry, sft_adapter, dpo_adapter


registry, sft_adapter, dpo_adapter = asyncio.run(register_adapters())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Demonstrate AdapterMerger (LoRA merge into base model)
# ══════════════════════════════════════════════════════════════════════
#
# AdapterMerger merges LoRA adapter weights INTO the base model:
#   W_merged = W_base + (alpha / rank) × B × A   (B, A are the LoRA matrices)
#
# After merging:
#   - No adapter loading overhead at inference time
#   - Model is a standard HuggingFace model (no PEFT dependency)
#   - Cannot un-merge (the adapter is baked in)
#   - Suitable for GGUF export and Ollama deployment
#
# Pipeline: train → register → [optional: evaluate] → merge → export → deploy


def demonstrate_merger():
    """Show the AdapterMerger calls. We have no trained adapter to merge."""
    # TODO: Implement demonstrate_merger.
    # merger = AdapterMerger(adapter_registry=registry).
    # Print the merge equation (W_merged = W_base + (alpha / rank) x B x A), the SDK API
    # (merger.merge("sg_domain_sft_v1")), the convenience function pattern,
    # and the merge lifecycle states: separate → merged → exported.
    ____
    ____
    ____
    ____

    return merger


merger = demonstrate_merger()


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Merging strategies — conceptual overview
# ══════════════════════════════════════════════════════════════════════
#
# Multi-adapter merging strategies (not in SDK — research frontier):
#
# TIES (TrIm, Elect Sign and Merge):
#   1. Trim: zero out low-magnitude delta weights per adapter
#   2. Elect sign: for each weight, keep the sign with the larger total size
#   3. Merge: average only the values that have the kept sign
#   Key parameter: density (fraction kept after trimming)
#
# DARE (Drop And REscale):
#   1. Drop: randomly zero out delta weights with probability p
#   2. Rescale: multiply remaining by 1/(1-p) to preserve expectation
#   Simpler than TIES but often competitive
#
# Linear merge: W_merged = α·W_adapter1 + (1-α)·W_adapter2
#   Simplest approach; works when adapters are similar

# TODO: Print the conceptual overview of multi-adapter merging strategies.
# Explain: single-adapter merge (SDK), TIES, DARE, and linear merge.
# Describe when multi-adapter merge matters and the current production pattern.
____


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Compare adapter-loaded vs merged inference
# ══════════════════════════════════════════════════════════════════════

# TODO: Print a comparison table of adapter-loaded vs merged inference.
# Rows: inference latency, memory overhead, flexibility, PEFT dependency,
# GGUF export, Ollama deployment, un-merge possible, multi-adapter support.
____
____
____


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Adapter lifecycle management
# ══════════════════════════════════════════════════════════════════════


async def demonstrate_lifecycle():
    """Show the full adapter lifecycle: staging → production → merged."""
    # TODO: Implement demonstrate_lifecycle.
    # 1. await registry.promote("sg_domain_sft_v1",
    #    version=str(sft_adapter.version), stage="production").
    # 2. promoted = await registry.get_adapter("sg_domain_sft_v1"). Print its stage
    #    and merge_status.
    # 3. Print the 6-step full lifecycle: Train → Register → Stage → Merge → Export → Deploy.
    # 4. List all adapters and print their stage and merge_status.
    ____
    ____
    ____
    ____
    ____
    ____


asyncio.run(demonstrate_lifecycle())

# TODO: Print the 4 key takeaways:
# 1. AdapterMerger merge equation and benefits.
# 2. Adapter lifecycle states in AdapterRegistry.
# 3. Multi-adapter merging (TIES/DARE) is research, not yet in SDK.
# 4. AdapterRegistry as the one place that records every adapter.
____

print("\n✓ Exercise 4 complete — LoRA adapter merging with AdapterMerger")
