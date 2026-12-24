# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT09 — Exercise 1: LoRA Internals and Rank Selection
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Derive LoRA from first principles — implement low-rank
#   decomposition, LoRA forward pass, and rank selection heuristics.
#   Then set up AlignmentPipeline with the same LoRA settings. We stop at
#   the configuration: the installed kailash-align (0.3.1) cannot train with
#   the installed trl (1.0.0), the library that does the training.
#
# TASKS:
#   1. Implement low-rank matrix decomposition (SVD-based)
#   2. Measure reconstruction error vs rank vs parameter count
#   3. Implement LoRA forward pass from scratch
#   4. Use AlignmentPipeline with LoRAConfig at multiple ranks
#   5. Implement rank selector heuristic (stable rank)
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os

import numpy as np
import polars as pl

from kailash_align import AlignmentConfig, AlignmentPipeline, AdapterRegistry
from kailash_align.config import SFTConfig, LoRAConfig
from kailash_align.registry import AdapterSignature

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

base_model = os.environ.get("SFT_BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# ── Data Loading ─────────────────────────────────────────────────────

loader = ASCENTDataLoader()
reports = loader.load("ascent09", "sg_company_reports.parquet")

print(f"=== SG Company Reports Dataset ===")
print(f"Shape: {reports.shape}")
print(f"Columns: {reports.columns}")
print(reports.head(3))


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Implement low-rank matrix decomposition from scratch (SVD)
# ══════════════════════════════════════════════════════════════════════
# Full fine-tuning updates W directly: W' = W + delta_W
# LoRA assumes that a low-rank delta_W is good enough for fine-tuning.
# Factor delta_W = B @ A where B in R^{d x r}, A in R^{r x k}, r << min(d, k)

rng = np.random.default_rng(42)

# TODO: d_model = 512 and d_input = 512. W_pretrained is a d_model x d_input
#   matrix from rng.standard_normal(...), as np.float32.
d_model = ____
d_input = ____
W_pretrained = ____

# We make up a fine-tuning update that is close to rank 8, plus a little noise.
# A real update comes from training, and its rank is not known in advance.
true_rank = 8
low_rank_part = rng.standard_normal((d_model, true_rank)) @ rng.standard_normal(
    (true_rank, d_input)
)
noise = rng.standard_normal((d_model, d_input))
# TODO: delta_W = low_rank_part / sqrt(true_rank) * 0.01 + noise * 0.001, as np.float32
delta_W = ____


def low_rank_decomposition(
    matrix: np.ndarray, rank: int
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose matrix into B @ A using truncated SVD.

    Args:
        matrix: (d, k) matrix to decompose
        rank: target rank r

    Returns:
        B: (d, r) matrix, A: (r, k) matrix such that matrix ≈ B @ A
    """
    # TODO: Compute SVD: U, S, Vt = np.linalg.svd(matrix, full_matrices=False)
    # Truncate to rank r, split singular values between B and A:
    #   sqrt_S = np.sqrt(S[:rank])
    #   B = U[:, :rank] * sqrt_S[np.newaxis, :]
    #   A = sqrt_S[:, np.newaxis] * Vt[:rank, :]
    ____
    ____
    ____
    ____
    ____
    ____
    return ____, ____


# TODO: Decompose delta_W at each rank and rebuild it as B @ A.
#   relative_error = norm(delta_W - reconstructed) / norm(delta_W), using
#   np.linalg.norm(..., "fro"). params = rank * (d_model + d_input).
for rank in [1, 4, 8, 16, 32, 64]:
    B, A = ____
    reconstructed = ____
    relative_error = ____
    print(f"  Rank {rank:>3}: relative error={relative_error:.6f}, params={____}")

print("\nThe error falls sharply up to rank 8, the rank we built in, then flattens.")

# TODO: Decompose at full rank, min(d_model, d_input). Then compare delta_W with
#   B_full @ A_full, using atol=1e-4 (float32 rounds, so a tiny gap is normal)
B_full, A_full = ____
assert np.allclose(____), "Full rank should reconstruct exactly"
print("\nFull-rank reconstruction verified.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Measure reconstruction error as function of rank
# ══════════════════════════════════════════════════════════════════════

# TODO: full_params = d_model * d_input. For each rank r, compute the relative
#   error as in Task 1, lora_params = r * (d_model + d_input), and the saving
#   1.0 - lora_params / full_params
ranks = list(range(1, 65))
errors = []
param_counts = []
param_savings = []
full_params = ____

for r in ranks:
    B, A = ____
    recon_error = ____
    lora_params = ____
    errors.append(____)
    param_counts.append(____)
    param_savings.append(____)

# TODO: SVD spectrum analysis: how much of the total each singular value holds
# Hint: np.linalg.svd(delta_W, compute_uv=False) -> singular values
#   cumulative_energy = np.cumsum(S**2) / np.sum(S**2)
____
cumulative_energy = ____

print(f"\n=== Singular Value Energy Distribution ===")
for pct in [0.90, 0.95, 0.99, 0.999]:
    # TODO: rank_needed = int(np.searchsorted(cumulative_energy, pct)) + 1
    #   savings = 1.0 - rank_needed * (d_model + d_input) / full_params
    rank_needed = ____
    savings = ____
    print(
        f"  {pct*100:.1f}% energy at rank {rank_needed:>3} ({savings*100:.1f}% savings)"
    )

print("  The last 0.1% is mostly noise. Keeping it needs so high a rank that B and A")
print("  hold more numbers than the full matrix, so the saving is negative.")

# TODO: Build summary DataFrame with ranks [4, 8, 16, 32, 64].
#   Each list has 5 values. errors[0] belongs to rank 1, so rank 4 is errors[3].
#   param_savings_pct is param_savings * 100.
results_df = pl.DataFrame(
    {
        "rank": ____,
        "relative_error": ____,
        "param_count": ____,
        "param_savings_pct": ____,
    }
)
print(f"\n=== Rank vs Error vs Parameters ===")
print(results_df)


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Implement LoRA forward pass from scratch
# ══════════════════════════════════════════════════════════════════════
# LoRA: h = W_0 @ x + (B @ A) @ x * (alpha / r)
# During training, only B and A are updated; W_0 is frozen.


class LoRALinear:
    """LoRA-augmented linear layer (from-scratch implementation).

    Original: h = W @ x
    LoRA:     h = W @ x + (B @ A) @ x * (alpha / r)
    """

    def __init__(self, W: np.ndarray, rank: int, alpha: float = 1.0):
        # TODO: Store frozen W copy, rank, alpha
        self.W = ____
        self.rank = ____
        self.alpha = ____
        d_out, d_in = W.shape
        # TODO: B = zeros of shape (d_out, rank), so the change is 0 at the start.
        #   A = rng.standard_normal((rank, d_in)) * np.sqrt(2.0 / d_in).
        #   Make both np.float32. scaling = alpha / rank.
        self.B = ____
        self.A = ____
        self.scaling = ____

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass: h = W @ x + B @ A @ x * (alpha / r)."""
        # TODO: return self.W @ x plus (self.B @ self.A) @ x * self.scaling
        ____

    @property
    def trainable_params(self) -> int:
        # TODO: the number of values in B plus the number in A (use .size)
        return ____

    @property
    def total_params(self) -> int:
        # TODO: the number of values in W plus trainable_params
        return ____

    def merge(self) -> np.ndarray:
        """Merge LoRA weights: W' = W + B @ A * scaling."""
        return ____


# TODO: x = one random input column of shape (d_input, 1), as np.float32;
#   lora_layer = LoRALinear(W_pretrained, rank=16, alpha=32.0)
x = ____
lora_layer = ____

# TODO: h_base = W_pretrained @ x; h_lora = lora_layer.forward(x)
h_base = ____
h_lora = ____
assert np.allclose(h_base, h_lora, atol=1e-6), "At init, LoRA should not change output"

print(f"\n=== LoRA Layer (rank=16, alpha=32) ===")
print(f"  Trainable: {lora_layer.trainable_params:,} / {lora_layer.total_params:,}")
print(
    f"  Trainable fraction: {lora_layer.trainable_params / lora_layer.total_params:.4%}"
)

# TODO: Pretend that training changed B: random normal values of B's shape
#   * 0.01, as np.float32. Then run forward again, and print the largest
#   absolute difference between h_base and h_after.
lora_layer.B = ____
h_after = ____
print(f"  After B update: max|delta| = {____:.4f}")

# TODO: W_merged = lora_layer.merge(); h_merged = W_merged @ x
W_merged = ____
h_merged = ____
assert np.allclose(h_after, h_merged, atol=1e-4), "Merged should match forward"
print(f"  Merge verified.")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Use AlignmentPipeline with LoRAConfig at ranks 4, 16, 64
# ══════════════════════════════════════════════════════════════════════

rank_configs = {}

for rank in [4, 16, 64]:
    # TODO: alpha = rank * 2; create AlignmentConfig with method="sft",
    #   base_model_id=base_model,
    #   LoRAConfig(rank=rank, alpha=alpha, dropout=0.05,
    #              target_modules=("q_proj", "v_proj")),
    #   SFTConfig(num_train_epochs=3, per_device_train_batch_size=4,
    #             learning_rate=2e-4, max_seq_length=512),
    #   experiment_dir=f"./sft_rank_{rank}"
    alpha = ____
    config = AlignmentConfig(
        method=____,
        base_model_id=____,
        lora=LoRAConfig(____),
        sft=SFTConfig(____),
        experiment_dir=____,
    )
    rank_configs[rank] = config

    # TinyLlama has 22 layers. In each one, q_proj maps 2048 inputs to 2048
    # outputs, and v_proj maps 2048 inputs to 256 outputs.
    # A has rank x inputs values and B has outputs x rank values.
    # TODO: lora_params = 22 * rank * (q_proj inputs + outputs + v_proj inputs + outputs)
    lora_params = ____
    total_model_params = 1_100_000_000
    print(
        f"  Rank {rank}: {lora_params:,} params ({lora_params/total_model_params:.4%})"
    )

print(f"\n=== AlignmentPipeline API Demo ===")
registry = AdapterRegistry()
for rank, config in rank_configs.items():
    # TODO: AlignmentPipeline(config, adapter_registry=registry)
    pipeline = ____
    print(f"  Pipeline: method={config.method}, rank={config.lora.rank}")

print(f"\nThe training call. It does not run with the installed versions, because")
print(f"kailash-align 0.3.1 passes settings that trl 1.0.0 no longer accepts:")
print(f"  result = await pipeline.train(dataset=..., adapter_name='...')")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Implement rank selector heuristic (stable rank)
# ══════════════════════════════════════════════════════════════════════
# Stable rank: r_stable(W) = ||W||_F^2 / ||W||_2^2


def stable_rank(W: np.ndarray) -> float:
    """stable_rank(W) = sum(sigma_i^2) / sigma_max^2"""
    # TODO: S = np.linalg.svd(W, compute_uv=False); fro_sq = sum of S squared;
    #   spectral_sq = the first (largest) value of S, squared; return
    #   fro_sq / max(spectral_sq, 1e-10)
    ____
    ____
    ____
    return ____


def recommend_lora_rank(W: np.ndarray, budget_fraction: float = 0.0625) -> dict:
    """Recommend a LoRA rank: stable rank, rounded up to a power of 2, within a budget."""
    d, k = W.shape
    # TODO: sr = stable_rank(W)
    sr = ____
    # TODO: max_rank_budget = int(budget_fraction * d * k / (d + k))
    max_rank_budget = ____
    # TODO: rank_from_stable = sr rounded up to a whole number: int(np.ceil(sr))
    rank_from_stable = ____
    # TODO: the next power of 2: 2 ** int(np.ceil(np.log2(rank_from_stable)))
    recommended = ____
    # TODO: the smaller of recommended and max_rank_budget, but at least 1
    recommended = ____

    return {
        "stable_rank": sr,
        "rank_from_stable": rank_from_stable,
        "max_rank_budget": max_rank_budget,
        "recommended_rank": recommended,
        "dimensions": (d, k),
    }


# TODO: Build three 512 x 512 matrices and call recommend_lora_rank on each:
#   W_random: random normal values
#   W_lowrank: a random 512 x 8 matrix @ a random 8 x 512 matrix
#   W_identity: np.eye(512) + random normal values * 0.01
print(f"\n=== Rank Selection Heuristic ===")
W_random = ____
rec_random = ____
print(
    f"  Random: stable_rank={rec_random['stable_rank']:.1f}, recommended={rec_random['recommended_rank']}"
)

W_lowrank = ____
rec_lowrank = ____
print(
    f"  Low-rank: stable_rank={rec_lowrank['stable_rank']:.1f}, recommended={rec_lowrank['recommended_rank']}"
)

W_identity = ____
rec_identity = ____
print(
    f"  Identity: stable_rank={rec_identity['stable_rank']:.1f}, recommended={rec_identity['recommended_rank']}"
)

print(f"\n  Stable rank estimates how many directions matter in a matrix.")
print(f"  For the low-rank matrix a small LoRA rank is enough; for the other two")
print(f"  the budget sets the limit.")
print(f"  This is a rough guide. What LoRA must fit is the change delta_W, which you")
print(f"  only know after training. In practice, start at rank 8 or 16 and test.")

print("\n=== Exercise 1 complete ===")
