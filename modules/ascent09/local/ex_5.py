# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT09 — Exercise 5: Inference Optimization and Quantization
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Implement key inference optimizations from scratch:
#   quantization (INT8 absmax and zero-point), KV cache management and
#   speculative decoding. Then see where OnnxBridge and InferenceServer
#   fit. No language model is loaded or timed here.
#
# TASKS:
#   1. Implement INT8 quantization (absmax and zero-point)
#   2. Learn what OnnxBridge exports, and estimate model file sizes
#   3. Implement KV cache manager with sliding window eviction
#   4. Implement speculative decoding (draft + verify)
#   5. Work out how batch size changes latency and throughput
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os
import time

import numpy as np
import polars as pl

from kailash_ml import ModelVisualizer, OnnxBridge
from kailash_ml.engines.inference_server import InferenceServer

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

# ── Data Loading ─────────────────────────────────────────────────────

loader = ASCENTDataLoader()
reports = loader.load("ascent09", "sg_company_reports.parquet")

print(f"=== SG Company Reports Dataset ===")
print(f"Shape: {reports.shape}")
print(f"Columns: {reports.columns}")
sample_texts = reports.select("text").head(10).to_series().to_list()
print(f"Sample text length: {len(sample_texts[0])} chars")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Implement INT8 quantization from scratch
# ══════════════════════════════════════════════════════════════════════
# Quantization cuts memory 2-4x and enables integer arithmetic acceleration.
# Absmax: scale = max(|W|) / 127,  W_int8 = round(W / scale)
# Zero-point: scale = (max - min) / 255,  zero_point = round(-min / scale)

rng = np.random.default_rng(42)


def quantize_absmax(weights: np.ndarray) -> dict:
    """Absmax (symmetric) quantization to INT8.

    Maps [-absmax, absmax] -> [-127, 127]
    scale = absmax / 127
    """
    # TODO: Compute absmax, derive scale, quantize to int8, dequantize back
    # Hint: absmax = np.max(np.abs(weights)), scale = absmax / 127.0
    #   quantized = np.clip(np.round(weights / scale), -127, 127).astype(np.int8)
    #   dequantized = quantized.astype(np.float32) * scale
    absmax = ____
    scale = ____
    quantized = ____
    dequantized = ____

    return {
        "quantized": quantized,
        "dequantized": dequantized,
        "scale": scale,
        "absmax": absmax,
    }


def quantize_zero_point(weights: np.ndarray) -> dict:
    """Zero-point (asymmetric) quantization to INT8.

    Maps [min, max] -> [0, 255]
    scale = (max - min) / 255,  zero_point = round(-min / scale)
    """
    # TODO: Compute w_min/w_max, scale, zero_point, quantize to uint8, dequantize
    # Hint: scale = (w_max - w_min) / 255.0
    #   zero_point = np.clip(int(np.round(-w_min / scale)), 0, 255)
    #   quantized = np.clip(np.round(weights / scale) + zero_point, 0, 255).astype(np.uint8)
    #   dequantized = (quantized.astype(np.float32) - zero_point) * scale
    w_min, w_max = ____
    scale = ____
    zero_point = ____
    quantized = ____
    dequantized = ____

    return {
        "quantized": quantized,
        "dequantized": dequantized,
        "scale": scale,
        "zero_point": zero_point,
    }


def compute_quantization_error(original: np.ndarray, dequantized: np.ndarray) -> dict:
    """Compute quantization error metrics."""
    # TODO: Compute MSE, max error, SQNR (dB), and relative error
    # Hint: error = original - dequantized
    #   mse = float(np.mean(error**2))
    #   max_err = float(np.max(np.abs(error)))
    #   signal_power = float(np.mean(original**2))
    #   sqnr_db = 10 * np.log10(signal_power / max(mse, 1e-20))
    #   relative_error = float(np.sqrt(mse) / max(np.sqrt(signal_power), 1e-10))
    error = ____
    mse = ____
    max_err = ____
    signal_power = ____
    sqnr_db = ____

    return {
        "mse": mse,
        "max_error": max_err,
        "sqnr_db": sqnr_db,
        "relative_error": ____,
    }


# Test on simulated weight matrices
W_normal = rng.standard_normal((1024, 1024)).astype(np.float32) * 0.02
W_relu = np.maximum(0, rng.standard_normal((1024, 1024)).astype(np.float32) * 0.02)

print(f"\n=== INT8 Quantization ===")
for name, W in [("Normal weights", W_normal), ("ReLU-activated", W_relu)]:
    abs_result = quantize_absmax(W)
    zp_result = quantize_zero_point(W)

    abs_err = compute_quantization_error(W, abs_result["dequantized"])
    zp_err = compute_quantization_error(W, zp_result["dequantized"])

    print(f"\n  {name} {W.shape}:")
    print(f"    Original: {W.nbytes / 1024:.0f} KB (FP32)")
    print(f"    INT8:     {W.size / 1024:.0f} KB (4x reduction)")
    print(f"")
    print(f"    {'Metric':<20} {'Absmax':>12} {'Zero-Point':>12}")
    print(f"    {'-' * 44}")
    print(f"    {'MSE':<20} {abs_err['mse']:>12.2e} {zp_err['mse']:>12.2e}")
    print(
        f"    {'Max error':<20} {abs_err['max_error']:>12.2e} {zp_err['max_error']:>12.2e}"
    )
    print(
        f"    {'SQNR (dB)':<20} {abs_err['sqnr_db']:>12.1f} {zp_err['sqnr_db']:>12.1f}"
    )

model_params = 1_100_000_000
print(f"\n  Memory Savings by Precision:")
for dtype, bytes_per, label in [
    ("FP32", 4, "Full precision"),
    ("FP16/BF16", 2, "Half precision"),
    ("INT8", 1, "8-bit quantized"),
    ("INT4", 0.5, "4-bit quantized (NF4/GPTQ)"),
]:
    size_gb = model_params * bytes_per / (1024**3)
    print(f"    {dtype:<10} {size_gb:>6.2f} GB  ({label})")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: What OnnxBridge exports, and estimated file sizes
# ══════════════════════════════════════════════════════════════════════

# TODO: Create an OnnxBridge instance
bridge = ____

print(f"\n=== OnnxBridge Export ===")
print(f"  OnnxBridge converts trained models to ONNX, a file format that many")
print(f"  programs can run.")
print(f"")
print(f"  Export API (not async; the framework is 'sklearn' or 'lightgbm'):")
print(f"    result = bridge.export(model, 'sklearn', output_path=Path('model.onnx'),")
print(f"                           n_features=200)")
print(f"    # result.success, result.onnx_path, result.model_size_bytes")
print(f"")
print(f"  Validation API (compares the ONNX file with the original model):")
print(f"    check = bridge.validate(model, result.onnx_path, sample_input)")
print(f"    # check.valid, check.max_diff")
print(f"")
print(f"  You ran a real export in Module 8, Exercise 8. This bridge does not export")
print(f"  language models and does not change the precision of the weights.")
print(f"")
print(f"  Estimated weight sizes for a language model with 1.1B parameters:")
for dtype, factor, label in [
    ("FP32", 4.0, "FP32 (4 bytes each)"),
    ("FP16", 2.0, "FP16 (2 bytes each)"),
    ("INT8", 1.0, "INT8 (1 byte each)"),
]:
    size_gb = model_params * factor / (1024**3)
    print(f"    {label:<25} ~{size_gb:.1f} GB")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Implement KV cache manager with sliding window eviction
# ══════════════════════════════════════════════════════════════════════
# KV cache grows linearly with sequence length.
# Sliding window limits it to W most recent tokens: O(n) -> O(W).


class KVCacheManager:
    """KV cache with sliding window eviction."""

    def __init__(
        self,
        n_layers: int,
        n_heads: int,
        d_head: int,
        window_size: int,
        dtype: np.dtype = np.float16,
    ):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_head = d_head
        self.window_size = window_size
        self.dtype = dtype

        # TODO: Pre-allocate circular cache buffer
        # Hint: np.zeros with shape = (n_layers, 2, n_heads, window_size, d_head)
        #   and dtype=dtype; the 2 is for K and V
        self.cache = ____
        self.position = 0
        self.length = 0

    def add_token(self, layer: int, key: np.ndarray, value: np.ndarray):
        """Add a new KV pair for one token at the specified layer."""
        # TODO: Write key/value at circular position
        # Hint: write_pos = self.position % self.window_size
        #   self.cache[layer, 0, :, write_pos, :] = key
        #   self.cache[layer, 1, :, write_pos, :] = value
        write_pos = ____
        ____
        ____

    def step(self):
        """Advance the position counter after all layers have written."""
        # TODO: Increment position and update length (capped at window_size)
        ____
        ____

    def get_kv(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        """Retrieve current K, V cache for a layer."""
        if self.length < self.window_size:
            # TODO: Cache not yet full: take the first self.length positions, such as
            #   self.cache[layer, 0, :, : self.length, :] for the keys (1 for values)
            keys = ____
            values = ____
        else:
            # TODO: Circular buffer full -- reorder from oldest to newest
            # Hint: start = self.position % self.window_size
            #   indices = [(start + i) % self.window_size for i in range(self.window_size)]
            #   keys = self.cache[layer, 0][:, indices, :]  (use 1 for values)
            # Pick the layer first, as shown. With everything in one pair of
            # brackets, NumPy would move the token axis to the front.
            start = ____
            indices = ____
            keys = ____
            values = ____
        return keys, values

    @property
    def memory_bytes(self) -> int:
        """Current memory usage in bytes."""
        # TODO: Return total bytes used by self.cache
        return ____

    @property
    def memory_mb(self) -> float:
        return self.memory_bytes / (1024**2)

    def utilization(self) -> float:
        """Fraction of cache capacity in use."""
        # TODO: Return length / window_size
        return ____


n_layers = 32
n_heads = 32
d_head = 128
window_size = 4096

cache = KVCacheManager(n_layers, n_heads, d_head, window_size, dtype=np.float16)

print(f"\n=== KV Cache Manager ===")
print(f"  Config: {n_layers} layers, {n_heads} heads, d_head={d_head}")
print(f"  Window size: {window_size} tokens")
print(f"  Total cache memory: {cache.memory_mb:.1f} MB")
print(f"  Bytes per token: {2 * n_layers * n_heads * d_head * 2:,}")

for step in range(100):
    for layer in range(n_layers):
        k = rng.standard_normal((n_heads, d_head)).astype(np.float16)
        v = rng.standard_normal((n_heads, d_head)).astype(np.float16)
        cache.add_token(layer, k, v)
    cache.step()

print(
    f"  After 100 tokens: length={cache.length}, utilization={cache.utilization():.2%}"
)

keys, values = cache.get_kv(0)
print(f"  Layer 0 KV shape: keys={keys.shape}, values={values.shape}")

# The window above is never full, so nothing was dropped. A tiny cache shows it:
# it keeps 4 tokens, and we add 6. Token t stores the number t.
small = KVCacheManager(n_layers=1, n_heads=2, d_head=3, window_size=4)
for t in range(6):
    small.add_token(0, np.full((2, 3), t), np.full((2, 3), t))
    small.step()
small_keys, small_values = small.get_kv(0)
assert small_keys.shape == (2, 4, 3), "Expected (n_heads, window_size, d_head)"
assert small_keys[0, :, 0].tolist() == [2, 3, 4, 5], "Expected the last 4 tokens"
print(f"  Small cache (window 4) after 6 tokens keeps: {small_keys[0, :, 0].tolist()}")
print(f"  Tokens 0 and 1 were dropped, and the rest are in order.")

print(f"\n  Memory Comparison (32-layer, 32-head, d_head=128, FP16):")
print(f"    {'Seq Length':>12} {'Full Cache':>12} {'Window=4096':>12} {'Savings':>10}")
print(f"    {'-' * 48}")
for seq_len in [1024, 4096, 8192, 16384, 32768, 131072]:
    full_mb = 2 * n_layers * n_heads * d_head * 2 * seq_len / (1024**2)
    window_mb = cache.memory_mb
    savings = max(0, 1 - window_mb / full_mb) * 100
    print(
        f"    {seq_len:>12} {full_mb:>10.1f} MB {window_mb:>10.1f} MB {savings:>9.0f}%"
    )


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Implement speculative decoding (draft + verify)
# ══════════════════════════════════════════════════════════════════════
# Draft model proposes K tokens; target model verifies all K in one pass.
# Accept tokens left-to-right until first rejection — always get at least 1.


def simulate_speculative_decoding(
    n_tokens: int,
    draft_acceptance_rate: float = 0.7,
    draft_lookahead: int = 5,
    draft_latency_ms: float = 2.0,
    target_latency_ms: float = 30.0,
) -> dict:
    """Simulate speculative decoding throughput."""
    tokens_generated = 0
    total_time_ms = 0.0
    n_rounds = 0
    accepted_counts = []

    while tokens_generated < n_tokens:
        n_rounds += 1

        # TODO: Compute time for draft (K sequential) + target (1 verify pass)
        # Hint: draft_time = draft_lookahead * draft_latency_ms
        #   verify_time = target_latency_ms
        draft_time = ____
        verify_time = ____

        # TODO: Accept tokens until first rejection, always get at least 1 corrected
        # Hint: a draft token is accepted if rng.random() < draft_acceptance_rate
        #   tokens_this_round = accepted + 1
        accepted = 0
        for _ in range(draft_lookahead):
            if ____:
                accepted += 1
            else:
                break
        tokens_this_round = ____
        accepted_counts.append(accepted)

        tokens_generated += tokens_this_round
        total_time_ms += ____

    # TODO: Baseline: the target model alone needs target_latency_ms per token.
    #   speedup = baseline_time_ms / max(total_time_ms, 1)
    #   tokens_per_second = n_tokens / (total_time_ms / 1000), and baseline_tps is
    #   the same with baseline_time_ms
    baseline_time_ms = ____

    return {
        "tokens": min(tokens_generated, n_tokens),
        "rounds": n_rounds,
        "total_time_ms": total_time_ms,
        "baseline_time_ms": baseline_time_ms,
        "speedup": ____,
        "avg_accepted": float(np.mean(accepted_counts)),
        "tokens_per_second": ____,
        "baseline_tps": ____,
    }


print(f"\n=== Speculative Decoding ===")
print(f"  Draft model proposes K tokens, target verifies in one pass.")

print(f"\n  {'Accept Rate':>12} {'Lookahead':>10} {'Speedup':>10} {'Avg Accepted':>14}")
print(f"  {'-' * 48}")
for accept_rate in [0.5, 0.6, 0.7, 0.8, 0.9]:
    for lookahead in [3, 5, 8]:
        result = simulate_speculative_decoding(
            n_tokens=200,
            draft_acceptance_rate=accept_rate,
            draft_lookahead=lookahead,
        )
        if lookahead == 5:
            print(
                f"  {accept_rate:>12.0%} {lookahead:>10} "
                f"{result['speedup']:>9.2f}x {result['avg_accepted']:>14.1f}"
            )

typical = simulate_speculative_decoding(
    n_tokens=500,
    draft_acceptance_rate=0.75,
    draft_lookahead=5,
    draft_latency_ms=2.0,
    target_latency_ms=30.0,
)
print(f"\n  Example (75% acceptance, K=5, draft 2 ms, target 30 ms; made-up times):")
print(f"    Tokens: {typical['tokens']}")
print(f"    Rounds: {typical['rounds']} (vs {typical['tokens']} autoregressive steps)")
print(
    f"    Time: {typical['total_time_ms']:.0f} ms (vs {typical['baseline_time_ms']:.0f} ms baseline)"
)
print(f"    Speedup: {typical['speedup']:.2f}x")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: How batch size changes latency and throughput
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== InferenceServer ===")
print(f"  InferenceServer serves models from a ModelRegistry:")
print(f"    - warm_cache loads models early, so the first request is not slow")
print(f"    - predict_batch scores many records in one call")
print(f"")
print(f"  API pattern (we do not start a server here):")
print(f"    server = InferenceServer(model_registry, cache_size=5)")
print(f"    await server.warm_cache(['model_name'])")
print(f"    result = await server.predict(model_name='...', features={{...}})")

# The numbers below come from a simple formula, not from a real server: one request
# takes 30 ms, and each doubling of the batch adds 2 ms.
# TODO: Fill in the three formulas in the loop
# Hint: batch_latency = base_latency + overhead_per_doubling * np.log2(batch_size)
#   throughput = batch_size / (batch_latency / 1000)   (requests per second)
#   efficiency compares throughput with the ideal, where a bigger batch takes no
#   extra time: throughput / (batch_size * 1000 / base_latency) * 100
print(f"\n  Throughput vs Latency (from a simple formula):")
print(
    f"    {'Batch Size':>12} {'Latency (ms)':>14} {'Throughput':>14} {'Efficiency':>12}"
)
print(f"    {'-' * 55}")

for batch_size in [1, 2, 4, 8, 16, 32, 64]:
    base_latency = 30.0
    overhead_per_doubling = 2.0
    batch_latency = ____
    throughput = ____
    efficiency = ____

    print(
        f"    {batch_size:>12} {batch_latency:>12.1f} ms "
        f"{throughput:>12.0f} req/s {efficiency:>11.1f}%"
    )

print(f"\n=== Optimization Summary ===")
print(f"  Memory savings follow from the arithmetic above. Speedups are rough guide")
print(f"  figures, not measured here; they depend on the model and the hardware.")
print(f"  {'Technique':<30} {'Memory Saving':>15} {'Speedup':>10}")
print(f"  {'-' * 57}")
print(f"  {'INT8 quantization':<30} {'4x':>15} {'1.5-2x':>10}")
print(f"  {'INT4 quantization (NF4)':<30} {'8x':>15} {'2-3x':>10}")
print(f"  {'KV cache windowing':<30} {'O(W) vs O(n)':>15} {'1x':>10}")
print(f"  {'Speculative decoding':<30} {'1x':>15} {'2-3x':>10}")
print(f"  {'Batch inference':<30} {'1x':>15} {'4-8x':>10}")
print(f"  Do not multiply these: gains overlap when techniques are combined.")

print("\n=== Exercise 5 complete -- inference optimization and quantization ===")
