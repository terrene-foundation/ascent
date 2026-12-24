# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT08 — Exercise 4: Sequence Models — RNNs and LSTMs
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Understand sequence modeling with RNNs and LSTMs: vanishing
#   gradients and gating mechanisms. The cells keep their random starting
#   weights; nothing is trained in this exercise.
#
# TASKS:
#   1. Implement vanilla RNN cell forward pass
#   2. Demonstrate vanishing gradient problem
#   3. Implement LSTM cell with gates (forget, input, output)
#   4. Build a bidirectional LSTM
#   5. Compare RNN vs LSTM gradient flow with ModelVisualizer
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import math
import random
import re
from collections import Counter

import polars as pl

from kailash_ml import DataExplorer, ModelVisualizer

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

loader = ASCENTDataLoader()
df = loader.load("ascent08", "sg_product_reviews.parquet")

explorer = DataExplorer()
summary = asyncio.run(explorer.profile(df))
print(f"=== Dataset: {df.height} reviews, columns: {df.columns} ===")
print(summary)


def tokenize(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


corpus = df.select("review_text").to_series().to_list()
word_counts = Counter(tok for t in corpus for tok in tokenize(t))
vocab = ["<pad>", "<unk>"] + [w for w, c in word_counts.most_common(2000) if c >= 2]
word_to_idx = {w: i for i, w in enumerate(vocab)}
vocab_size = len(vocab)
print(f"Vocabulary: {vocab_size} words")


def tanh(x: float) -> float:
    return math.tanh(x)


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Vanilla RNN cell forward pass
# ══════════════════════════════════════════════════════════════════════


class RNNCell:
    """Vanilla RNN: h_t = tanh(W_xh*x + W_hh*h_{t-1} + b)."""

    def __init__(self, input_dim: int, hidden_dim: int):
        self.hidden_dim = hidden_dim
        scale = 1.0 / math.sqrt(hidden_dim)
        # Each weight matrix is a list of rows. "input_dim x hidden_dim" means
        # input_dim rows, each a list of hidden_dim values from random.gauss(0, scale).
        # TODO: initialise W_xh (input_dim x hidden_dim) with Gaussian(0, scale)
        self.W_xh = ____
        # TODO: initialise W_hh (hidden_dim x hidden_dim) with Gaussian(0, scale)
        self.W_hh = ____
        # TODO: initialise bias b_h as zeros
        self.b_h = ____

    def forward(self, x: list[float], h_prev: list[float]) -> list[float]:
        """h_t[j] = tanh(b_h[j] + sum_k x[k]*W_xh[k][j] + sum_k h_prev[k]*W_hh[k][j])."""
        # TODO: h_new starts as hidden_dim zeros; loop over the units j, add up
        #       the terms in the docstring formula, and store tanh(...) in h_new[j]
        h_new = ____
        ____
        ____
        ____
        ____
        return h_new

    def forward_sequence(self, sequence: list[list[float]]) -> list[list[float]]:
        """Process a full sequence, return all hidden states."""
        # TODO: h starts as hidden_dim zeros and hidden_states as an empty list;
        #       loop over sequence: h = self.forward(x_t, h), then append h
        h = ____
        hidden_states = ____
        ____
        return hidden_states


input_dim, hidden_dim = 10, 8
rnn = RNNCell(input_dim, hidden_dim)
demo_seq = [[random.gauss(0, 1) for _ in range(input_dim)] for _ in range(5)]
states = rnn.forward_sequence(demo_seq)

print(f"\nRNN: input={input_dim}, hidden={hidden_dim}")
for t, h in enumerate(states):
    norm = math.sqrt(sum(v * v for v in h))
    print(f"  t={t}: ||h||={norm:.4f}, h[:3]={[f'{v:.3f}' for v in h[:3]]}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Demonstrate vanishing gradient problem
# ══════════════════════════════════════════════════════════════════════


def measure_gradient_flow(cell, seq_len: int) -> list[float]:
    """Sensitivity of final output to each input time step via perturbation."""
    epsilon = 1e-5
    # TODO: build seq_len rows of input_dim values from random.gauss(0, 0.5)
    sequence = ____
    # TODO: states = cell.forward_sequence(sequence); final_output = sum(states[-1])
    ____
    ____

    sensitivities = []
    for t in range(seq_len):
        # TODO: copy every row of sequence, then add epsilon to index 0 of row t
        # TODO: run cell.forward_sequence on the copy, take the sum of its last
        #       state, and append |new_output - final_output| / epsilon to
        #       sensitivities
        ____
        ____
        ____
        ____
    return sensitivities


print(f"\n--- Vanishing Gradient ---")
for seq_len in [10, 25, 50]:
    g = measure_gradient_flow(rnn, seq_len)
    print(
        f"  len={seq_len}: grad[0]={g[0]:.6f}, grad[-1]={g[-1]:.6f}, ratio={g[0]/(g[-1]+1e-10):.2f}"
    )
print(f"\nEarly inputs have less influence: this is the vanishing gradient problem.")
print(f"At each step back, tanh slopes below 1 shrink the gradient again.")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: LSTM cell with gates
# ══════════════════════════════════════════════════════════════════════


class LSTMCell:
    """LSTM with forget, input, cell-candidate, and output gates."""

    def __init__(self, input_dim: int, hidden_dim: int):
        self.hidden_dim = hidden_dim
        scale = 1.0 / math.sqrt(hidden_dim)
        combined = input_dim + hidden_dim
        # TODO: initialise W_f, W_i, W_c, W_o as (combined x hidden_dim) Gaussian(0, scale)
        self.W_f = ____
        self.W_i = ____
        self.W_c = ____
        self.W_o = ____
        # TODO: forget-gate bias starts at 1.0 (remember by default); others 0.0
        self.b_f = ____
        self.b_i = ____
        self.b_c = ____
        self.b_o = ____

    def _gate(
        self, combined: list[float], W: list[list[float]], b: list[float], activation
    ) -> list[float]:
        return [
            activation(b[j] + sum(combined[k] * W[k][j] for k in range(len(combined))))
            for j in range(self.hidden_dim)
        ]

    def forward(
        self, x: list[float], h_prev: list[float], c_prev: list[float]
    ) -> tuple[list[float], list[float]]:
        """Single LSTM step: forget→input→cell→output gates → (h_t, c_t)."""
        combined = x + h_prev
        # Each gate is self._gate(combined, its W, its b, sigmoid or tanh)
        # TODO: forget gate f_t with sigmoid
        f_t = ____
        # TODO: input gate i_t with sigmoid
        i_t = ____
        # TODO: candidate cell c_hat with tanh
        c_hat = ____
        # TODO: output gate o_t with sigmoid
        o_t = ____
        # TODO: c_t = f_t * c_prev + i_t * c_hat (elementwise)
        c_t = ____
        # TODO: h_t = o_t * tanh(c_t) (elementwise)
        h_t = ____
        return h_t, c_t

    def forward_sequence(self, sequence: list[list[float]]) -> list[list[float]]:
        h, c = [0.0] * self.hidden_dim, [0.0] * self.hidden_dim
        states = []
        for x_t in sequence:
            h, c = self.forward(x_t, h, c)
            states.append(h[:])
        return states


lstm = LSTMCell(input_dim, hidden_dim)
lstm_states = lstm.forward_sequence(demo_seq)
print(f"\nLSTM: {input_dim}→{hidden_dim}")
for t, h in enumerate(lstm_states):
    print(f"  t={t}: ||h||={math.sqrt(sum(v*v for v in h)):.4f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Bidirectional LSTM
# ══════════════════════════════════════════════════════════════════════


class BiLSTM:
    """Forward + backward LSTM, concatenated at each position."""

    def __init__(self, input_dim: int, hidden_dim: int):
        self.forward_lstm = LSTMCell(input_dim, hidden_dim)
        self.backward_lstm = LSTMCell(input_dim, hidden_dim)
        self.hidden_dim = hidden_dim

    def forward_sequence(self, sequence: list[list[float]]) -> list[list[float]]:
        """Concatenate [forward; backward] hidden states."""
        # TODO: forward pass through forward_lstm
        fwd_states = ____
        # TODO: run backward_lstm on sequence[::-1], then reverse its output
        bwd_states = ____
        # TODO: concatenate f+b at each time step
        return ____


bilstm = BiLSTM(input_dim, hidden_dim)
bi_states = bilstm.forward_sequence(demo_seq)
print(f"\nBiLSTM output dim: {len(bi_states[0])} (2×{hidden_dim})")
print(f"Forward: left context | Backward: right context")
print(f"To classify text, these states would feed a classifier, and all the")
print(f"weights would be trained together. We stop at the forward pass here.")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Compare RNN vs LSTM gradient flow
# ══════════════════════════════════════════════════════════════════════

# A new LSTM has forget-gate bias 1, so its forget gate starts near
# sigmoid(1) = 0.73: some memory is lost at every step. Training can push the
# gate towards 1. We copy that here by setting the bias to 5 (sigmoid(5) = 0.99).
lstm_open = LSTMCell(input_dim, hidden_dim)
lstm_open.b_f = [5.0] * hidden_dim

rnn_grads = measure_gradient_flow(rnn, 50)
lstm_grads = measure_gradient_flow(lstm, 50)
open_grads = measure_gradient_flow(lstm_open, 50)

print(f"\n--- Gradient Flow (seq_len=50) ---")
print(f"  {'t':<6} {'RNN':<14} {'LSTM (new)':<14} {'LSTM (gate near 1)'}")
for t in [0, 10, 25, 40, 49]:
    print(f"  {t:<6} {rnn_grads[t]:<14.8f} {lstm_grads[t]:<14.8f} {open_grads[t]:.8f}")

# TODO: instantiate ModelVisualizer
viz = ____
fig = viz.training_history(
    metrics={
        "RNN": rnn_grads,
        "LSTM (new)": lstm_grads,
        "LSTM (gate near 1)": open_grads,
    },
    x_label="Position in the sequence",
    y_label="Influence on the final output",
)
fig.update_layout(title="Influence of each input on the final output")
fig.write_html("ex4_gradient_flow.html")
print("\nChart saved: ex4_gradient_flow.html (open it in a browser)")
print(f"\nEach model gets its own random sequence, so look at the overall pattern.")
print(f"The new LSTM usually fades more slowly than the RNN, but it still fades.")
print(f"With the forget gate near 1, early inputs keep far more influence:")
print(f"the cell state carries them forward almost unchanged.")

print("\n✓ Exercise 4 complete — RNN/LSTM cells, vanishing gradients, BiLSTM")
