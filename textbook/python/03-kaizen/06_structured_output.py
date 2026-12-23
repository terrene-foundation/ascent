# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Kaizen / Structured Output
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Define structured output schemas for agent responses
# LEVEL: Advanced
# PARITY: Python-only — Rust uses response_schema module differently
# VALIDATES: Signature with typed OutputField, field types, BaseAgent with a
#            Signature
#
# Run: uv run python textbook/python/03-kaizen/06_structured_output.py
# ════════════════════════════════════════════════════════════════════════
"""

# Do not add "from __future__ import annotations" to a file with Signatures.
# It turns every field type into text, and the model is then told that all
# output fields are strings.

import os

from dotenv import load_dotenv

load_dotenv()

from kaizen import Signature, InputField, OutputField
from kaizen.core.base_agent import BaseAgent, BaseAgentConfig
from kaizen.core.structured_output import StructuredOutputGenerator

# ── 1. Typed output fields ──────────────────────────────────────────
# OutputField types describe the expected format. They are a request to the
# model, not a guarantee (see section 6).


class SentimentSignature(Signature):
    """Analyze the sentiment of the given text."""

    text: str = InputField(description="Text to analyze")
    sentiment: str = OutputField(description="One of: positive, negative, neutral")
    confidence: float = OutputField(description="Confidence score 0.0 to 1.0")
    keywords: str = OutputField(description="Comma-separated key phrases")


assert "sentiment" in SentimentSignature._signature_outputs
assert "confidence" in SentimentSignature._signature_outputs
assert "keywords" in SentimentSignature._signature_outputs

# ── 2. Multi-field structured output ────────────────────────────────
# Signatures can request complex structured responses.


class ExtractEntitiesSignature(Signature):
    """Extract named entities from text."""

    text: str = InputField(description="Text to process")
    context: str = InputField(description="Domain context", default="general")
    people: str = OutputField(description="JSON array of person names")
    organizations: str = OutputField(description="JSON array of org names")
    locations: str = OutputField(description="JSON array of locations")
    dates: str = OutputField(description="JSON array of dates mentioned")
    summary: str = OutputField(description="One-sentence summary")


assert len(ExtractEntitiesSignature._signature_outputs) == 5
assert len(ExtractEntitiesSignature._signature_inputs) == 2

# ── 3. Boolean/decision output ──────────────────────────────────────


class ModerationSignature(Signature):
    """Check if content violates guidelines."""

    content: str = InputField(description="Content to moderate")
    guidelines: str = InputField(description="Moderation guidelines")
    is_safe: bool = OutputField(description="True if content is safe")
    reason: str = OutputField(description="Explanation of decision")
    category: str = OutputField(description="Violation category if unsafe, else 'none'")


assert "is_safe" in ModerationSignature._signature_outputs

# ── 4. Signature for structured data extraction ─────────────────────


class InvoiceExtractionSignature(Signature):
    """Extract structured data from an invoice image or text."""

    invoice_text: str = InputField(description="Raw invoice text")
    vendor_name: str = OutputField(description="Name of the vendor")
    invoice_number: str = OutputField(description="Invoice number")
    total_amount: str = OutputField(
        description="Total amount as string (e.g., '1234.56')"
    )
    currency: str = OutputField(description="Currency code (e.g., 'SGD', 'USD')")
    line_items: str = OutputField(
        description="JSON array of {description, quantity, price}"
    )


assert len(InvoiceExtractionSignature._signature_outputs) == 5

# ── 5. Reading the declared types ───────────────────────────────────
# Each output field is a dictionary. Its "type" comes from the annotation.

assert SentimentSignature._signature_outputs["sentiment"]["type"] is str
assert SentimentSignature._signature_outputs["confidence"]["type"] is float
assert ModerationSignature._signature_outputs["is_safe"]["type"] is bool

# ── 6. Check the reply yourself ─────────────────────────────────────
# An agent checks that every output field is there. It does NOT check the
# types. A model can answer with the text "false" instead of False. Python
# treats any non-empty text as true, so "if reply['is_safe']" would let
# unsafe content through. validate_output() finds such replies.

bad_reply = {"is_safe": "false", "reason": "Contains a threat", "category": "threat"}
assert bool(bad_reply["is_safe"]) is True, "Danger: the text counts as true"

valid, errors = StructuredOutputGenerator.validate_output(
    bad_reply, ModerationSignature()
)
assert valid is False
assert errors == ["is_safe: Expected bool, got str"]


def may_publish(reply: dict) -> bool:
    """Say yes only for a valid reply that is really True."""
    is_valid, _ = StructuredOutputGenerator.validate_output(
        reply, ModerationSignature()
    )
    return is_valid and reply["is_safe"] is True


assert may_publish(bad_reply) is False
assert may_publish({}) is False, "A missing field is refused too"
assert may_publish({"is_safe": True, "reason": "Fine", "category": "none"}) is True

# ── 7. Pattern: Signature → Agent → Structured response ─────────────
# Attach a Signature to a BaseAgent. The names of the input fields become
# the arguments of run(). The result is a dictionary with one key for each
# output field.

config = BaseAgentConfig(
    llm_provider="mock",  # Offline provider. Use "openai", "anthropic", ...
    model=os.environ.get("DEFAULT_LLM_MODEL", "offline-demo"),
)
agent = BaseAgent(config=config, signature=SentimentSignature())

assert agent.signature.inputs == ["text"]
assert agent.signature.outputs == ["sentiment", "confidence", "keywords"]

# The agent's own check accepts a reply with the wrong types
moderator = BaseAgent(config=config, signature=ModerationSignature())
assert moderator._validate_signature_output(bad_reply) is True

# With a real provider and its API key:
#
#   result = agent.run(text="Kailash SDK is amazing!")
#   print(result["sentiment"])    # for example "positive"
#   print(result["confidence"])   # for example 0.95
#   print(result["keywords"])     # for example "Kailash SDK, amazing"
#
# We do not call run() here. The mock provider returns fixed text that does
# not match our output fields, so it would show nothing useful.

print("PASS: 03-kaizen/06_structured_output")
