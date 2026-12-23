# Chapter 6: Structured Output

## Overview

LLM agents need to return more than free-form text -- they need structured responses that other code can use. Kailash Kaizen's `Signature` class lets you declare typed `OutputField` definitions that ask the model for a certain format. The model does not always follow it, so this chapter also shows how to check a reply. This chapter covers typed output fields, multi-field schemas, boolean decisions, structured data extraction, and the Signature-to-Agent pattern.

## Prerequisites

- Python 3.10+ installed
- Kailash Kaizen installed (`pip install kailash-kaizen`)
- Completed [Chapter 1: Signatures](01_signatures.md)
- Understanding of `InputField` and basic Signature definition

## Concepts

### Concept 1: Typed Output Fields

`OutputField` declares a named, typed output that the agent must produce. The type annotation (str, float, bool, etc.) tells the model what format you expect. The description guides the LLM on what content to generate.

- **What**: A class-level annotation with `OutputField(description=...)` that declares one structured output
- **Why**: Typed outputs enable machine-parseable responses instead of free-text that requires regex extraction
- **How**: The Signature metaclass collects all `OutputField` annotations into `_signature_outputs`, which the agent uses to format its prompt
- **When**: Use whenever you need the agent to return specific, named values -- not just prose

> **Important:** Do not add `from __future__ import annotations` to a file with Signatures. It turns every field type into text, and the model is then told that all output fields are strings.

### Concept 2: Multi-Field Structured Output

A single Signature can declare many output fields, creating a rich structured response. Each field is independently typed and described. The agent produces all fields in one LLM call.

- **What**: Multiple `OutputField` declarations in one Signature class
- **Why**: Many tasks require multiple outputs: a sentiment label AND a confidence score AND key phrases
- **How**: Each field becomes a separate key in the agent's structured response object
- **When**: Use for any task with multiple distinct outputs -- entity extraction, classification with explanation, structured data extraction

### Concept 3: Boolean Decision Output

Output fields with `bool` type enable binary decision tasks. The agent should produce `True` or `False` plus supporting fields (reason, category, etc.). This pattern is ideal for moderation, approval gates, and classification.

- **What**: An `OutputField` with a `bool` type annotation
- **Why**: Forces the agent to commit to a yes/no decision rather than hedging in prose
- **How**: The model is asked for a boolean. Kaizen does not convert the answer, so check it (see Concept 5)
- **When**: Moderation decisions, eligibility checks, feature flag evaluations, approval workflows

### Concept 4: Signature-to-Agent Pattern

In practice, a Signature is attached to an agent. The names of the input fields become the arguments of `run()`. The result is a dictionary with one key for each output field: `result["sentiment"]`, `result["confidence"]` and so on.

- **What**: The runtime pattern where the Signature defines the fields and the agent asks a model to fill them
- **Why**: Separates the "what" (Signature) from the "how" (Agent), making schemas reusable across agents
- **How**: `BaseAgent(config=config, signature=MySignature())` attaches the schema; `agent.run(text="...")` returns a dictionary
- **When**: Always -- Signatures are not useful without an Agent to execute them

### Concept 5: Check the Reply Yourself

An agent checks that every output field is there. It does **not** check the types.

> **Warning**: a model can answer with the text `"false"` instead of `False`. Python treats any non-empty text as true. So `if reply["is_safe"]:` would let unsafe content through.

Before you act on a reply, check it with `StructuredOutputGenerator.validate_output(reply, signature)`. For a yes/no decision, also compare with `is True`. If the reply is not valid, choose the safe answer.

## Key API

| Class / Method        | Parameters                                | Returns | Description                           |
| --------------------- | ----------------------------------------- | ------- | ------------------------------------- |
| `Signature`           | Class definition with fields              | --      | Base class for structured I/O schemas |
| `InputField()`        | `description: str`, `default: Any = None` | Field   | Declare a named input                 |
| `OutputField()`       | `description: str`                        | Field   | Declare a named, typed output         |
| `._signature_inputs`  | --                                        | `dict`  | All declared input fields             |
| `._signature_outputs` | --                                        | `dict`  | All declared output fields            |
| `StructuredOutputGenerator.validate_output()` | `output: dict`, `signature` | `(bool, list)` | Is the reply valid, and what is wrong with it? |

## Code Walkthrough

```python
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
```

### Step-by-Step Explanation

1. **Typed output fields**: `SentimentSignature` declares three outputs: `sentiment` (str), `confidence` (float), and `keywords` (str). The Signature metaclass registers these in `_signature_outputs`. When an Agent uses this Signature, the model is asked to produce these fields.

2. **Multi-field extraction**: `ExtractEntitiesSignature` has five output fields and two input fields (one with a default). The descriptions guide the LLM -- "JSON array of person names" tells it the expected format. The `context` input with `default="general"` is optional.

3. **Boolean decisions**: `ModerationSignature` uses `is_safe: bool` to ask for a yes/no decision. The accompanying `reason` and `category` fields provide the explanation. This pattern works for any yes/no task.

4. **Structured data extraction**: `InvoiceExtractionSignature` demonstrates extracting structured business data from unstructured text. Each field maps to one piece of information on the invoice. Using `str` for `total_amount` avoids floating-point parsing issues.

5. **Declared types**: Each output field is a dictionary, and its `"type"` comes from the annotation.

6. **Checking a reply**: The reply says `"false"` as text. `validate_output()` reports the wrong type, and `may_publish()` refuses it. It also refuses a reply with a missing field.

7. **Signature-to-Agent pattern**: `BaseAgent(config=config, signature=SentimentSignature())` attaches the schema to an agent. The last assertion shows that the agent's own check accepts the wrong type. The commented code shows a call with a real provider.

## Common Mistakes

| Mistake                                         | Correct Pattern                                              | Why                                                                                 |
| ----------------------------------------------- | ------------------------------------------------------------ | ----------------------------------------------------------------------------------- |
| Using `str` for everything                      | Use specific types: `float` for scores, `bool` for decisions | Types tell the model what you expect                                                |
| Trusting the type of a reply                    | Check it with `validate_output()`                            | The text `"false"` counts as true in Python                                          |
| Vague descriptions                              | Be specific: "One of: positive, negative, neutral"           | The description is the LLM's primary instruction for what to produce                |
| Expecting nested objects from OutputField       | Use `str` with JSON format instructions                      | OutputField types are Python primitives; for complex structures, use JSON-in-string |
| Defining outputs without a Signature base class | Always inherit from `Signature`                              | The metaclass that collects fields only activates on `Signature` subclasses         |

## Exercises

1. Create a `CodeReviewSignature` with inputs for `code` and `language`, and outputs for `quality_score` (float), `issues` (str as JSON array), `suggestion` (str), and `approved` (bool). Verify the field counts.

2. Design a `TranslationSignature` that takes `text` and `target_language` as inputs and produces `translated_text`, `confidence`, and `detected_source_language` as outputs. What types would you choose for each?

3. Compare two approaches to extracting a list of items: (a) `items: str = OutputField(description="JSON array of items")` vs (b) multiple individual fields like `item_1`, `item_2`, `item_3`. What are the trade-offs of each approach?

## Key Takeaways

- `OutputField` declares typed, named outputs that you ask the model for
- The agent does not check the types: use `validate_output()` before you act on a reply
- Multiple output fields create rich structured responses from a single LLM call
- For a yes/no decision, compare with `is True`, and choose the safe answer when a reply is not valid
- Descriptions are the primary instruction to the LLM -- be specific about format and content
- The Signature-to-Agent pattern separates schema definition from execution
- Use `str` with JSON format instructions for complex nested structures

## Next Chapter

This concludes the Kaizen section. Continue to [Section 04: Agents](../04-agents/01_delegate.md) to work with ready-made agents, or jump to [Section 05: ML](../05-ml/01_data_explorer.md) for the machine learning lifecycle engines.
