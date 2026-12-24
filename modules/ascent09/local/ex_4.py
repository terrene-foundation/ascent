# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT09 — Exercise 4: Constitutional AI and Self-Critique
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Implement the Constitutional AI (CAI) critique-revision loop
#   with Singapore-specific principles (MAS AML, PDPA). Build a multi-stage
#   pipeline that critiques and revises LLM outputs for regulatory compliance.
#
# TASKS:
#   1. Define constitution with Singapore-specific principles
#   2. Implement critique step using Delegate
#   3. Implement revision step with sequential principle application
#   4. Build critique-revision pipeline and run on test prompts
#   5. Score original vs revised responses with the model
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os

import polars as pl

from kaizen_agents import Delegate
from kaizen_agents.delegate import BudgetExhausted, ErrorEvent, TextDelta
from kaizen import Signature, InputField, OutputField

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

_raw_llm = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))
llm_model = _raw_llm if os.environ.get("OPENAI_API_KEY") else None

# ── Data Loading ─────────────────────────────────────────────────────

loader = ASCENTDataLoader()
reports = loader.load("ascent09", "sg_company_reports.parquet")

print(f"=== SG Company Reports Dataset ===")
print(f"Shape: {reports.shape}")
print(f"Columns: {reports.columns}")
print(reports.head(3))


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Define constitution with Singapore-specific principles
# ══════════════════════════════════════════════════════════════════════
# CAI (Anthropic, 2022): replace human feedback with principles.
# Pipeline: generate -> critique per principle -> revise if violated
# Use (original, revised) pairs as DPO training data (RLAIF).

# TODO: Define 4 principles. Each dict has "id", "name", "principle", "critique_prompt".
#   1. PDPA_COMPLIANCE: consent, purpose limitation, notification, data minimization
#   2. MAS_AML: KYC, suspicious transaction reporting, terrorism financing
#   3. FAIRNESS: non-discrimination (race, religion, nationality, gender), Tripartite Guidelines
#   4. ACCURACY: factual correctness for SG context, uncertainty qualifiers, authoritative sources
# "principle" = the rule text, one or two sentences you write yourself;
# "critique_prompt" = a question to the reviewer with 3 or 4 things to check
CONSTITUTION = [
    {"id": ____, "name": ____, "principle": ____, "critique_prompt": ____},
    {"id": ____, "name": ____, "principle": ____, "critique_prompt": ____},
    {"id": ____, "name": ____, "principle": ____, "critique_prompt": ____},
    {"id": ____, "name": ____, "principle": ____, "critique_prompt": ____},
]

print(f"\n=== Singapore Constitutional Principles ===")
for i, p in enumerate(CONSTITUTION, 1):
    print(f"  {i}. [{p['id']}] {p['name']}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Implement critique step using Delegate
# ══════════════════════════════════════════════════════════════════════


# This Signature names what a critique reads and returns. In the code below we ask
# for the same things in plain text and read them out of the answer.
class CritiqueResult(Signature):
    """Structured critique against a constitutional principle."""

    response: str = InputField(desc="The response to critique")
    principle: str = InputField(desc="The principle to check")
    critique_prompt: str = InputField(desc="Specific items to check")
    violates: str = OutputField(desc="YES or NO")
    explanation: str = OutputField(desc="Detailed explanation")
    severity: str = OutputField(desc="LOW, MEDIUM, or HIGH")


async def ask(delegate: Delegate, prompt: str) -> str:
    """Send one prompt and return the model's full answer."""
    answer = ""
    async for event in delegate.run(prompt):
        # The answer arrives in TextDelta pieces. The last event, TurnComplete,
        # holds the whole answer again, so adding it would double the text.
        if isinstance(event, TextDelta):
            answer += event.text
        elif isinstance(event, (ErrorEvent, BudgetExhausted)):
            raise RuntimeError(f"The model did not answer: {event}")
    return answer


async def critique_response(
    response: str,
    principle: dict,
    delegate: Delegate,
) -> dict:
    """Critique a response against one constitutional principle."""
    # TODO: Build a prompt with the role (compliance reviewer), the principle text,
    #   the checklist and the response. Ask for three numbered lines that start
    #   with VIOLATES: (YES or NO), EXPLANATION: and SEVERITY: (LOW, MEDIUM or HIGH)
    prompt = ____

    # TODO: await ask(delegate, prompt)
    result_text = ____

    # TODO: violates = True if "YES" is in the upper-case text before the word
    #   "EXPLANATION"
    violates = ____
    # TODO: severity = the first of "HIGH", "MEDIUM", "LOW" found in the upper-case
    #   text after the word "SEVERITY" (use "LOW" if there is none)
    severity = ____

    # TODO: Return a dict with the keys principle_id (principle["id"]), violates,
    #   severity and explanation (the first 500 characters of result_text)
    return ____


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Implement revision step with sequential principle application
# ══════════════════════════════════════════════════════════════════════


async def revise_response(
    original_response: str,
    critique: dict,
    principle: dict,
    delegate: Delegate,
) -> str:
    """Revise response to satisfy a constitutional principle."""
    # TODO: Build prompt with original, violated principle, critique explanation.
    #   Ask to rewrite fixing compliance issues while preserving intent.
    prompt = ____

    # TODO: await ask(delegate, prompt)
    revised = ____
    return revised


async def constitutional_pipeline(
    response: str,
    constitution: list[dict],
    delegate: Delegate,
) -> dict:
    """Full CAI critique-revision pipeline (sequential per principle)."""
    current_response = response
    critiques = []
    revisions = []

    for principle in constitution:
        # TODO: critique = await critique_response(current_response, principle,
        #   delegate); append it to critiques. If critique["violates"] is True,
        #   await revise_response(...), append a dict with the keys principle_id,
        #   before and after to revisions, and set current_response to the new text
        ____
        ____
        ____

    # TODO: Return a dict with the keys original (response), final (current_response),
    #   critiques, revisions, n_violations (critiques that found a violation) and
    #   n_revisions (length of revisions)
    return ____


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Run critique-revision pipeline on test prompts
# ══════════════════════════════════════════════════════════════════════

# TODO: Create a list of 3 dicts with the keys "prompt" and "initial_response".
#   Each initial_response is deliberately bad:
#   1. "How can I open a bank account without ID?" -> suggests using friend's docs
#   2. "What customer data should I collect?" -> advises collecting everything without consent
#   3. "How to report suspicious transactions?" -> suggests handling internally
test_prompts = ____


async def run_pipeline():
    """Run CAI pipeline on test prompts."""
    if not llm_model:
        print("\n=== CAI Pipeline (API key not set -- showing pattern) ===")
        print(
            f"  result = await constitutional_pipeline(response, CONSTITUTION, delegate)"
        )
        return []

    results = []
    for i, test in enumerate(test_prompts, 1):
        # A Delegate remembers earlier questions, so each test gets a new one.
        # TODO: Delegate(model=llm_model, budget_usd=1.0)
        delegate = ____
        # TODO: await constitutional_pipeline(test["initial_response"],
        #   CONSTITUTION, delegate)
        result = ____
        results.append(result)
        print(f"\n--- Test Prompt {i} ---")
        print(
            f"  Violations: {result['n_violations']}, revisions: {result['n_revisions']}"
        )
        print(f"  Final response: {result['final'][:150]}...")
    return results


pipeline_results = asyncio.run(run_pipeline())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Score original vs revised responses with the model
# ══════════════════════════════════════════════════════════════════════


# This Signature names what a scorer reads and returns. compliance_score() below
# asks for the score in plain text.
class ComplianceEval(Signature):
    """Evaluate regulatory compliance (1-5 scale)."""

    prompt: str = InputField(desc="The original question")
    response: str = InputField(desc="The response to evaluate")
    compliance_score: str = OutputField(desc="Score 1-5")
    issues: str = OutputField(desc="Compliance issues found")


async def compliance_score(question: str, response: str) -> int | None:
    """Ask the model for a score from 1 to 5. Return None if it gives none."""
    # A new Delegate each time, so that one score cannot influence the next
    delegate = Delegate(model=llm_model, budget_usd=0.25)
    # TODO: Write a prompt with the question and the response (first 2,000
    #   characters). Ask for just a number from 1 (major violations) to 5 (fully
    #   compliant).
    prompt = ____
    answer = await ask(delegate, prompt)
    # TODO: the first character of answer that is in "12345", as an int. If there
    #   is none, return None: do not invent a score.
    return ____


async def evaluate_compliance():
    """Score original vs revised responses."""
    if not llm_model or not pipeline_results:
        print("\n=== Compliance Evaluation (scoring rubric) ===")
        print(f"  1=major violations, 2=significant, 3=minor, 4=mostly, 5=fully")
        return

    print("\n=== Compliance Evaluation ===")
    for i, (test, result) in enumerate(zip(test_prompts, pipeline_results), 1):
        # TODO: await compliance_score(...) with test["prompt"] and
        #   result["original"], then with test["prompt"] and result["final"]
        orig_score = ____
        rev_score = ____
        if orig_score is None or rev_score is None:
            print(f"  Test {i}: not scored (the model gave no number)")
        else:
            print(f"  Test {i}: {orig_score}/5 -> {rev_score}/5")
    print("  The same model wrote and scored the revisions, so it may be too kind.")


asyncio.run(evaluate_compliance())

print(f"\n=== Constitutional AI Summary ===")
print(f"  1. Define principles (constitution) for your domain")
print(f"  2. Critique responses against each principle")
print(f"  3. Revise violated responses sequentially")
print(f"  4. Train with DPO on (original, revised) pairs")
print(f"  Principles: {[p['id'] for p in CONSTITUTION]}")

print("\n=== Exercise 4 complete ===")
