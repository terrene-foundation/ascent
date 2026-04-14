# Red Team Round 4 — Code & Pedagogy Review — 2026-04-13

## Summary

Files reviewed: 5 retrofit solutions, 5 matching local strips, 2 quiz rewrites, 6 deck diffs (spot-checked M1/M8/M10), 3 textbook mermaid diffs. Findings: CRITICAL 0 / HIGH 2 / MEDIUM 4 / LOW 3.

## Per-file assessments

### M7/ex_7 — CNNs for Image Classification (solution 299 LOC / local 9 blanks)

Objective preserved. From-scratch `conv2d()` with horizontal+vertical edge kernels survives the retrofit and runs on a real Fashion-MNIST sample before the engine takes over. The "understand convolution by hand, then hand off to the engine" story is exactly what the header promises. TrainingPipeline+ModelRegistry+OnnxBridge trail is real. Three-format local strip is structurally identical to the solution (only blanks differ). 9 blanks → slightly under M7 target (~30% ≈ ~15 blanks for 299 LOC), but scaffolding is appropriate since `conv2d` body is kept for pedagogy.

### M7/ex_8 — Capstone: End-to-End DL (solution 316 LOC / local 13 blanks)

Objective preserved. Full TrainingPipeline → ModelRegistry (with production promote) → OnnxBridge → InferenceServer chain. `asyncio.run()` wrappers are correctly nested; the `conn`/`registry`/`latest_version` state flows across four separate `asyncio.run` calls, which works but couples the file to module-global state (MEDIUM — see Findings).

### M8/ex_7 — Transfer Learning (solution 340 LOC / local 15 blanks)

Objective preserved. TF-IDF featurization → TrainingPipeline → ModelRegistry → AutoMLEngine → ModelVisualizer is all real engine-layer. Candidate families include only `linear` + `naive_bayes` (no transformer path) — the title says "Transfer Learning with Transformers" but the retrofit is a linear+NB AutoML search. This is a pedagogical framing problem (HIGH — see Findings).

### M8/ex_8 — Full NLP Capstone (solution 347 LOC / local 13 blanks)

Objective preserved. Preprocess → TF-IDF → TrainingPipeline → Registry → OnnxBridge (real export) → ModelVisualizer. Claim "InferenceServer-style readback" in the header is technically not met — Task 6 does in-process `model_obj.predict(...)`, not an InferenceServer call (MEDIUM — see Findings).

### M9/ex_6 — Reward Hacking (solution 766 LOC / local 46 blanks)

Objective preserved and strengthened: adds a real MLPRegressor trained via TrainingPipeline as a "learned reward model." Header, comments, and engine summary all align. But 46 blanks against a ~25% target is heavy — for a 766-LOC solution, ~25% would be ~15 blanks not 46 (HIGH — see Findings). Additionally, `from kaizen_agents import Delegate` and `from kaizen import Signature, InputField, OutputField` are imported but never used in either solution or local (MEDIUM — dead imports).

### quiz_ascent04.py Q4.6.2 — DriftMonitor `set_reference_data`

Well-formed. Tests a real SDK signature (`model_name`, `reference_data`, `feature_columns`). Option B is the exact phantom `async with monitor:` pattern the rewrite targeted — good foil. Option A explanation is genuinely derivable only by knowing the signature, not by pattern-matching; other options are plausible mistakes. Learning outcome tag present. Integrity-compliant.

### quiz_ascent05.py MCP snippet

`from kailash_mcp import MCPServer, MCPTool, MCPToolResult` — import path is plausible but NOT verified in this review against the installed `kailash_mcp` package (MEDIUM — see Findings). The surrounding learning outcome (register tools before start) is real and testable.

### Deck diagrams (spot check M1 distributions, M8 attention, M10 governance)

M1 Normal / Right-Skewed / Bimodal / Uniform with mean/median markers — matches stats prose. M8 "Self-Attention Worked Example" shows Q·Kᵀ → scale → softmax → A·V with a real "The cat sat on mat" attention matrix and the "sat" query row highlighted — directly matches brief's concept check. M10 D/T/R + RBAC + audit log depicts `Decider / Trusted / Responsible` — matches PACT grammar. All SVGs are within 1080×≤260. Theme palette compliance: core teal/blue/red/amber present; new colors `#7C3AED` (purple), `#16A34A` (green), `#0F766E`, `#91…` are used for supporting roles — minor theme drift (LOW).

### Textbook mermaid (spot check training_pipeline, express_crud, drift_monitor)

All three match surrounding prose. DriftMonitor diagram reinforces the `set_reference → check_drift` flow quizzed in Q4.6.2 — good cross-document consistency.

## Findings

| SEVERITY | Location                                                 | Description                                                                                                                                                                                                                                                                     | Suggested fix                                                                                                                                                                                     |
| -------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| HIGH     | `modules/ascent08/solutions/ex_7.py` header + TASK 5     | Title "Transfer Learning with Transformers" and AutoMLEngine `candidate_families=["linear","naive_bayes"]` are inconsistent. No transformer model, no frozen-embedding → classifier pattern. Students learn logistic regression + naive Bayes, not transfer learning.           | Rename to "TF-IDF Baseline + AutoMLEngine" OR add a third task that loads sentence-transformer embeddings (kailash-ml wrapper) and trains a head via TrainingPipeline. Do not leave the mismatch. |
| HIGH     | `modules/ascent09/local/ex_6.py` blank count             | 46 `____` blanks against M9 Minimal+ ~25% target. For a 766 LOC solution, target is ~15 blanks. Current strip is closer to M3/M4 scaffolding, which breaks progressive disclosure for Advanced Certificate.                                                                     | Reduce to ~15 blanks focused on the engine-first Task 6 section (FeatureSchema, ModelSpec, EvalSpec, train call). Let Tasks 1–5 keep their function bodies — students have seen the pattern.      |
| MEDIUM   | `modules/ascent08/solutions/ex_8.py` TASK 6 header       | Header says "InferenceServer-style readback" but Task 6 does `model_obj.predict(X_eval)` directly — no InferenceServer instance. Engine-first claim partially violated.                                                                                                         | Either instantiate InferenceServer and `await server.predict(...)` for the tail slice, or rename the section "In-process readback + held-out evaluation."                                         |
| MEDIUM   | `modules/ascent09/solutions/ex_6.py` L35-L36             | `from kaizen_agents import Delegate` and `from kaizen import Signature, InputField, OutputField` imported but never referenced. Dead imports violate `exercise-standards.md` "no unused imports" spirit and will confuse students scanning for what the exercise actually uses. | Delete the unused imports. If a future task will use Kaizen, add it; otherwise remove.                                                                                                            |
| MEDIUM   | `modules/ascent07/solutions/ex_8.py` module-level `conn` | `conn`, `registry`, `latest_version` live as module globals set by `asyncio.run` calls. Works for a straight-line script, but couples the four async blocks implicitly and makes the cleanup path fragile — if Task 5 fails, `conn` may already be closed.                      | Wrap the end-to-end flow in one top-level `async def main()` and call `asyncio.run(main())` once, passing state explicitly.                                                                       |
| MEDIUM   | `modules/assessment/quizzes/quiz_ascent05.py` L230       | `from kailash_mcp import MCPServer` not verified against installed package. If the true path is `from kailash_mcp.server import MCPServer`, option B's "must be imported from kailash_mcp.server" becomes the actual correct answer and the quiz is wrong.                      | Run a one-line import verification against the repo's `.venv` before shipping: `.venv/bin/python -c "from kailash_mcp import MCPServer"`. Update snippet OR swap the answer key.                  |
| LOW      | `decks/ascent08/deck.html` attention SVG                 | New colors `#7C3AED` (purple), `#16A34A` (green), `#5B21B6`, `#F3E8FF` outside canonical teal/blue/red/amber palette.                                                                                                                                                           | Either recolor Q/K/V/Output boxes to the four-color palette, or ratify the extended palette in the deck style guide.                                                                              |
| LOW      | `modules/ascent07/local/ex_7.py` — blank 9 count         | M7 Light ~30% target is ~15 blanks for 254 LOC strip; actual is 9. Slightly light but keeps `conv2d` body intact, which is a defensible pedagogy call.                                                                                                                          | Optional: add a TODO on the conv2d nested loop body to give students one hands-on math moment.                                                                                                    |
| LOW      | M8/ex_7 local TODO at TASK 3                             | `result = ____` inside `train_baseline()` — the hint says "Await it" but students must know the blank is `await pipeline.train(...)`.                                                                                                                                           | Expand TODO hint: `# HINT: result = await pipeline.train(data=data, schema=schema, model_spec=baseline_spec, eval_spec=eval_spec, experiment_name="sg_review_baseline_lr")`.                      |

## Pedagogical coherence verdict

**Partial.** The retrofits successfully preserve ASCENT's engine-first intent: every touched exercise now drives a real Kailash engine end-to-end and the hand-rolled math that survived (conv2d, TF-IDF, Goodhart simulations, reward ensemble) is the material students genuinely benefit from seeing. The solution-first discipline is intact and the three-format structural parity holds on all five files. Q4.6.2 is a clean win — teaches a real signature against a real phantom-pattern distractor.

The partial rating reflects three structural gaps: M8/ex_7's transformer framing doesn't match its linear+NB body (HIGH — a student who completes this believes they did transfer learning, they did not); M9/ex_6's scaffolding is mis-sized for a Minimal+ module and will over-hint the reward-modeling capstone; and M8/ex_8's InferenceServer claim in the header isn't delivered in the code. None of these are stripped-without-replacement failures (hand-rolled math is still taught where it matters) but all three need a correction pass before the round ships.

Files reviewed (absolute paths):

- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent07/solutions/ex_7.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent07/solutions/ex_8.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent08/solutions/ex_7.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent08/solutions/ex_8.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent09/solutions/ex_6.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent07/local/ex_7.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent07/local/ex_8.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent08/local/ex_7.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent08/local/ex_8.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/ascent09/local/ex_6.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/assessment/quizzes/quiz_ascent04.py`
- `/Users/esperie/repos/lyceum/programs/ascent/modules/assessment/quizzes/quiz_ascent05.py`
- `/Users/esperie/repos/lyceum/programs/ascent/decks/ascent01/deck.html`
- `/Users/esperie/repos/lyceum/programs/ascent/decks/ascent08/deck.html`
- `/Users/esperie/repos/lyceum/programs/ascent/decks/ascent10/deck.html`
- `/Users/esperie/repos/lyceum/programs/ascent/textbook/markdown/05-ml/07_training_pipeline.md`
- `/Users/esperie/repos/lyceum/programs/ascent/textbook/markdown/01-dataflow/02_express_crud.md`
- `/Users/esperie/repos/lyceum/programs/ascent/textbook/markdown/05-ml/12_drift_monitor.md`
