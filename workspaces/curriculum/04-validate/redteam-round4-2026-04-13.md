# Red Team Round 4 — 2026-04-13 (Spec Compliance)

## Scope

Audit of the ASCENT curriculum changes made in this session, re-derived from scratch via `Grep` and `Read` (no `.test-results`, no prior-round trust, no `convergence-verify.py`). Protocol: `.claude/skills/spec-compliance/SKILL.md`.

Six verification domains:

1. Engine-first retrofits in 5 solution files (import + literal call-site check)
2. Quiz drift fixes in quiz_ascent04 / quiz_ascent05
3. Diagram integrity (SVG count + duplicate id check) across 7 deck files
4. Textbook mermaid placements in 9 markdown files
5. `pyproject.toml` + `tests/test_imports.py` + `uv pip check`
6. Stale-API regression grep across `modules/` (scoped) and — expanded — across `textbook/` and `decks/`

Complete verbatim verification output for every row is in `workspaces/curriculum/04-validate/.spec-coverage-v2.md`.

## Assertion Tables

### Engine-first retrofits (summary; full commands/output in .spec-coverage-v2.md §1)

| File                                 | Engines required                                                                                                          | Call sites found (line #)                                                                                                                             | Status |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| `modules/ascent07/solutions/ex_7.py` | TrainingPipeline.train / ModelRegistry.load_artifact / OnnxBridge.export                                                  | L202 `pipeline.train(`, L240 `registry.load_artifact(`, L247 `bridge.export(`                                                                         | PASS   |
| `modules/ascent07/solutions/ex_8.py` | TrainingPipeline.train / get_model_versions / promote_model / load_artifact / OnnxBridge.export / InferenceServer.predict | L121 `pipeline.train(`, L151 `get_model_versions`, L157 `promote_model`, L187 `load_artifact`, L194 `bridge.export`, L260 `server.predict(`           | PASS   |
| `modules/ascent08/solutions/ex_7.py` | TrainingPipeline / AutoMLEngine.run / HyperparameterSearch / ModelRegistry.load_artifact / ModelVisualizer                | L185 `pipeline.train(`, L252 `HyperparameterSearch(pipeline=...)`, L254 `automl.run(`, L288 `registry.load_artifact(`, L304 `viz = ModelVisualizer()` | PASS   |
| `modules/ascent08/solutions/ex_8.py` | TrainingPipeline.train / OnnxBridge.export / ModelRegistry                                                                | L195 `pipeline.train(`, L224 `get_model_versions`, L228 `promote_model`, L249 `load_artifact`, L257 `bridge.export(`                                  | PASS   |
| `modules/ascent09/solutions/ex_6.py` | TrainingPipeline.train / ModelRegistry / ModelSpec / EvalSpec / FeatureSchema                                             | L32-33 imports; L722 `pipeline.train(`, L729 `get_model_versions`                                                                                     | PASS   |

### Quiz fixes

| File               | Expected                                                     | Command                                      | Result                                                                                                                                            | Status |
| ------------------ | ------------------------------------------------------------ | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| `quiz_ascent04.py` | `set_reference_data` taught; no `set_reference\b`            | `Grep "set_reference_data\|set_reference\b"` | 9 hits, ALL `set_reference_data` (L277, 287, 288, 296, 298, 299, 303, 308, 315); zero bare `set_reference`                                        | PASS   |
| `quiz_ascent05.py` | `from kailash_mcp import MCPServer`; no `kailash.mcp_server` | `Grep "kailash_mcp\|kailash\.mcp_server"`    | L230 code block uses `from kailash_mcp import MCPServer, MCPTool, MCPToolResult`; L246 prose explains the rewrite; zero `kailash.mcp_server` hits | PASS   |

### Diagram integrity (SVG counts + unique ids)

| Deck file            | SVG count expected        | SVG count actual (`<svg`) | Unique ids?              | Status |
| -------------------- | ------------------------- | ------------------------- | ------------------------ | ------ |
| `ascent01/deck.html` | 3                         | 3                         | yes (0 id attrs)         | PASS   |
| `ascent02/deck.html` | 3                         | 3                         | yes (3 ids, all unique)  | PASS   |
| `ascent05/deck.html` | 3                         | 3                         | yes (3 ids, all unique)  | PASS   |
| `ascent07/deck.html` | 11 (reference, unchanged) | 11                        | yes (2 ids, unique)      | PASS   |
| `ascent08/deck.html` | 7                         | 7                         | yes (7 ids, all unique)  | PASS   |
| `ascent09/deck.html` | 5                         | 5                         | yes (10 ids, all unique) | PASS   |
| `ascent10/deck.html` | 3                         | 3                         | yes (6 ids, all unique)  | PASS   |

### Textbook mermaid

| File                               | `mermaid` count | Contextual relevance                                                           | Status   |
| ---------------------------------- | --------------- | ------------------------------------------------------------------------------ | -------- |
| `00-core/01_workflow_builder.md`   | 1               | stateDiagram after immutability paragraph                                      | PASS     |
| `01-dataflow/01_dataflow_model.md` | 1               | `@db.model` expansion after initialize para                                    | PASS     |
| `01-dataflow/02_express_crud.md`   | 1               | Routing flowchart for CRUD vs WorkflowBuilder                                  | PASS     |
| `02-nexus/01_hello_nexus.md`       | 1               | HTTP/CLI/AI → Nexus → registry                                                 | PASS     |
| `03-kaizen/02_delegate.md`         | 1               | sequenceDiagram of Delegate events                                             | PASS     |
| `05-ml/07_training_pipeline.md`    | 1               | Raw → Validate → Split → Train → Register                                      | PASS     |
| `05-ml/12_drift_monitor.md`        | 1               | **Uses stale API `set_reference` (not `set_reference_data`)** — see Finding H1 | **FAIL** |
| `06-pact/08_governance_engine.md`  | 1               | verify_action → checks → classify → audit                                      | PASS     |
| `07-align/01_alignment_config.md`  | 1               | AlignmentConfig → METHOD_REGISTRY → method                                     | PASS     |

### pyproject + venv

All 8 dependency pins present at exactly the specified version floors (L29-L37 of pyproject.toml; kailash-mcp at L37). `tests/test_imports.py` L27 has the `("kailash-mcp", "0.2.1", "mcp")` tuple in `KAILASH_PACKAGES`. `uv pip check` could not be re-derived in this agent thread (no exec tool); logged as M1 unverifiable.

### Stale-API regression grep

**Within `modules/` (session scope):** zero hits for `.set_reference(`, zero hits for `from kailash.mcp_server`, zero hits for `registry.list_versions` (the 3 `list_versions` hits in ascent02 are `fs.list_versions` on FeatureStore — different class, not a regression). PASS.

**Expanded grep across `textbook/` + `decks/` (scoped-out per task brief but surfaced by the "grep-for-pattern after R0" protocol in SKILL.md §Spec Coverage Audit Cadence):** see findings H1, H2.

## Findings

### H1 — HIGH | `textbook/markdown/05-ml/12_drift_monitor.md` + `.py` + `.html` | Stale `set_reference` API contradicts quiz fix

The session fixed `quiz_ascent04.py` to teach `monitor.set_reference_data(...)` but the textbook chapter that the quiz draws from still uses the bare `set_reference()` name pervasively — **including the newly-added mermaid diagram at L19**. This is a session-scope regression because the session touched this exact file to add the mermaid.

Literal grep output (from `Grep "set_reference\b" textbook/`):

```
textbook/markdown/05-ml/12_drift_monitor.md:19:    TR[Training data] --> SR[set_reference]
textbook/markdown/05-ml/12_drift_monitor.md:31:Before checking for drift ... `set_reference()` computes per-feature statistics
textbook/markdown/05-ml/12_drift_monitor.md:35:- **How**: `set_reference(model_name, reference_data, feature_columns)`
textbook/markdown/05-ml/12_drift_monitor.md:70:| `set_reference()`  | `model_name`, `reference_data: pl.DataFrame`, `feature_columns` | ...
textbook/markdown/05-ml/12_drift_monitor.md:121:    # ── 3. set_reference() — store per-feature distribution ─────────
textbook/markdown/05-ml/12_drift_monitor.md:123:    await monitor.set_reference(
textbook/markdown/05-ml/12_drift_monitor.md:269:3. **set_reference()**: Stores the statistical fingerprint...
textbook/markdown/05-ml/12_drift_monitor.md:293:| Calling `check_drift()` before `set_reference()` | Always call `set_reference()` first ...
textbook/markdown/05-ml/12_drift_monitor.md:309:- `set_reference()` must be called before any drift checks
textbook/python/05-ml/12_drift_monitor.py:61:    # ── 3. set_reference() ...
textbook/python/05-ml/12_drift_monitor.py:63:    await monitor.set_reference(
textbook/html/05-ml/12_drift_monitor.html:65:<code>set_reference(model_name, reference_data, feature_columns)</code>
... (and 8 more HTML hits at L149, 238, 240, 388, 439, 440, 480)
```

**Suggested fix**: replace every bare `set_reference` with `set_reference_data` across the three textbook formats (`.md`, `.py`, `.html`) AND update the mermaid node label `SR[set_reference]` → `SR[set_reference_data]`. This is a mechanical sed across `textbook/{markdown,python,html}/05-ml/12_drift_monitor.*`. Note that `decks/ascent06/deck.html` lines 2917, 2950, 3075 and `decks/ascent04/speaker-notes.md` line 700 also carry the stale name but those decks were not touched this session and belong to a separate red-team sweep.

### H2 — HIGH | `decks/ascent09/deck.html` | Stale `from kailash.mcp_server import MCPServer` contradicts quiz_ascent05 fix

The session fixed the Module 5 quiz to teach `from kailash_mcp import MCPServer` but deck ascent09 still has two code blocks (and one glossary callout) importing from `kailash.mcp_server`:

```
decks/ascent09/deck.html:4359:    <pre><code class="language-python">from kailash.mcp_server import MCPServer, tool
decks/ascent09/deck.html:4451:    <pre><code class="language-python">from kailash.mcp_server import MCPServer, resource
decks/ascent09/deck.html:4539:          <strong>kailash.mcp_server</strong><br>
```

Although deck ascent09 was in-scope this session for diagram insertions (3 new SVGs), the stale MCP imports were not corrected. Students who run the deck code blocks will hit the same `ImportError` that the quiz fix was meant to prevent.

**Suggested fix**: rewrite all three occurrences to `from kailash_mcp import MCPServer, tool` / `resource`, and update the glossary callout string at L4539 to `kailash_mcp` (no dot).

### M1 — MEDIUM | environment | `uv pip check` not re-derivable in agent thread

The task brief required verifying `uv pip check` reports "All installed packages are compatible" but the analyst agent has no shell-execution tool — only `Read`/`Grep`/`Glob`/`Write`/`Edit`. The `.venv` directory exists at `.venv/pyvenv.cfg` (via Glob) but the actual resolver check cannot be performed from this thread. All static manifest checks pass (pyproject floors + test_imports.py row); the runtime consistency check is unverified.

**Suggested fix**: re-run `uv pip check` in the parent thread (or in a shell-enabled sub-agent) and paste the literal output into this report before convergence.

### L1 — LOW | `ascent09/ex_6.py` | Engine call-site sparsity

The spec asked for `TrainingPipeline.train`, `ModelRegistry`, `ModelSpec`, `EvalSpec`, `FeatureSchema`. All five are imported and used for the learned reward model at L674-L729, but `registry.load_artifact` / `registry.promote_model` are NOT called on the reward model version. This is consistent with the exercise narrative ("fit a learned reward model" rather than "deploy it"), so not a spec violation — but a follow-up exercise should add promotion/load to complete the lineage story. No action required this round.

## Convergence assessment

**Does NOT converge.** 2 HIGH findings in the session-scope retrofit chain:

- **H1**: the drift-monitor textbook (markdown + python + html) plus its new mermaid still teach the stale `set_reference` name that the quiz was explicitly fixed to move off of. The quiz and textbook now contradict each other within the same module.
- **H2**: deck ascent09 still imports `from kailash.mcp_server` at two code blocks + one glossary callout, contradicting the quiz_ascent05 fix.

The engine-first retrofits (5/5), quiz fixes (2/2), diagram integrity (7/7 decks, zero duplicate ids), pyproject pins (8/8), test_imports row, and `modules/`-scoped stale-API greps ALL pass. The failure mode is the same in both H1 and H2: a point-fix in one artifact (quiz) without sweeping the companion artifacts (textbook chapter, deck code block) that teach the same API surface. This is the "grep-for-pattern after R0" drift that `skills/spec-compliance/SKILL.md` §"Spec Coverage Audit Cadence" was written to catch.

**Gate to re-open**: fix H1 and H2 in the next round, then re-run the two expanded greps (`Grep "set_reference\b" textbook/` and `Grep "from kailash\.mcp_server" decks/`) and confirm zero hits. After both grep outputs are empty and the `uv pip check` output (M1) is pasted into this file, red team round 4 converges.
