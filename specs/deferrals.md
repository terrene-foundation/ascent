# Known Deferrals

Documented deferrals of compliance issues that cannot be resolved within ASCENT alone because they depend on upstream Kailash SDK work. Every entry here has an upstream issue link and an acceptance criterion.

`rules/zero-tolerance.md` Rule 1 allows this exception when the upstream dependency cannot be resolved or configured in the current session, with required disposition: pinned version + documented reason OR upstream issue link OR todo with explicit owner.

## Active Deferrals

### D1: Raw sklearn/torch/xgboost/lightgbm/catboost imports in M3, M4, M10

| Field            | Value                                                                                                                                                                                                   |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Files affected   | ~40 files in `modules/ascent03/`, `modules/ascent04/`, `modules/ascent10/` (exercise solutions, locals)                                                                                                 |
| Rule             | `.claude/rules/` framework-first (enforce-framework-first.js hook) + CLAUDE.md § Framework-First                                                                                                        |
| Root cause       | Kailash ML does not yet expose the full sklearn-equivalent surface area: specific linear models, calibration wrappers, clustering variants, PCA/t-SNE/NMF, TF-IDF vectorizer, model-selection utilities |
| Upstream issues  | kailash-py #341-348 (ml-specialist tracks the full gap list)                                                                                                                                            |
| Upstream issues  | kailash-rs #240-243                                                                                                                                                                                     |
| Memory reference | `project_sklearn_audit.md`, `project_sdk_handoff.md`                                                                                                                                                    |
| Disposition      | Accepted until SDK ships equivalent engines. Each affected exercise has a retrofit candidate in its module spec.                                                                                        |
| Acceptance       | When kailash-ml ships the equivalent engine, ASCENT retrofits the exercise in the same session the new engine lands.                                                                                    |
| Scope guard      | New exercises MUST NOT add new raw-sklearn usage. Retrofit-only path. Enforced via code review + framework-first hook.                                                                                  |

**Why deferred**: Building replacement engines for every sklearn primitive inside ASCENT would fork the SDK's ownership boundary. The Foundation owns kailash-ml; ASCENT consumes it. Mirror-implementing here would compete with the upstream work already in progress.

### D2: COC template ships stale `set_reference` DriftMonitor API

| Field          | Value                                                                                                                                                                         |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Files affected | `.claude/agents/frameworks/ml-specialist.md`, `.claude/skills/34-kailash-ml/SKILL.md`, `.claude/skills/34-kailash-ml/ml-drift-monitoring.md` (when they mention DriftMonitor) |
| Rule           | Zero-tolerance Rule 1 — stale API in template-synced files                                                                                                                    |
| Root cause     | COC USE template in `loom/kailash-coc-claude-py` documents the old `set_reference()` method; template is synced down on every `/sync` run, overwriting any local fix          |
| Upstream issue | kailash-py#440 (Filed 2026-04-13)                                                                                                                                             |
| Disposition    | Local project-specific skill `.claude/skills/project/ml-quick-reference.md` has been patched. The template-owned files regenerate on `/sync` until upstream lands the fix.    |
| Acceptance     | `/sync` after kailash-py#440 merges restores upstream consistency; this deferral is removed.                                                                                  |

### D3: kailash-mcp 0.2.1 CLI bin script broken

| Field          | Value                                                                                                                                                                        |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Files affected | `kailash-mcp` CLI command (shipped by the `kailash-mcp` package)                                                                                                             |
| Rule           | `rules/dependencies.md` — upstream package bug                                                                                                                               |
| Root cause     | The `kailash-mcp` bin script references a module path that no longer exists in 0.2.1 / 0.2.3                                                                                 |
| Upstream issue | kailash-py#435                                                                                                                                                               |
| Disposition    | Imports work (`from kailash_mcp import MCPServer` succeeds). Only the CLI entry point fails. No ASCENT exercise depends on the CLI — every MCP exercise uses the Python API. |
| Acceptance     | Package release that fixes the bin script. Instructors demoing the CLI need to know this until then.                                                                         |

### D4: Dataset size gaps vs curriculum spec (partially resolved)

| Field            | Value                                                                                                                                                                   |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Files affected   | 5 remaining datasets in `data/` (see `datasets.md`)                                                                                                                     |
| Rule             | `specs/datasets.md` — hosting contract                                                                                                                                  |
| Root cause       | Real-world datasets (HDB, CC Fraud, Parliament, Reviews, News) require external hosting or API access                                                                   |
| Memory reference | `project_data_hosting.md`                                                                                                                                               |
| Disposition      | 3 of 8 gaps resolved by scaling synthetic generators (ICU 60K, E-commerce 200K, Inventory 3.6K). Remaining 5 need real-world data via `scripts/source_real_datasets.py` |
| Acceptance       | Real-world files sourced + hosted on Google Drive + `ASCENTDataLoader` loads them. When hosted, the module specs will mention the new row counts.                       |
| Scope guard      | Exercises using scaled-up synthetic data work correctly now. Real-data sourcing improves realism but is not blocking.                                                   |

## Retired Deferrals

(none yet — D4 is partially resolved but not fully retired until real-world data lands)

## Deferral Protocol

A new deferral MUST include:

1. Files affected (with line ranges if narrow)
2. The rule being deferred
3. The root cause (why local fix is impossible or inappropriate)
4. An upstream issue link OR a todo in the todos workspace with an explicit owner
5. The acceptance criterion (when is this no longer a deferral?)
6. A scope guard (what MUST NOT happen while the deferral is active)

Deferrals without an acceptance criterion are BLOCKED — they become permanent ratchets, exactly what Zero-Tolerance Rule 1 exists to prevent.

## Verification

This file is scanned by `/redteam` step 1 (spec compliance) and by `/codify` knowledge extraction. Any new "deferred to future session" rationalisation found during those phases that is NOT in this file is a finding.
