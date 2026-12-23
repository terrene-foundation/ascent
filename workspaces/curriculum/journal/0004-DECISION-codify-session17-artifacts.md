# DECISION — Session 17 codification targets

**Date**: 2026-04-13
**Source**: /codify phase after engine-first audit + retrofit + red team

## What was codified

Three project-scoped artifacts updated:

1. **`rules/exercise-standards.md`** — 4 new MUST rules covering the session's most expensive lessons:
   - Engine header/body consistency (from M7/M8 retrofit framing gaps)
   - Scaffolding blank count verification (from M9 over-strip)
   - SQLite sidecar cleanup pattern (from M8 slow-suite flake)
   - Tree-wide API rename grep scope (from missed textbook/deck hits)

2. **`skills/project/ml-quick-reference.md`** — API examples updated to match kailash-ml 0.9.0: TrainingPipeline now shows `data=`, `schema=`, `experiment_name=` params; ModelRegistry now shows `get_model_versions`, `promote_model`, `load_artifact`; new OnnxBridge and InferenceServer sections with correct result types.

3. **`agents/education/exercise-designer.md`** — Post-strip verification checklist (5 items) and engine-first retrofit guidance section. Captures which exercises should vs should not be retrofitted and points to M7/ex_8 and M9/ex_6 as reference implementations.

## Why these three and not others

- Rules are the highest-leverage artifact — they fire on every file touched in `modules/`. The 4 new rules prevent the exact failure modes that cost this session 2+ red-team rounds.
- The skill update is second-highest leverage — it's the reference an agent reads when wiring a TrainingPipeline. Stale API examples cause the agent to generate broken code.
- The agent update is third — it fires when `/build-exercise` or the exercise-designer agent runs. The post-strip checklist prevents the blank-count and engine-header regressions.

## What was NOT codified and why

- **Deck SVG patterns** — the 33 new diagrams are content, not institutional knowledge. The theme palette and viewBox conventions are implicit in the existing decks and don't need a rule.
- **Textbook mermaid patterns** — same reasoning. The 9 diagrams are content additions, not reusable knowledge worth a rule.
- **Quiz API drift** — the specific Q4.6.2 and Q5.5.1 fixes are one-time corrections. The tree-wide grep rule (exercise-standards MUST Rule 4) captures the general lesson.
- **Upstream issues (#435, #440)** — these are SDK bugs, not ASCENT institutional knowledge. They're tracked in journal entries 0001 and 0003.
