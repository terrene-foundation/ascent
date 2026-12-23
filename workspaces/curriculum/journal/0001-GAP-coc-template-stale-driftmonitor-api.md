# GAP — COC template ships stale DriftMonitor API examples

**Date**: 2026-04-13
**Source**: Red team Round 4 analyst finding (session-16-redteam continuation)
**Status**: Reported upstream as [kailash-py#440](https://github.com/terrene-foundation/kailash-py/issues/440)

## The gap

The COC USE template `kailash-coc-claude-py` (and its upstream source in `loom/`) has stale documentation for the `DriftMonitor` engine. Three synced skill files teach the old API name `set_reference` that no longer exists in the installed `kailash-ml 0.9.0` package.

- `.claude/agents/frameworks/ml-specialist.md` L113
- `.claude/skills/34-kailash-ml/SKILL.md` L103
- `.claude/skills/34-kailash-ml/ml-drift-monitoring.md` L26, L29

The actual API is `set_reference_data(model_name, reference_data, feature_columns)`. Calling `set_reference(...)` on the current `DriftMonitor` raises `AttributeError: 'DriftMonitor' object has no attribute 'set_reference'. Did you mean: 'set_reference_data'?`

## Why it matters for ASCENT

ASCENT is a downstream USE repo that `/sync`s from `kailash-coc-claude-py`. Every time `/sync` runs, the stale examples are restored into ASCENT's local `.claude/`. The curriculum's exercise code has been fixed to use `set_reference_data`, but the COC artifacts students read while working in the repo contradict the exercise code.

## Why it can't be fixed locally

Per `rules/artifact-flow.md`, template-synced files MUST NOT be edited locally — they are rebuilt by the next `/sync`. Fixing them in ASCENT's copy is a transient patch that gets blown away.

## Fix path

1. Upstream fix lands in `loom/` → replaces `set_reference` with `set_reference_data` in the three files above
2. `/sync py` distributes to `kailash-coc-claude-py` template
3. Downstream ASCENT `/sync` picks up the corrected examples

Tracked at [kailash-py#440](https://github.com/terrene-foundation/kailash-py/issues/440). No local action required in ASCENT until the issue lands.

## Related upstream bugs from this session

- [kailash-py#435](https://github.com/terrene-foundation/kailash-py/issues/435) — `kailash-mcp 0.2.1` bin script references wrong import path (`kailash.mcp.platform_server` instead of `kailash_mcp.platform_server`).
