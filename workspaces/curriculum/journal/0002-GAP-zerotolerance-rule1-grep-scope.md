# GAP — Zero-Tolerance Rule 1 regrep scope too narrow

**Date**: 2026-04-13
**Source**: Red team Round 5 self-review
**Status**: Fixed in session; lesson captured here for future red-team protocols

## The gap

When I fixed the `DriftMonitor.set_reference` → `set_reference_data` API rename earlier in the session, my verification grep only covered the directory I had edited (`modules/`) — I missed hits in `decks/`, `textbook/` (partially), and `.claude/skills/project/`. The Round 4 testing agent's report and my session summary both claimed "zero stale `set_reference` references across the session scope" based on that narrow grep.

Round 4's analyst agent widened the grep to `textbook/` and found 20+ hits there. Round 5 widened it further to `decks/` and `.claude/skills/project/` and found 5 more hits. Total missed: ~25 stale references across 5 files.

## Why it matters

Zero-Tolerance Rule 1 ("if you found it, you own it") requires fixing ALL found instances, not just the ones inside the directory tree I happened to edit. A narrow grep that reports "clean" gives false convergence.

The ASCENT curriculum is self-consistent now, but the session's claim-and-verify cycle produced TWO rounds that reported "clean" before the full scope was audited — an institutional risk for any future round-4-as-ceiling stopping rule.

## Lesson for future red-team protocols

- Any API rename must be verified via a tree-wide grep, not a scope-local grep. Command:
  ```bash
  grep -rn "<OLD_NAME>\b" . --exclude-dir=.venv --exclude-dir=.git --exclude-dir=workspaces/
  ```
- The exclusion of `workspaces/` is intentional: it's where the reports themselves live, and they may legitimately quote the old name in discussion text.
- Round 4's analyst agent prompt should be updated to include this widened grep pattern as a default check for any reported API rename.

## Evidence

```bash
# Round 3 session claim: "zero stale set_reference references"
# Reality after full sweep in Round 5:
$ grep -rn "set_reference\b" decks/ modules/ textbook/ .claude/skills/project/ \
    | grep -v "set_reference_data" | wc -l
# Before round 5 fixes: 25 hits
# After round 5 fixes: 0 hits
```
