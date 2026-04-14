---
type: DISCOVERY
date: 2026-04-14
created_at: 2026-04-14T04:00:00.081Z
author: agent
session_id: d22dcfde-0259-4331-914d-0342a6ce5141
project: ascent
topic: specs/ directory creation triggered by COC sync introducing specs-authority.md
phase: redteam
tags: [specs, sync, convergence, red-team]
---

# DISCOVERY — specs/ directory creation triggered by COC sync

## What happened

COC sync 3.4.0 → 3.4.3 pulled `rules/specs-authority.md` into ASCENT. That rule's MUST Rule 1 requires every project to have a `specs/` directory with `_index.md`. Red team round 6 surfaced this as a HIGH finding — the prior round 5 convergence baseline was silently invalidated by the sync.

## What was built

17-file `specs/` directory (1,394 lines total), organized by domain ontology:

- Cross-cutting specs: `_index.md`, `curriculum-structure.md`, `delivery-contract.md`, `frameworks.md`, `datasets.md`, `assessment.md`, `deferrals.md`
- Per-module specs: `module-ascent01.md` through `module-ascent10.md`

Content distilled from `workspaces/curriculum/briefs/expanded-curriculum-v5.md` and AST/grep-verified against the `modules/` source tree. Every file stays under the 300-line split threshold from specs-authority.md MUST Rule 8.

## Key artifact: deferrals.md

`specs/deferrals.md` codifies the 4 active deferrals (D1 sklearn/torch, D2 stale DriftMonitor API, D3 kailash-mcp CLI, D4 dataset size gaps) with upstream issue links and acceptance criteria. This prevents the "deferred forever" ratchet — every deferral now has a concrete condition under which it must be resolved.

## Impact

Phase commands (`/analyze`, `/implement`, `/redteam`, `/codify`) now read `specs/_index.md` before acting, selecting only the relevant spec files. This addresses the alignment drift failure modes that motivated specs-authority.md: brief-to-plan lossy compression, phase transition context thinning, and multi-session amnesia.

## For Discussion

- What if a `/sync` pull introduces a new MUST rule that invalidates convergence mid-session rather than between sessions — should `/sync` automatically trigger a re-convergence check?
- The specs were derived from the v5 brief, but the brief itself hasn't been updated since the engine-first retrofit changed M7/M8/M9 exercise scope. Should the brief be retired now that specs/ is the authority, or kept as a historical record?
- Given that `deferrals.md` creates an explicit contract for when deferrals expire, what happens if the upstream SDK ships a partial fix (e.g., kailash-ml ships clustering but not dimensionality reduction) — does D1 partially retire or stay active until full coverage?
