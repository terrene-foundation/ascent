# ASCENT10 — AI Governance, Safety & Enterprise (Alignment, RL & Governance)

_Once you build a powerful system, how do you keep it safe, useful, and accountable?_

| Attribute     | Value                                                               |
| ------------- | ------------------------------------------------------------------- |
| Certificate   | Advanced (final module)                                             |
| Position      | 10 / 10                                                             |
| Scaffolding   | ~20% (imports and comments only, students build from API reference) |
| Prerequisites | Foundation Certificate, ASCENT07, ASCENT08, ASCENT09                |
| Time          | ~32 contact hours (8 exercises × 4h)                                |
| Quiz          | `modules/assessment/quizzes/quiz_ascent10.py`                       |

## Learning Outcomes

On completing M10 a student can:

1. Run LoRA / QLoRA / DoRA SFT with explicit parameter-savings calculation and adapter lifecycle
2. Derive and apply DPO (Bradley-Terry) and understand GRPO, ORPO, SimPO, KTO variants with beta tuning
3. Implement MDPs, Bellman equations, value iteration, Q-learning, and DQN from scratch
4. Train PPO with clipped objective, GAE, reward shaping, and policy gradient on real environments
5. Merge adapters with linear / SLERP / TIES / DARE strategies and export to ONNX
6. Compile and govern an organisation with `GovernanceEngine` + `compile_org()` + `Address` against EU AI Act and Singapore AI Verify
7. Build a governed agent with budget cascade, tool restrictions, monotonic tightening, and audit chain using `PactGovernedAgent`
8. Ship a fully governed ML system (Advanced Certificate capstone): alignment + PACT + Nexus deployment

## Lesson Inventory

| #    | Lesson                  | Theory                                                               | Kailash SDK                                                           | Exercise                                         |
| ---- | ----------------------- | -------------------------------------------------------------------- | --------------------------------------------------------------------- | ------------------------------------------------ |
| 10.1 | LoRA Fine-Tuning        | LoRA / QLoRA / DoRA, SFT, parameter savings, adapter lifecycle       | `AlignmentPipeline`, `AlignmentConfig`, `AdapterRegistry`             | LoRA SFT with parameter savings calculation      |
| 10.2 | Preference Alignment    | DPO derivation, Bradley-Terry, GRPO, ORPO, SimPO, KTO                | `AlignmentPipeline` (method="dpo")                                    | DPO with beta tuning and safety evaluation       |
| 10.3 | RL Fundamentals         | MDPs, Bellman equations, value iteration, Q-learning, DQN            | `RLTrainer`                                                           | MDP + Q-learning + DQN implementation            |
| 10.4 | PPO Training            | Clipped objective, GAE, reward shaping, policy gradient              | `RLTrainer` (PPO)                                                     | PPO on inventory management environment          |
| 10.5 | Model Merging & Export  | Linear merge, SLERP, TIES, DARE, quantisation                        | `AdapterRegistry`, `OnnxBridge`                                       | Merge adapters and export to ONNX                |
| 10.6 | AI Governance with PACT | EU AI Act, Singapore AI Verify, D/T/R grammar, operating envelopes   | `GovernanceEngine`, `compile_org()`, `Address`                        | YAML org → compile → verify → explain            |
| 10.7 | Governed Agents         | Budget cascade, tool restrictions, monotonic tightening, audit chain | `PactGovernedAgent`, `GovernanceContext`                              | Governed agent with budget and tool limits       |
| 10.8 | Advanced Capstone       | Full integration: alignment + PACT + Nexus deployment                | `AlignmentPipeline`, `GovernanceEngine`, `PactGovernedAgent`, `Nexus` | Governed ML system with multi-channel deployment |

## Datasets

- Singapore domain Q&A (SFT, 1000 pairs)
- Preference pairs (DPO, 500)
- Inventory demand (for RL exercises)
- Company reports (for governance exercises)

## Kailash Surface Area

M10 exercises the full governance and alignment stack.

| Package          | Floor     | Used for                                                                |
| ---------------- | --------- | ----------------------------------------------------------------------- |
| `kailash`        | `>=2.8.5` | Workflow orchestration for the capstone                                 |
| `kailash-ml`     | `>=0.9.0` | `RLTrainer`, `OnnxBridge`, `DriftMonitor` (for the capstone)            |
| `kailash-align`  | `>=0.3.1` | `AlignmentPipeline`, `AdapterRegistry`, adapter merge, `OnnxBridge`     |
| `kailash-pact`   | `>=0.8.1` | `GovernanceEngine`, `PactGovernedAgent`, `Address`, operating envelopes |
| `kailash-nexus`  | `>=2.0.1` | Multi-channel deployment (10.8 capstone)                                |
| `kailash-kaizen` | `>=2.7.3` | Agents wrapped by the governance layer                                  |

## PACT Grammar (Reinforced)

Same as M6 — see `specs/module-ascent06.md` § PACT Grammar. M10 teaches the D/T/R grammar at the _design level_, not just the API level: students must compile an organisation from a YAML spec and defend the accountability split.

## M10 vs M6 — The Deepening

M6 taught "can wrap an agent in PACT." M10 teaches "can design the governance envelope for a production system."

- **M6** — SFT / DPO / merge + wrap an agent; Foundation Cert capstone integrates every package
- **M10** — MDP foundations, PPO from first principles, DARE merging, operating-envelope design, full EU AI Act + Singapore AI Verify compliance

## Pedagogy Notes

- **Feature Engineering Spectrum: Aligned stage.** M10 closes the feature-engineering narrative: features are shaped by human preferences (DPO) and governance (operating envelopes). The model's behaviour is, at this stage, a function of aligned and governed inputs.
- **Advanced Cert finale**: 10.8 is the capstone for the Advanced Certificate and the full programme. It MUST produce a deployable governed ML system.
- **Governance = verifiable claims, not vibes**: students must produce audit chains, not just narrative descriptions. Auditors can re-run the agent and verify the audit trail.

## Active Deferrals

See `deferrals.md` § D1 — M10 exercises currently use raw `sklearn` for a substrate classifier in several lessons (10.2, 10.3, 10.4, 10.5, 10.7, 10.8). The sklearn substrate is a simple fixed backbone that lets students focus on governance and alignment without the confounding variable of choosing a model. Retrofit candidates: replace with `TrainingPipeline` + `ModelRegistry` lookup when kailash-ml ships the equivalent classification engines.

Scope guard: new exercises in M10 MUST NOT add new sklearn usage. The deferral covers the existing substrate only.

## Certificate Gate

Completing M10.8 (with all four capstone rubric dimensions met and a full PACT governance envelope — see `assessment.md`) is the gate for the Advanced Certificate.

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 10.
