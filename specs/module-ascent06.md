# ASCENT06 — Alignment, Governance, RL & Production

_Fine-tuning, governance, RL, and the Foundation Certificate capstone._

| Attribute     | Value                                         |
| ------------- | --------------------------------------------- |
| Certificate   | Foundation (final module)                     |
| Position      | 6 / 10                                        |
| Scaffolding   | ~20% for 6.1-6.7, ~40% for 6.8 capstone       |
| Prerequisites | ASCENT01-05                                   |
| Time          | ~32 contact hours (8 exercises × 4h)          |
| Quiz          | `modules/assessment/quizzes/quiz_ascent06.py` |

## Learning Outcomes

On completing M6 a student can:

1. Run supervised fine-tuning (SFT) with LoRA / QLoRA / DoRA adapter lifecycle using `AlignmentPipeline`
2. Apply preference alignment (DPO) with Bradley-Terry and LLM-as-judge evaluation
3. Train an RL policy with PPO using `RLTrainer`, `env_registry`, `policy_registry`
4. Merge SFT and DPO adapters with linear / SLERP / TIES, quantise, and export to ONNX
5. Define an organisation in YAML, compile via PACT `compile_org()`, and verify access with `Address`
6. Wrap a ReActAgent in a `PactGovernedAgent` with monotonic tightening, fail-closed enforcement, and audit chains
7. Operate multi-agent governance at scale with budget cascades and tool restrictions
8. Ship a full governed ML platform (Foundation Certificate capstone) integrating every Foundation skill

## Lesson Inventory

| #   | Lesson                     | Theory                                             | Kailash SDK                                                   | Exercise                                    |
| --- | -------------------------- | -------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------- |
| 6.1 | SFT Fine-Tuning            | LoRA / QLoRA / DoRA, adapter lifecycle             | `AlignmentPipeline`, `AlignmentConfig`, `AdapterRegistry`     | SFT on small model with adapter tracking    |
| 6.2 | Preference Alignment       | DPO, Bradley-Terry, LLM-as-judge                   | `AlignmentPipeline` (method="dpo"), `evaluator`               | DPO with LLM-as-judge evaluation            |
| 6.3 | RL Fundamentals            | Bellman equations, PPO, reward design              | `RLTrainer`, `env_registry`, `policy_registry`                | PPO on inventory management environment     |
| 6.4 | Model Merging & Evaluation | Linear merge, SLERP, TIES, quantisation            | `AdapterRegistry`, `kailash-align` merge, `OnnxBridge`        | Merge SFT + DPO adapters, evaluate, export  |
| 6.5 | AI Governance with PACT    | EU AI Act, Singapore AI Verify, D/T/R grammar      | `GovernanceEngine`, `compile_org()`, `Address`                | Define org in YAML, compile, verify access  |
| 6.6 | Governed Agents            | Monotonic tightening, fail-closed, audit chains    | `PactGovernedAgent`, `GovernanceContext`, `RoleEnvelope`      | Wrap ReActAgent with PACT enforcement       |
| 6.7 | Agent Governance at Scale  | Budget cascade, tool restrictions, multi-agent gov | `PactGovernedAgent`, `AuditChain`, `kaizen_agents.governance` | Multi-agent governance with budget cascades |
| 6.8 | Foundation Capstone        | All packages integrated, production readiness      | Core SDK → DataFlow → ML → Kaizen → PACT → Nexus → Align      | Full governed ML platform                   |

## Datasets

- Domain Q&A corpus (SFT, 1000 pairs)
- Preference pairs (DPO, 500 pairs)
- Gymnasium environments for RL

## Kailash Surface Area

M6 is the first module where **all 8 Kailash packages** are touched, and the capstone integrates every single one.

| Package            | Floor     | Used in M6                                                   |
| ------------------ | --------- | ------------------------------------------------------------ |
| `kailash`          | `>=2.8.5` | Workflow orchestration for the capstone                      |
| `kailash-ml`       | `>=0.9.0` | `RLTrainer`, `OnnxBridge`                                    |
| `kailash-dataflow` | `>=2.0.6` | Persistence in the capstone                                  |
| `kailash-nexus`    | `>=2.0.1` | Multi-channel deployment in the capstone                     |
| `kailash-kaizen`   | `>=2.7.3` | Agents wrapped by the governance layer                       |
| `kailash-pact`     | `>=0.8.1` | `GovernanceEngine`, `PactGovernedAgent`, operating envelopes |
| `kailash-align`    | `>=0.3.1` | `AlignmentPipeline`, `AdapterRegistry`, merge                |
| `kailash-mcp`      | `>=0.2.3` | Tool registration for governed agents                        |

## PACT Grammar (Required Knowledge)

Per `.claude/rules/terrene-naming.md`, PACT uses the D/T/R accountability grammar:

- **D** — Do (agents that perform actions)
- **T** — Trust (agents that own decisions)
- **R** — Review (agents that audit)

Operating envelopes constrain along the canonical five dimensions: **Financial, Operational, Temporal, Data Access, Communication**. Specs and exercises MUST use these exact five names — synonyms and reorderings are BLOCKED.

## Pedagogy Notes

- **Foundation Certificate finale**: 6.8 is the capstone for the entire Foundation Certificate. It MUST integrate skills from M1 through M6 with extra scaffolding (+20%) to keep the integration cognitive load manageable.
- **Governance is a lens, not a layer**: students should leave M6 thinking of governance as something that wraps existing agents, not as a separate system.
- **Alignment before production**: the SFT → DPO → merge → serve sequence is the production alignment workflow students will see again in M9 and M10.

## Active Deferrals

None specific to M6.

## Certificate Gate

Completing M6.8 (with all four capstone rubric dimensions met — correctness, framework discipline, persistence, observability — see `assessment.md`) is the gate for the Foundation Certificate.

## Prerequisites for downstream modules

M7-M10 assume Foundation Certificate competence. Notably, M10 deepens M6's alignment / RL / governance content — M6 is the introductory pass and M10 is the masters-level pass.

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 6.
