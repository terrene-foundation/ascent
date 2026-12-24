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

1. Set up supervised fine-tuning (SFT) with LoRA / QLoRA in `AlignmentPipeline`, count the trained values, and track adapters in `AdapterRegistry`
2. Set up preference alignment (DPO), explain Bradley-Terry, and plan an LLM-as-judge evaluation
3. Train an RL policy with PPO using `RLTrainer`, `env_registry`, `policy_registry`
4. Explain how linear merging, TIES and DARE combine adapters, and when to merge one adapter into its base model with `AdapterMerger`
5. Define an organisation in YAML, compile via PACT `compile_org()`, and verify access with `Address`
6. Put agent tools behind a `PactGovernedAgent` with monotonic tightening, fail-closed enforcement, and audit chains
7. Operate multi-agent governance at scale with clearances and tool restrictions
8. Ship a full governed ML platform (Foundation Certificate capstone) integrating every Foundation skill

## Lesson Inventory

| #   | Lesson                     | Theory                                          | Kailash SDK                                               | Exercise                                   |
| --- | -------------------------- | ----------------------------------------------- | --------------------------------------------------------- | ------------------------------------------ |
| 6.1 | SFT Fine-Tuning            | LoRA / QLoRA / DoRA, adapter lifecycle          | `AlignmentPipeline`, `AlignmentConfig`, `AdapterRegistry` | SFT setup with adapter tracking            |
| 6.2 | Preference Alignment       | DPO, Bradley-Terry, LLM-as-judge                | `AlignmentPipeline` (method="dpo"), `evaluator`           | DPO and QLoRA setup, LLM-as-judge plan     |
| 6.3 | RL Fundamentals            | Bellman equations, PPO, reward design           | `RLTrainer`, `env_registry`, `policy_registry`            | PPO on inventory management environment    |
| 6.4 | Model Merging & Evaluation | Linear merge, TIES, DARE, quantisation          | `AdapterRegistry`, `AdapterMerger`                        | Merging concepts and adapter lifecycle     |
| 6.5 | AI Governance with PACT    | EU AI Act, Singapore AI Verify, D/T/R grammar   | `GovernanceEngine`, `compile_org()`, `Address`            | Define org in YAML, compile, verify access |
| 6.6 | Governed Agents            | Monotonic tightening, fail-closed, audit chains | `PactGovernedAgent`, `GovernanceContext`, `RoleEnvelope`  | Allowed and blocked tool calls under PACT  |
| 6.7 | Agent Governance at Scale  | Clearances, tool restrictions, multi-agent gov  | `GovernanceEngine`, `PactGovernedAgent`                   | Multi-agent governance with an audit trail |
| 6.8 | Foundation Capstone        | All packages integrated, production readiness   | Core SDK → DataFlow → ML → Kaizen → PACT → Nexus → Align  | Full governed ML platform                  |

## Datasets

All data is synthetic unless noted (see `datasets.md`, "What is committed today"):

- `ascent06/sg_domain_qa` (1,000 question-answer pairs, 6.1)
- `ascent06/preference_pairs` (500 rows that repeat 20 pairs, 6.2)
- `ascent03/sg_credit_scoring` (100,000 loan applications, 6.7)
- 6.3 simulates its inventory environment and 6.8 its loan data in the exercise; 6.4, 6.5 and 6.6 define their models, organisations and rules there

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

- **D** — Department
- **T** — Team
- **R** — Role

An address shows where a role stands. `D1-R1` is the role that heads the first department, and `D1-R1-R1` is the first role that reports to it. The engine follows these addresses to trace every agent back to a person.

Operating envelopes constrain along the canonical five dimensions: **Financial, Operational, Temporal, Data Access, Communication**. Specs and exercises MUST use these exact five names — synonyms and reorderings are BLOCKED.

## Pedagogy Notes

- **Setup, not training, in 6.1 and 6.2**: `kailash-align` 0.3.1 cannot train with the locked `trl` 1.0.0 (it passes settings that `trl` no longer accepts). The exercises set up the pipelines, show the training call and mark all example losses as made up. Restore real training when the two versions fit again.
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
