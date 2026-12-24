# ASCENT09 — Fine-Tuning, Alignment & RL

_From prediction to preference. How a language model is adapted, aligned and tested._

| Attribute     | Value                                                       |
| ------------- | ----------------------------------------------------------- |
| Certificate   | Advanced                                                    |
| Position      | 9 / 10                                                      |
| Scaffolding   | ~25% (minimal structure, students build from documentation) |
| Prerequisites | Foundation Certificate (above all M5 and M6), ASCENT08      |
| Time          | ~32 contact hours (8 exercises × 4h)                        |
| Quiz          | `modules/assessment/quizzes/quiz_ascent09.py`               |

## Learning Outcomes

On completing M9 a student can:

1. Derive LoRA, count its trained values, and choose a rank from an error curve and the stable rank
2. Derive the DPO loss from the RLHF objective, use the Bradley-Terry model, and test an LLM judge against preference labels
3. Implement GRPO with group-relative advantages and checkable rewards, and explain how its baseline differs from PPO
4. Build a constitutional AI pipeline that critiques and revises answers against regulatory principles
5. Implement INT8 quantisation, a KV cache and speculative decoding, and estimate their effect on memory and speed
6. Recognise reward hacking, and explain when a KL penalty or a reward ensemble helps
7. Build red-teaming tools, measure attack success rates, and turn successful attacks into preference pairs
8. Plan a full alignment pipeline and write an attestation that states what was only simulated

## Lesson Inventory

| #   | Lesson                                  | Theory                                                                    | Kailash SDK                                            | Exercise                                             |
| --- | --------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------ | ---------------------------------------------------- |
| 9.1 | LoRA Internals and Rank Selection       | Low-rank decomposition, scaling (alpha / rank), stable rank               | `AlignmentPipeline`, `LoRAConfig`                      | LoRA from scratch, rank selection                    |
| 9.2 | DPO and Reward Modelling                | Bradley-Terry, DPO derivation, effect of beta, LLM-as-judge               | `AlignmentPipeline` (method="dpo"), `Delegate`         | DPO loss with gradient check, judge test             |
| 9.3 | GRPO                                    | Group-relative advantage, checkable rewards, comparison with PPO          | `AlignmentPipeline` (method="grpo"), `reward_registry` | GRPO objective and reward functions                  |
| 9.4 | Constitutional AI and Self-Critique     | Critique and revision loop, chaining of principles                        | `Delegate`, `Signature`                                | Critique and revision with Singapore principles      |
| 9.5 | Inference Optimisation and Quantisation | INT8, KV cache, sliding window, speculative decoding                      | `OnnxBridge`                                           | Quantisation, KV cache, speculative decoding by hand |
| 9.6 | Reward Hacking and Goodhart's Law       | Proxy rewards, KL penalty, reward ensembles                               | `TrainingPipeline`, `ModelRegistry`                    | Reward hacking simulation, small reward model        |
| 9.7 | Safety Evaluation and Red-Teaming       | Jailbreak detection, attack templates, suffix search, attack success rate | `Delegate`, `Signature`, `AlignmentPipeline`           | Red-teaming tools and DPO pairs                      |
| 9.8 | Alignment Capstone                      | SFT → reward model → DPO → GRPO → export sizes → safety report            | `AlignmentPipeline`, `AdapterRegistry`, `OnnxBridge`   | Planned pipeline with an honest attestation          |

## Datasets

- `ascent09/sg_company_reports` (9.1, 9.4, 9.5)
- `ascent09/sg_regulations` (9.3, 9.6, 9.7, 9.8)
- `ascent10/preference_pairs` (9.2, 9.8; 500 rows that repeat 20 pairs, so split by question)
- `ascent10/sg_domain_qa` (9.8)
- `ascent09/safety_prompts` is extra practice material; no exercise loads it

## Kailash Surface Area

| Package          | Floor     | Used for                                                                                   |
| ---------------- | --------- | ------------------------------------------------------------------------------------------ |
| `kailash`        | `>=2.8.5` | `ConnectionManager` for stored models                                                      |
| `kailash-align`  | `>=0.3.1` | `AlignmentPipeline`, `AlignmentConfig`, `LoRAConfig`, `AdapterRegistry`, `reward_registry` |
| `kailash-ml`     | `>=0.9.0` | `TrainingPipeline`, `ModelRegistry`, `OnnxBridge`, `ModelVisualizer`                       |
| `kailash-kaizen` | `>=2.7.3` | `Signature`                                                                                |
| `kaizen-agents`  | `>=0.9.2` | `Delegate`                                                                                 |

## M9 vs M6 — The Deepening

- **M6** — set up SFT and DPO, train a PPO policy, register and merge adapters
- **M9** — derive the methods and build their core by hand: LoRA, the DPO loss, GRPO, quantisation, reward models and red-teaming

A student who completed M6 can configure an alignment run. A student who completed M9 can explain why a run went wrong: a leaked test split, a hacked reward, or a rate based on three samples.

## Pedagogy Notes

- **Setup, not training**: `kailash-align` 0.3.1 cannot train with the locked `trl` 1.0.0, because it passes settings that `trl` no longer accepts (`max_seq_length`, `max_prompt_length`, `kl_coef`). A GPU does not change this. The exercises build the maths by hand, set up the pipelines, and only show the training call.
- **Simulated results are marked**: made-up losses and practice entries carry a note in the code and in the output. The 9.8 attestation MUST name its evidence as simulated and MUST NOT claim compliance.
- **OnnxBridge limits**: it exports scikit-learn and LightGBM models. For a language model, 9.5 and 9.8 only work out sizes.
- **Small samples**: 9.2, 9.7 and 9.8 use few examples. The text says so, and the quiz asks students to judge such numbers.

## Active Deferrals

None specific to M9.

## Prerequisites for downstream modules

- M10 builds on M9's honest reporting for its model cards and attestations
- M10 builds on M9's red-teaming for its lesson on adversarial robustness

## Source of Truth

The exercises in `modules/ascent09/` and its `README.md`. `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 9 describes an earlier plan (LLM architecture, RAG, agents, MCP). Those topics are taught in M5.
