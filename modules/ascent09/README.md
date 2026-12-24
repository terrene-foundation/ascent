# Module 9: Fine-Tuning, Alignment & RL

**Kailash**: Align (AlignmentPipeline, AdapterRegistry, reward_registry), kailash-ml (OnnxBridge, TrainingPipeline, ModelRegistry), Kaizen (Delegate, Signature) | **Scaffolding**: 25%

**Prerequisites**: M5 (Kaizen agents, RAG, MCP, Nexus), M6 (SFT, DPO, RL, PACT), M8 (transformer internals, BERT/GPT, fine-tuning)

## Lecture (3h)

- **9A** LoRA Internals: low-rank decomposition, effective rank, gradient flow, rank selection heuristics
- **9B** Preference Alignment: Bradley-Terry model, DPO derivation from RLHF, reward model elimination
- **9C** GRPO: group-relative advantage estimation, verifiable rewards, comparison with PPO, DeepSeek-R1
- **9D** Constitutional AI: critique-revision loop, principle chaining, Singapore regulatory context
- **9E-H** Inference, Safety & Evaluation: quantization (INT8/FP16), KV cache, speculative decoding, reward hacking, red-teaming, adversarial fine-tuning

## Lab (3h) — 8 Exercises

| Ex  | Title                                              | Objective                                                                                                                                                                 | Key Frameworks                                                                       |
| --- | -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| 1   | LoRA Internals and Rank Selection                  | Derive LoRA from first principles — SVD decomposition, forward pass, stable-rank heuristic — then set up AlignmentPipeline with the same settings                         | Align: AlignmentPipeline, LoRAConfig                                                 |
| 2   | DPO Derivation and Reward Modeling                 | Derive DPO from RLHF — implement Bradley-Terry model, DPO loss, gradient check — see the effect of beta, and test an LLM judge against preference labels                  | Align: AlignmentPipeline(method="dpo"), AdapterRegistry; Kaizen: Delegate, Signature |
| 3   | GRPO and Group Relative Policy Optimization        | Implement GRPO objective (within-group score normalisation), verifiable reward functions, clipped update, and compare its baseline with PPO                               | Align: AlignmentPipeline(method="grpo"), reward_registry                             |
| 4   | Constitutional AI and Self-Critique                | Build a CAI critique-revision pipeline with Singapore-specific principles (MAS AML, PDPA) and score the answers before and after                                          | Kaizen: Delegate, Signature                                                          |
| 5   | Inference Optimization and Quantization            | Implement INT8 quantization, KV cache with sliding-window eviction, and speculative decoding; work out throughput vs latency                                              | kailash-ml: OnnxBridge                                                               |
| 6   | Reward Hacking and Goodhart's Law                  | Demonstrate proxy reward gaming, simulate KL-regularisation, see why a reward ensemble can fail, and train a small reward model                                           | kailash-ml: TrainingPipeline, ModelRegistry                                          |
| 7   | Safety Evaluation and Red-Teaming                  | Build rule-based jailbreak classifier, attack prompts from templates and a gradient-free suffix search; measure one model's success rate against attacks; build DPO pairs | Kaizen: Signature, Delegate; Align: AlignmentPipeline                                |
| 8   | Capstone — Full Fine-Tuning and Alignment Pipeline | Plan the complete pipeline: SFT → reward model (trained) → DPO → GRPO → export sizes → simulated safety report → honest attestation                                       | Align: AlignmentPipeline, AdapterRegistry, LoRAConfig; kailash-ml: OnnxBridge        |

## Learning Outcomes

By the end of this module, students can:

- Derive LoRA mathematically and implement low-rank decomposition from first principles
- Derive the DPO loss from the RLHF objective and explain why it eliminates the separate reward model
- Implement GRPO with group-relative advantage estimation and explain how its baseline differs from the one in PPO
- Build a Constitutional AI pipeline that critiques and revises outputs against regulatory principles
- Implement INT8 quantization, KV cache management, and speculative decoding for inference optimisation
- Identify proxy reward gaming, and explain when KL-regularisation and reward ensembles help
- Build red-teaming tools that measure the attack success rate of a model
- Plan a full fine-tuning pipeline from the M9 techniques, and write an attestation that states what was only simulated

## Datasets

- `data/ascent09/sg_company_reports.parquet` — SG company text (LoRA fine-tuning, inference benchmarking, CAI)
- `data/ascent09/sg_regulations.parquet` — Singapore regulatory Q&A (GRPO verifiable rewards, reward hacking)
- `data/ascent10/preference_pairs.parquet` — DPO preference pairs (chosen/rejected responses)
- `data/ascent10/sg_domain_qa.parquet` — Singapore domain Q&A (capstone SFT)
- `data/ascent09/safety_prompts.parquet` — Jailbreak and adversarial prompts (extra practice; the exercises do not use it)
