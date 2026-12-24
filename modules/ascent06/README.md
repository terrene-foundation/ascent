# Module 6: Alignment, Governance, RL & Production Deployment

**Kailash**: Align, PACT, kailash-ml (RLTrainer), Nexus | **Scaffolding**: 20%

## Lecture (3h)

- **6A** Fine-Tuning & Alignment: LoRA/QLoRA/DoRA theory, RLHF pipeline, DPO/GRPO, alignment data quality, evaluation (perplexity, BERTScore, LLM-as-judge), catastrophic forgetting trade-offs
- **6B** AI Governance: EU AI Act (risk tiers, GPAI rules), Singapore AI Verify, ISAGO, MAS guidelines, PACT D/T/R grammar, operating envelopes, bias/fairness metrics, algorithmic auditing, model cards
- **6C** RL & Advanced Topics: MDPs, Bellman equations, DQN, PPO, SAC, practical RL (dynamic pricing, recommendations), multi-modal AI, federated learning, differential privacy

## Lab (3h) — 8 Exercises

1. SFT fine-tuning with AlignmentPipeline and AdapterRegistry
2. DPO / QLoRA alignment with LLM-as-judge evaluation
3. RL fundamentals: PPO on inventory management environment
4. Model merging: how linear merging, TIES and DARE work, and when to merge an adapter
5. AI governance with PACT: define org in YAML, compile, verify access
6. Governed agents: check tool calls with PactGovernedAgent, one allowed and one blocked
7. Agent governance at scale: clearances, tool restrictions, audit trail
8. Capstone: full governed ML platform (all packages integrated)

## Datasets

All data is synthetic, written by a program, unless noted.

- `ascent06/sg_domain_qa` (1,000 question-answer pairs, 6.1)
- `ascent06/preference_pairs` (500 rows that repeat 20 pairs, 6.2)
- `ascent03/sg_credit_scoring` (100,000 loan applications, 6.7)
- 6.3 simulates its inventory environment and 6.8 its loan data in the exercise; 6.4, 6.5 and 6.6 define their models, organisations and rules there
