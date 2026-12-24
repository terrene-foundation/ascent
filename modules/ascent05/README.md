# Module 5: LLMs, AI Agents & RAG Systems

**Kailash**: Kaizen (Delegate, BaseAgent, Signature), kailash-ml (6 ML agents), kailash-mcp, Nexus | **Scaffolding**: 30%

## Lecture (3h)

- **5A** Large Language Models: tokenization (BPE), scaling laws, KV-cache. Module 8 teaches the transformer itself, with encoder-decoder and positional encodings
- **5B** RAG Architecture: chunking strategies, embedding models, hybrid retrieval, re-ranking, evaluation (faithfulness, relevance, correctness), graph RAG, agentic RAG
- **5C** Agent Architecture: perception-reasoning-action loop, Signature-based contracts (InputField/OutputField), CoT/ReAct/RAG agents, multi-agent A2A, ML agents, agent safety (prompt injection, cost budgets)

## Lab (3h) — 8 Exercises

1. LLM fundamentals: Delegate with a budget, agents with your own Signature
2. Chain-of-thought reasoning on customer clusters
3. A ReAct agent with four data tools
4. RAG over short SDK + Singapore regulatory texts: chunking, retrieval, rough RAGAS-style scores
5. MCP servers and tool integration for agent-driven ML
6. ML agents: advice from six agents (DataScientist → RetrainingDecision)
7. Multi-agent orchestration: supervisor-worker, sequential, parallel, handoff
8. Production deployment with Nexus: a protected web API with drift checks, plus a registered function and a session

## Datasets

Same e-commerce + credit datasets (agents reason over familiar data), Kailash SDK docs, Singapore AI Verify corpus
