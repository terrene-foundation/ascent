# ASCENT09 — Fine-Tuning, Alignment & RL (LLM Deep Dive)

_From prediction to reasoning and action. Build production agent systems._

| Attribute     | Value                                                       |
| ------------- | ----------------------------------------------------------- |
| Certificate   | Advanced                                                    |
| Position      | 9 / 10                                                      |
| Scaffolding   | ~25% (minimal structure, students build from documentation) |
| Prerequisites | Foundation Certificate, ASCENT07, ASCENT08                  |
| Time          | ~32 contact hours (8 exercises × 4h)                        |
| Quiz          | `modules/assessment/quizzes/quiz_ascent09.py`               |

## Learning Outcomes

On completing M9 a student can:

1. Explain decoder-only transformer architecture, KV cache, scaling laws, and the modern LLM timeline
2. Apply prompt engineering (zero-shot, few-shot, chain-of-thought) with structured extraction using `Delegate` + `Signature`
3. Build a RAG system with document chunking, embeddings, vector similarity, and retrieval
4. Evaluate RAG with hybrid search, re-ranking, and RAGAS metrics (faithfulness, answer relevance, context precision/recall)
5. Build agents with `ReActAgent` / `BaseAgent` / `Signature` + custom tools
6. Orchestrate multi-agent specialist systems with `Pipeline.router()` and supervisor patterns
7. Integrate agents with MCP: register tools, expose via `MCPServer`, connect agent-driven ML workflows
8. Deploy a RAG agent via `Nexus` multi-channel with session persistence

## Lesson Inventory

| #   | Lesson                    | Theory                                                            | Kailash SDK                            | Exercise                                  |
| --- | ------------------------- | ----------------------------------------------------------------- | -------------------------------------- | ----------------------------------------- |
| 9.1 | LLM Architecture          | Decoder-only transformers, KV cache, scaling laws, model timeline | `Delegate` (first call)                | LLM architecture and tokenisation         |
| 9.2 | Prompt Engineering        | Zero-shot, few-shot, chain-of-thought, structured extraction      | `Delegate`, `Signature`                | Prompt engineering with structured output |
| 9.3 | RAG Fundamentals          | Document chunking, embeddings, vector similarity, retrieval       | Kaizen RAG components                  | RAG system with document retrieval        |
| 9.4 | Advanced RAG              | Hybrid search, re-ranking, RAGAS evaluation metrics               | Kaizen RAG + evaluation                | RAG evaluation with faithfulness metrics  |
| 9.5 | Building Agents           | ReAct architecture, custom tools, `BaseAgent` with `Signature`    | `ReActAgent`, `BaseAgent`, `Signature` | Kaizen agents with custom tools           |
| 9.6 | Multi-Agent Orchestration | Specialist agents, `Pipeline.router()`, supervisor pattern        | `Pipeline`, coordination patterns      | Multi-agent specialist system             |
| 9.7 | MCP Integration           | MCPServer, tool registration, agent-driven ML via MCP             | `kailash_mcp.MCPServer`, MCP tools     | MCP server for ML tool exposure           |
| 9.8 | Agent Deployment Capstone | Multi-channel deployment, session persistence                     | `Nexus`, MCP, `Delegate`               | RAG agent deployed via Nexus              |

## Datasets

- Singapore company reports
- Singapore regulations (MAS / IMDA)

## Kailash Surface Area

| Package          | Floor     | Used for                                                       |
| ---------------- | --------- | -------------------------------------------------------------- |
| `kailash-kaizen` | `>=2.7.3` | `Delegate`, `Signature`, `BaseAgent`, `ReActAgent`, `Pipeline` |
| `kaizen-agents`  | `>=0.9.2` | RAG components, coordination patterns                          |
| `kailash-mcp`    | `>=0.2.3` | `MCPServer`, tool registration                                 |
| `kailash-nexus`  | `>=2.0.1` | Multi-channel deployment (9.8 capstone)                        |
| `kailash-align`  | `>=0.3.1` | Referenced in 9.1 for architecture discussion                  |

## M9 vs M5 — The Deepening

M5 taught "can use an agent." M9 teaches "understand what the agent is." This is intentional:

- **M5** — Signature / Delegate / ReAct at the API level, with focus on _how to build a working agent quickly_
- **M9** — LLM architecture, RAG theory, RAGAS evaluation, multi-agent orchestration at the _design level_

A student who completed M5 can ship an agent. A student who completed M9 can diagnose why an agent is hallucinating, decide between retrieval strategies, and design multi-agent coordination.

## Pedagogy Notes

- **Feature Engineering Spectrum: Learned & Contextual stage (continued).** RAG context is a runtime-dependent feature — the retrieved document chunks are features created at inference time.
- **Honest LLM architecture**: 9.1 MUST cover decoder-only transformers honestly (KV cache, attention bandwidth, scaling laws) — not just "LLMs are magic boxes."
- **RAGAS metrics are load-bearing**: 9.4's evaluation metrics are the difference between a demo and production. The quiz asks students to interpret RAGAS outputs on their own exercise runs.

## Active Deferrals

See `deferrals.md` § D3 — `kailash-mcp` CLI bin script broken. 9.7 uses the Python API only, so unaffected.

## Prerequisites for downstream modules

- M10 depends on M9 agent fluency for governed-agent exercises
- M10 depends on M9 RAG patterns for governance-aware retrieval

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 9.
