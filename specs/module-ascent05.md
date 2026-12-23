# ASCENT05 — LLMs, AI Agents & RAG Systems

_Build intelligent agents, then deploy them at scale._

| Attribute     | Value                                                 |
| ------------- | ----------------------------------------------------- |
| Certificate   | Foundation                                            |
| Position      | 5 / 10                                                |
| Scaffolding   | ~30% (most logic stripped, imports + structure given) |
| Prerequisites | ASCENT01-04                                           |
| Time          | ~32 contact hours (8 exercises × 4h)                  |
| Quiz          | `modules/assessment/quizzes/quiz_ascent05.py`         |

## Learning Outcomes

On completing M5 a student can:

1. Define a Kaizen `Signature` with `InputField` / `OutputField` and call a `Delegate` agent for structured output
2. Implement chain-of-thought reasoning with `ChainOfThoughtAgent`
3. Build a ReAct agent with reasoning + action loops, tool selection, and cost budgeting
4. Build a RAG system with chunking, retrieval, and RAGAS evaluation using `RAGResearchAgent`
5. Register tools with an MCP server and connect them to an agent
6. Orchestrate the 6 ML agents (DataScientist, FeatureEngineer, ModelSelector, Evaluator, Deployer, etc.) into an agent-driven ML pipeline
7. Run multi-agent orchestration with `SupervisorWorkerPattern`, `SequentialPattern`, `ParallelPattern`
8. Deploy a multi-channel agent system via `Nexus` + middleware + session management

## Lesson Inventory

| #   | Lesson                         | Theory / Practice                                     | Kailash SDK                                                            | Exercise                               |
| --- | ------------------------------ | ----------------------------------------------------- | ---------------------------------------------------------------------- | -------------------------------------- |
| 5.1 | LLM Fundamentals & Kaizen      | Tokenisation, scaling laws, structured output         | `Kaizen`: `Signature`, `InputField`, `OutputField`, `Delegate`         | `Delegate` + `SimpleQAAgent`           |
| 5.2 | Chain-of-Thought               | Step-by-step reasoning, CoT vs direct answering       | `ChainOfThoughtAgent`                                                  | CoT on clustering results from M4      |
| 5.3 | ReAct Agents                   | Reasoning + action loops, tool selection, cost budget | `ReActAgent`, custom tools                                             | ReAct with DataExplorer / polars tools |
| 5.4 | RAG Systems                    | Chunking, retrieval, RAGAS evaluation, HyDE           | `RAGResearchAgent`                                                     | RAG over SDK + regulatory docs         |
| 5.5 | MCP Servers & Tools            | MCP protocol, tool registration, agent-driven ML      | `kailash_mcp.MCPServer`, MCP tools                                     | MCP server for tool integration        |
| 5.6 | ML Agent Pipeline              | LLMs augmenting ML lifecycle, double opt-in           | 6 ML agents: `DataScientist`, `FeatureEngineer`, `ModelSelector`, etc. | Full 6-agent pipeline                  |
| 5.7 | Multi-Agent Orchestration      | A2A, supervisor-worker, sequential, parallel, handoff | `SupervisorWorkerPattern`, `SequentialPattern`, `ParallelPattern`      | Multi-agent A2A orchestration          |
| 5.8 | Production Deployment Capstone | Multi-channel deployment, middleware, session mgmt    | `Nexus`, middleware, `Delegate`                                        | Nexus multi-channel deployment         |

## Datasets

- E-commerce + credit (familiar data from prior modules — reduces cognitive load)
- Kailash SDK docs (RAG corpus — dogfooding the SDK)
- Singapore AI Verify corpus (for 5.4 RAG + 5.5 tools)

## Kailash Surface Area

| Package          | Floor     | Used for                                                                |
| ---------------- | --------- | ----------------------------------------------------------------------- |
| `kailash-kaizen` | `>=2.7.3` | `Signature`, `InputField`, `OutputField`, `BaseAgent`, `Delegate`       |
| `kaizen-agents`  | `>=0.9.2` | 6 ML agents, coordination patterns, `ChainOfThoughtAgent`, `ReActAgent` |
| `kailash-mcp`    | `>=0.2.3` | `MCPServer`, tool registration                                          |
| `kailash-nexus`  | `>=2.0.1` | Multi-channel deployment (5.8 capstone)                                 |

## API Contracts (Locked)

- Model names MUST come from `.env` via `os.environ["OPENAI_PROD_MODEL"]` or equivalent. Hardcoded model names are BLOCKED — see `.claude/rules/env-models.md`.
- `MCPServer` import resolves via both `from kailash_mcp import MCPServer` and `from kailash_mcp.server import MCPServer`. Canonical form: short import. Both forms are valid; the quiz answer key for 5.5 treats the short form as canonical and the explicit form as a valid distractor.

## Pedagogy Notes

- **Familiar data, unfamiliar tooling**: M5 deliberately re-uses M3-M4 datasets so students' attention is entirely on the agent paradigm, not on learning a new domain.
- **Agents as amplifiers of prior ML work**: 5.6 is the payoff lesson — the 6-agent pipeline operates on the clustering outputs from M4 and the supervised models from M3.
- **MCP is a protocol, not a product**: 5.5 teaches tool registration as a generalisation students will need in M9 and M10.

## Active Deferrals

See `deferrals.md` § D3 — `kailash-mcp` CLI bin script is broken in 0.2.x. Exercises use the Python API only, so student work is unaffected. Instructors demoing the CLI need to be aware until the upstream fix ships.

## Prerequisites for downstream modules

- M6 assumes Kaizen `Signature` / `Delegate` fluency
- M9 revisits LLM agents at deeper level (LLM architecture, decoder-only transformers) — M5 is the "can use an agent" level
- M10 depends on M5 agent patterns for governed agent exercises

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 5.
