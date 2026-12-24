# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 5 — AI-Resilient Assessment Questions

LLMs, AI Agents & RAG Systems
Covers: Delegate, CoT, ReAct, RAGResearchAgent, MCP, ML agents,
        multi-agent patterns, Nexus deployment
"""

QUIZ = {
    "module": "ASCENT05",
    "title": "LLMs, AI Agents & RAG Systems",
    "questions": [
        # ── Lesson 1: LLM fundamentals and Delegate ───────────────────────
        {
            "id": "5.1.1",
            "lesson": "5.1",
            "type": "code_debug",
            "difficulty": "foundation",
            "question": (
                "A student runs Delegate in Exercise 1 but ignores the mandatory cost budget. "
                "The script runs for 20 minutes and incurs a $47 API charge. "
                "What two things are wrong with this setup?"
            ),
            "code": (
                "from kaizen_agents import Delegate\n"
                "import os\n"
                "\n"
                "delegate = Delegate(\n"
                "    model='gpt-4o',  # Bug 1: hardcoded model name\n"
                "    # Bug 2: missing budget_usd\n"
                ")\n"
                "async for event in delegate.run('Analyse this entire 500MB dataset in detail'):\n"
                "    print(event)"
            ),
            "options": [
                "A) delegate.run() should be awaited, not iterated; Delegate does not support async for",
                "B) The import path is wrong; Delegate should be imported from kaizen.agents",
                "C) (1) Model name is hardcoded; must use os.environ['DEFAULT_LLM_MODEL']; (2) budget_usd is missing; every Delegate in Module 5 sets one to limit the spending",
                "D) 500MB datasets cannot be processed by Delegate; use DataExplorer first",
            ],
            "answer": "C",
            "explanation": (
                "Two violations from the Module 5 mandatory setup: "
                "(1) Hardcoded model names are prohibited — use os.environ.get('DEFAULT_LLM_MODEL'). "
                "This is a zero-tolerance rule per env-models.md. "
                "(2) budget_usd limits the spending over several runs. "
                "For an agent with tools, also set max_turns, which limits the model calls in one run. "
                "Correct: Delegate(model=os.environ['DEFAULT_LLM_MODEL'], budget_usd=2.0, max_turns=15)"
            ),
            "learning_outcome": "Apply mandatory Delegate setup: env-based model name and cost budget",
        },
        {
            "id": "5.1.2",
            "lesson": "5.1",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "In Exercise 1, you compare Delegate (autonomous) vs SimpleQAAgent "
                "(built-in Signature). Running both on the same data analysis question, "
                "Delegate takes 8 API calls and returns a comprehensive answer, "
                "while SimpleQAAgent takes 1 API call and returns a structured dict. "
                "For a production system that answers 10,000 customer queries per day about "
                "their account data, which approach is preferable and why?"
            ),
            "options": [
                "A) SimpleQAAgent — 1 API call per query vs 8 means ~8× lower cost at 10,000 queries/day. Its fixed Signature also asks for the same named fields every time, so code can read the answer after a check. Delegate's autonomous multi-step reasoning is valuable for complex one-off analysis, not high-volume standardised queries",
                "B) Delegate — more API calls means more thorough analysis",
                "C) Delegate — structured output is not important for customer queries",
                "D) Both are identical in cost; Delegate just shows its work",
            ],
            "answer": "A",
            "explanation": (
                "Delegate's TAOD loop (Think-Act-Observe-Decide) is designed for autonomous exploration "
                "of open-ended problems — it deliberately uses multiple calls to build context. "
                "For a standardised question with a known answer structure, SimpleQAAgent's "
                "fixed Signature is 8× cheaper and returns a dictionary with named fields. "
                "Kaizen does not check the types of these fields, so your own code checks them before use. "
                "At 10,000 queries/day: Delegate ≈ 80,000 API calls vs SimpleQAAgent ≈ 10,000. "
                "This is the core trade-off between Delegate (autonomy) and Signature agents (efficiency)."
            ),
            "learning_outcome": "Choose between Delegate and Signature agents based on query volume and structure",
        },
        # ── Lesson 2: Chain-of-thought and structured reasoning ───────────
        {
            "id": "5.2.1",
            "lesson": "5.2",
            "type": "architecture_decision",
            "difficulty": "intermediate",
            "question": (
                "You are building a credit risk explanation agent that must output a "
                "structured JSON with fields: risk_level, primary_factors (list), "
                "recommended_action, and confidence_score. "
                "Should you use a raw Delegate.run() call or build a custom Signature "
                "with InputField/OutputField? Explain the key advantage of the Signature approach "
                "for a regulated financial service."
            ),
            "options": [
                "A) Custom Signature — it names the required fields in one place, so every call asks for the same fields and an auditor can read the contract. Kaizen reports an error when a field is missing, but it does not check types or values and does not ask again. Your code must check the answer before anything uses it",
                "B) Raw Delegate — more flexible and handles edge cases better",
                "C) Both are equivalent; parse the Delegate output with json.loads()",
                "D) Signature agents cannot produce JSON output; use a post-processing function",
            ],
            "answer": "A",
            "explanation": (
                "A Signature lists the input and output fields. The agent asks the model for exactly these fields. "
                "When a field is missing, the result holds an 'error' entry instead of an answer. "
                "A wrong type or an impossible value passes through: confidence_score could arrive as text. "
                "Kaizen does not retry. For a regulated credit decision, check the 'error' entry, the types and "
                "the ranges in your own code, and stop or ask a person when a check fails."
            ),
            "learning_outcome": "Use a Kaizen Signature as a field contract and check the answer in your own code",
        },
        # ── Lesson 3: ReAct agents with tools ────────────────────────────
        {
            "id": "5.3.1",
            "lesson": "5.3",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "An agent that follows the ReAct pattern, as in Exercise 3, produces this trace:\n\n"
                "  Thought: I need to understand the data distribution first\n"
                "  Action: profile_data('sg_credit_scoring')\n"
                "  Observation: 15,000 rows, default_rate=8.2%, 12 features, 3 alerts\n"
                "  Thought: I should check for highly correlated features before recommending engineering\n"
                "  Action: check_correlations(threshold=0.8)\n"
                "  Observation: income x employment_income corr=0.91 (HIGH)\n"
                "  Thought: One of the pair should be removed or combined\n"
                "  Answer: Remove employment_income; it is 91% correlated with income...\n\n"
                "What does this trace demonstrate about ReAct vs one model call without tools, "
                "and when would you choose ReAct?"
            ),
            "options": [
                "A) ReAct is always slower; use a single call for all production scenarios",
                "B) The trace shows ReAct made two unnecessary tool calls; one call would suffice",
                "C) ReAct agents cannot call tools that use DataExplorer",
                "D) The trace shows ReAct's Reason-Act-Observe loop: the agent produces an intermediate thought, calls a tool, observes the result, and reasons again before acting. This is preferable to a single call when the answer depends on the data, and when you want to see and audit the exact tool calls and intermediate observations — useful for regulated workflows where explainability of the agent's decision process is required",
            ],
            "answer": "D",
            "explanation": (
                "A single call without tools can only answer from the text in its prompt. "
                "A ReAct agent calls a tool, reads the result and reasons again. "
                "In Exercise 3 the Delegate reports each step as an event: "
                "ToolCallStart when it calls a tool and ToolCallEnd with the result. "
                "In regulated ML workflows, being able to audit 'the agent checked correlations "
                "after it profiled the data' is a record that a single answer cannot give."
            ),
            "learning_outcome": "Contrast ReAct's tool-call trace with a single model call for auditability",
        },
        {
            "id": "5.3.2",
            "lesson": "5.3",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student's agent never uses the tool_profile_data function. "
                "The agent always responds with generic analysis. What is wrong?"
            ),
            "code": (
                "from kaizen_agents import Delegate\n"
                "\n"
                "async def tool_profile_data(dataset_name: str) -> str:\n"
                '    """Profile a dataset using DataExplorer."""\n'
                "    # ... implementation ...\n"
                "    return profile_summary\n"
                "\n"
                "agent = Delegate(\n"
                "    model=os.environ['DEFAULT_LLM_MODEL'],\n"
                "    budget_usd=3.0,\n"
                "    # Bug: the agent is never given the tool\n"
                ")\n"
                "async for event in agent.run('Analyse the credit dataset'):\n"
                "    ..."
            ),
            "options": [
                "A) tool_profile_data must be decorated with @agent.tool to be registered",
                "B) A Delegate cannot use async tools; make tool_profile_data synchronous",
                "C) The tool is not registered: create a ToolRegistry, call registry.register(name=..., description=..., parameters=..., executor=tool_profile_data), and pass tools=registry to the Delegate. Without it, the agent has no tools to call and can only answer from its prompt",
                "D) The function signature must include 'self' to be registered as an agent tool",
            ],
            "answer": "C",
            "explanation": (
                "The model only knows the tools in the ToolRegistry that the Delegate receives. "
                "It sees each tool's name, description and parameters, and asks for a call. "
                "Without a registry, the agent writes an answer without ever calling a function. "
                "Writing the function is not enough: the registry connects it to the model."
            ),
            "learning_outcome": "Register tools in a ToolRegistry and pass it to the Delegate",
        },
        # ── Lesson 4: RAG systems ─────────────────────────────────────────
        {
            "id": "5.4.1",
            "lesson": "5.4",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You are building a RAG system to answer questions about Singapore financial "
                "regulations from a 2,000-page PDF corpus. Your colleague suggests "
                "chunking all documents into 512-token chunks with 50-token overlap. "
                "What problem does overlap solve, and what is the risk of chunks that are too small?"
            ),
            "options": [
                "A) Overlap reduces storage requirements; small chunks are always more precise",
                "B) Smaller chunks are always better because retrieval precision increases",
                "C) Overlap is only needed for code documents; regulatory PDFs do not need it",
                "D) Overlap prevents context loss at chunk boundaries — a sentence about 'the penalty' makes no sense if 'the regulation' was in the previous chunk. Chunks that are too small (e.g., 100 tokens) cause the retrieved context to lack enough information for the LLM to answer, leading to hallucination as the model fills in missing context",
            ],
            "answer": "D",
            "explanation": (
                "Chunking with overlap ensures that concepts split across chunk boundaries "
                "appear in at least one complete chunk. "
                "For regulatory text, a provision might reference a definition from the previous paragraph — "
                "without overlap, the retrieval system might return the provision but not its definition. "
                "Very small chunks (< 200 tokens) also reduce the information density per retrieved chunk, "
                "forcing the system to retrieve more chunks and increasing the chance of irrelevant context."
            ),
            "learning_outcome": "Explain chunk overlap trade-offs for RAG over long-form regulatory documents",
        },
        # ── Lesson 5: MCP servers ─────────────────────────────────────────
        {
            "id": "5.5.1",
            "lesson": "5.5",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student creates an MCP server but agents cannot discover the tools. "
                "What is wrong with this setup?"
            ),
            "code": (
                "from kailash_mcp import MCPServer\n"
                "\n"
                "server = MCPServer(name='ml_tools')\n"
                "\n"
                "# Bug: the function is defined, but the server does not know about it\n"
                "async def profile_data(dataset_name: str) -> str:\n"
                '    """Profile a dataset."""\n'
                "    return await _run_profiler(dataset_name)\n"
                "\n"
                "server.run()"
            ),
            "options": [
                "A) The @server.tool() decorator is missing — it registers the function as a tool before server.run(); without it, the server starts but gives clients an empty tool list",
                "B) MCPServer must be imported from kailash_mcp.server, not kailash_mcp",
                "C) The server needs a port number before any client can list its tools",
                "D) A tool must return a dictionary with a status field, not a string",
            ],
            "answer": "A",
            "explanation": (
                "MCP tool discovery works by clients sending tools/list — the server returns its registry. "
                "If no tools are registered, the server returns an empty list and agents have nothing to call. "
                "The correct pattern from Exercise 5:\n"
                "@server.tool()\n"
                "async def profile_data(dataset_name: str) -> str: ...\n"
                "The name, description and parameters come from the function's name, docstring and type hints."
            ),
            "learning_outcome": "Register tools with MCPServer before starting to enable agent discovery",
        },
        {
            "id": "5.5.2",
            "lesson": "5.5",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "The MCP standard has two transports: stdio and Streamable HTTP. "
                "Your team wants to deploy the ML tools server so that multiple agents "
                "running in different processes can connect to it simultaneously. "
                "Which transport is required and why?"
            ),
            "options": [
                "A) stdio — it supports multiple simultaneous connections via process forking",
                "B) MCPServer cannot serve multiple clients; deploy one server per agent",
                "C) Both transports support multi-client connections equally",
                "D) Streamable HTTP — the server runs at a web address, so many clients can connect to it over a network. With stdio, each client starts its own copy of the server and talks to it through a pipe, so clients cannot share one server",
            ],
            "answer": "D",
            "explanation": (
                "With stdio, the client starts the server as a program: one server process per client. "
                "It is appropriate for local development and for tools on the same computer. "
                "With Streamable HTTP, one server listens at a URL and many agents send it "
                "independent tool calls. Streamable HTTP replaced the older HTTP + SSE transport. "
                "Not every library supports every transport: the kailash-mcp version in this course "
                "runs a server over stdio or WebSocket, so check before you plan a shared server."
            ),
            "learning_outcome": "Select a network transport for an MCP server that several clients share",
        },
        # ── Lesson 6: ML agents ───────────────────────────────────────────
        {
            "id": "5.6.1",
            "lesson": "5.6",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "You build an ML agent using Delegate that autonomously trains and evaluates "
                "a credit model. The agent's task prompt includes 'choose the best model'. "
                "After running, the agent reports AUC=0.91 on the training set. "
                "What governance violation has occurred and what should the prompt "
                "have specified to prevent it?"
            ),
            "options": [
                "A) The agent evaluated on training data, not a held-out test set — this is a data leakage violation. The prompt should specify: 'evaluate on the held-out test set only; training set performance is not a valid model selection criterion'. Without this constraint, the agent optimises in-sample fit, producing a model that is overfit and misleading",
                "B) No violation — the agent correctly maximised the AUC metric",
                "C) The violation is using AUC instead of F1-score; the prompt should specify F1",
                "D) The violation is using Delegate for model training; only TrainingPipeline may train models",
            ],
            "answer": "A",
            "explanation": (
                "An autonomous agent given a vague goal ('choose the best model') will optimise "
                "whatever metric it can measure most easily. Training set AUC is trivially improvable "
                "by overfitting. Agents need explicit constraints: 'use train/test split from PreprocessingPipeline', "
                "'report test set metrics only', 'do not tune hyperparameters on the test set'. "
                "This is a concrete example of why agent operating envelopes matter — "
                "covered in Module 6's PACT governance exercises."
            ),
            "learning_outcome": "Identify data leakage risk in autonomous ML agent prompts and write corrective constraints",
        },
        # ── Lesson 7: Multi-agent patterns ────────────────────────────────
        {
            "id": "5.7.1",
            "lesson": "5.7",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You are designing a multi-agent ML pipeline with three stages: "
                "feature engineering, model training, and evaluation. "
                "Some parts can run at the same time, but training needs the finished features. "
                "Which Kaizen pattern is appropriate, and what does SupervisorWorkerPattern "
                "provide that three independent Delegate instances do not?"
            ),
            "options": [
                "A) Three independent Delegate instances — simpler and equivalent to SupervisorWorkerPattern",
                "B) SupervisorWorkerPattern only works for sequential pipelines; use asyncio.gather() for concurrent execution",
                "C) SupervisorWorkerPattern — the supervisor splits the request into tasks, assigns them to workers, and collects the results through a shared memory. Three independent Delegates have none of this. The pattern does not repair failures by itself: you call check_failures() and reassign_task() on the supervisor, and you start training only after the features are ready",
                "D) SupervisorWorkerPattern requires a shared database; use it only when persisting intermediate results",
            ],
            "answer": "C",
            "explanation": (
                "SupervisorWorkerPattern provides: "
                "(1) delegate(): the supervisor turns one request into tasks and assigns them to workers; "
                "(2) a shared memory, where workers leave their results; "
                "(3) aggregate_results(): the supervisor combines the results of one request. "
                "It does not know that training depends on the features, and it does not retry. "
                "Your code runs the tasks in the right order, asks check_failures() and calls reassign_task(). "
                "asyncio.gather() runs calls at the same time, but it has no tasks, memory or summary."
            ),
            "learning_outcome": "Distinguish SupervisorWorkerPattern coordination from independent Delegate execution",
        },
        # ── Lesson 8: Nexus deployment ────────────────────────────────────
        {
            "id": "5.8.1",
            "lesson": "5.8",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student deploys a workflow via Nexus, but every request to /predict "
                "returns 404. What two things are wrong?"
            ),
            "code": (
                "from nexus import Nexus\n"
                "\n"
                "app = Nexus()\n"
                "app.start()\n"
                "\n"
                "app.register('credit_scoring', credit_scoring_workflow)"
            ),
            "options": [
                "A) Nexus must be imported from kailash.nexus, not nexus",
                "B) app.start() keeps running until the server stops, so the line app.register(...) is never reached: register first. The address is also wrong: Nexus offers a registered workflow at /workflows/credit_scoring/execute, not at /predict",
                "C) workflow must be built with workflow.build() before registering with Nexus",
                "D) Nexus requires an explicit port number: Nexus(port=8080)",
            ],
            "answer": "B",
            "explanation": (
                "app.start() blocks: the lines after it run only when the server has stopped. "
                "register() needs a name and a workflow, and the name becomes part of the address. "
                "Correct pattern: register first, then start:\n"
                "app = Nexus()\n"
                "app.register('credit_scoring', credit_scoring_workflow)\n"
                "app.start()\n"
                "Then send POST requests to /workflows/credit_scoring/execute."
            ),
            "learning_outcome": "Register a workflow by name before app.start() and call it at /workflows/{name}/execute",
        },
        {
            "id": "5.8.2",
            "lesson": "5.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You need to expose a credit scoring workflow via REST API with state "
                "maintained across requests (e.g., a user's session history). "
                "Nexus provides app.create_session(). "
                "What does a Nexus session give you, and what do you still need when the history "
                "must survive a restart?"
            ),
            "options": [
                "A) A session saves the history in a database, so you need nothing else",
                "B) A session encrypts the history, so you only need to keep its id secret",
                "C) A session works only for MCP; a REST API cannot use it",
                "D) One id and one dictionary that code for REST, CLI and MCP can share. It is a plain dictionary in the memory of one program: it does not expire, and it is lost at a restart. For history that must last, or that several copies of the server share, store it in a database under the session id",
            ],
            "answer": "D",
            "explanation": (
                "app.create_session() returns an id, and app.sync_session(id, channel) returns the session's "
                "dictionary, so a user who starts on one channel can continue on another. "
                "Nexus keeps these dictionaries in memory. They do not expire, a restart deletes them, and a "
                "second copy of the server does not see them. "
                "For multi-turn credit assessments, save the history in a database, for example with DataFlow."
            ),
            "learning_outcome": "Explain what an in-memory Nexus session offers and when a database is needed",
        },
        # ── Additional questions covering lessons 1–8 breadth ─────────────
        {
            "id": "5.1.3",
            "lesson": "5.1",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "After one run you read two properties of a Delegate with budget_usd=2.0:\n\n"
                "  delegate.consumed_usd      0.19\n"
                "  delegate.budget_remaining  1.81\n\n"
                "The analysis quality is good. A manager asks: 'Can we run this for all "
                "200 customer segments instead of 1?' "
                "What is the estimated total cost and what governance change is needed?"
            ),
            "options": [
                "A) Cost = $0.19 × 200 = $38; no governance change needed",
                "B) Estimated cost: $0.19 × 200 = $38 if each segment requires similar analysis. The current budget_usd=2.0 is insufficient — a human operator must explicitly authorise a higher budget (e.g., budget_usd=50.0) before scaling to 200 runs. The budget is a governance gate, not just a soft limit",
                "C) Delegate automatically scales; no cost estimation is possible before running",
                "D) Run all 200 segments in one call by passing all data in a single prompt",
            ],
            "answer": "B",
            "explanation": (
                "Linear cost scaling: $0.19 × 200 = $38. "
                "A budget of $2.00 is used up after about 10 segments ($2.00 / $0.19 ≈ 10). "
                "consumed_usd is a rough estimate from the tokens and the model name, so plan a margin. "
                "The budget_usd parameter is a governance gate — "
                "the Delegate refuses further runs once the budget is used up. "
                "A human must explicitly set the higher budget: the agent cannot self-authorise."
            ),
            "learning_outcome": "Estimate LLM cost at scale and identify when human budget authorisation is required",
        },
        {
            "id": "5.2.2",
            "lesson": "5.2",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "You build a credit risk agent whose Signature has the field "
                "confidence_score: float = OutputField(description='From 0 to 1'). "
                "The LLM occasionally returns confidence_score = 1.2, and the value reaches your database. "
                "Why does the Signature not stop it, and what should you add?"
            ),
            "options": [
                "A) Change confidence_score: float to confidence_score: str and parse manually",
                "B) Clamp the value: min(1.0, max(0.0, score)). The database then holds only valid numbers",
                "C) The type and the description tell the model what you want, but Kaizen does not check the value. Check it yourself after agent.run(): put the result into a Pydantic model with confidence_score: float = Field(ge=0.0, le=1.0). For 1.2, Pydantic raises ValidationError, and your code decides what happens next, such as asking again or sending the case to a person",
                "D) Instruct the LLM in the system prompt to always return values between 0 and 1",
            ],
            "answer": "C",
            "explanation": (
                "Pydantic checks ge=0.0 and le=1.0 when your code builds the model from the result. "
                "Kaizen does not do this for you and does not ask the model again: you write that step. "
                "Clamping turns 1.2 into 1.0, so a faulty answer looks like full confidence. "
                "An instruction in the prompt makes a wrong value less likely but cannot rule it out."
            ),
            "learning_outcome": "Check the values of a Signature agent's answer with a Pydantic model in your own code",
        },
        {
            "id": "5.4.2",
            "lesson": "5.4",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student's RAGResearchAgent returns hallucinated answers for regulatory questions. "
                "The retrieval step finds relevant documents but the LLM ignores them. "
                "What common prompt construction error causes this?"
            ),
            "code": (
                "context_docs = retriever.search(query, top_k=5)\n"
                "context_text = '\\n'.join([doc.content for doc in context_docs])\n"
                "\n"
                "# Bug: context is appended after the question\n"
                'prompt = f"""\n'
                "Answer the following question about Singapore financial regulations:\n"
                "{query}\n"
                "\n"
                "Here are some relevant documents:\n"
                "{context_text}\n"
                '"""'
            ),
            "options": [
                "A) top_k=5 is too many documents; reduce to top_k=1",
                "B) The question appears before the context — LLMs generate the answer token-by-token and may begin answering before reading the context. Place the context before the question: 'Here are relevant documents:\\n{context_text}\\n\\nBased ONLY on the above, answer: {query}'",
                "C) context_text must be formatted as JSON, not plain text",
                "D) RAGResearchAgent handles prompt construction internally; never build prompts manually",
            ],
            "answer": "B",
            "explanation": (
                "Large language models generate autoregressively — the answer tokens are influenced "
                "by what came before them in the prompt. "
                "If the question appears first, the model may begin generating a plausible-sounding "
                "answer from its parametric memory before encountering the retrieved context. "
                "Placing context first and using an explicit grounding instruction "
                "('based ONLY on the above') reduces hallucination by anchoring the model "
                "to the retrieved documents."
            ),
            "learning_outcome": "Structure RAG prompts with context before question to reduce hallucination",
        },
        {
            "id": "5.6.2",
            "lesson": "5.6",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You are building an ML agent that autonomously selects and trains models. "
                "The agent has access to TrainingPipeline, ModelRegistry.promote_model(), and DataExplorer. "
                "A security review flags: 'The agent can promote its own trained models to production.' "
                "Which ASCENT06 concept solves this, and what is the most robust change to "
                "prevent self-promotion?"
            ),
            "options": [
                "A) A PACT role envelope that does not allow the action promote_model, and a check in your tool: call engine.verify_action(role_address, 'promote_model') and call ModelRegistry.promote_model() only when verdict.allowed is True. Removing the tool also helps, but the envelope keeps the rule in one place, for every tool, and records each decision",
                "B) Remove ModelRegistry.promote_model() from the agent's tool list. Nothing else is worth doing, because no other code could ever promote a model",
                "C) Use DriftMonitor to detect if the agent is promoting models too frequently",
                "D) The agent should be trusted to make promotion decisions autonomously",
            ],
            "answer": "A",
            "explanation": (
                "Removing the tool limits what the agent can call. It is a good first step. "
                "A role envelope limits what the role may do: set_role_envelope() stores the allowed and blocked "
                "actions, and verify_action() answers with a verdict and records it. "
                "PACT does not watch your code by itself: the rule works only where your code calls "
                "verify_action() and obeys the verdict. Put the check inside the promotion tool."
            ),
            "learning_outcome": "Apply PACT permission restriction vs tool removal for agent deployment authority control",
        },
        {
            "id": "5.7.2",
            "lesson": "5.7",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "In a multi-agent ML pipeline, the Feature Engineering Agent produces a feature "
                "set and the Training Agent consumes it. The training fails because the feature "
                "columns contain null values that the feature agent did not clean. "
                "How should the inter-agent handoff be structured to catch this before "
                "the training agent starts, and which Kailash classes describe the contract?"
            ),
            "options": [
                "A) The training agent should silently skip null columns",
                "B) Use asyncio.gather() to run both agents in parallel; the training agent will detect nulls",
                "C) Pass raw Polars DataFrames between agents; type checking is the training agent's responsibility",
                "D) Describe the handoff with a FeatureSchema in which each column is a FeatureField(nullable=False). The declaration alone does not stop the training, so add your own check between the two agents: count the null values of these columns, and do not start the Training Agent when there are any",
            ],
            "answer": "D",
            "explanation": (
                "FeatureField(nullable=False) states that a column must not hold null values. "
                "TrainingPipeline does not check this for you, so check it at the handoff: "
                "df[field.name].null_count() must be 0 for every such field. FeatureStore.compute() makes the "
                "same check and raises ValueError, if you use a feature store. "
                "A training crash after hours becomes a clear message within seconds."
            ),
            "learning_outcome": "Describe an inter-agent handoff with a FeatureSchema and check it before the next agent starts",
        },
        {
            "id": "5.3.3",
            "lesson": "5.3",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Your ReAct agent is given a 15-feature credit dataset and the task "
                "'identify which features to keep'. The agent's trace shows:\n\n"
                "  Action: check_correlations(threshold=0.8)\n"
                "  Observation: income x employment_income corr=0.91\n"
                "  Thought: employment_income is redundant; drop it\n"
                "  Answer: Drop employment_income\n\n"
                "The agent stopped after one tool call without profiling the data first. "
                "Why is this incomplete, and what did the agent miss by not calling "
                "profile_data before check_correlations?"
            ),
            "options": [
                "A) The agent is correct; correlation is the only relevant feature selection criterion",
                "B) The agent should have run more correlation checks with different thresholds",
                "C) Without profiling first, the agent does not know: (1) null rates — a feature with 40% nulls should be dropped regardless of correlation; (2) cardinality — a near-unique identifier column is harmful even if not correlated; (3) DataExplorer alerts that might flag other issues. The complete ReAct trace should profile_data → interpret alerts → check_correlations → synthesise",
                "D) profile_data is optional; the agent chose the more efficient path",
            ],
            "answer": "C",
            "explanation": (
                "Feature selection requires holistic data understanding, not just correlation. "
                "A proper ReAct trace profiles first: DataExplorer identifies nulls, high-cardinality columns, "
                "constant features, and distribution alerts. "
                "Only after understanding the full data quality picture does correlation analysis "
                "make sense. The agent's shortcut might recommend keeping a feature that has "
                "60% nulls (unacceptable for training) because it appeared uncorrelated."
            ),
            "learning_outcome": "Design complete ReAct tool sequences that profile before performing feature selection",
        },
        {
            "id": "5.5.3",
            "lesson": "5.5",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "After deploying the MCP server in Exercise 5, you notice the profile_data tool "
                "is being called 500 times per minute by a runaway agent loop. "
                "The DataExplorer computation is expensive (2 seconds per call). "
                "Which two changes to the MCPServer configuration address this?"
            ),
            "options": [
                "A) Increase the server's max_workers to handle more concurrent calls",
                "B) Restart the MCP server to clear the runaway agent's connection",
                "C) (1) Give the server a login provider (auth_provider=...) and a rate limit for the tool: MCPServer applies rate limits only when a login provider is set; (2) Add result caching: @server.tool(cache_key='profile', cache_ttl=300) returns cached results for repeated identical inputs within 5 minutes — the DataExplorer result for the same dataset does not change within seconds",
                "D) Change the transport to stdio to limit concurrent connections",
            ],
            "answer": "C",
            "explanation": (
                "Rate limiting (calls/minute per client) prevents a single misbehaving agent from "
                "monopolising the server. The client receives a rate limit error and must back off. "
                "Result caching returns the cached DataExplorer output for repeated calls on the "
                "same dataset within the TTL window — 500 identical calls cost the same as 1. "
                "The rate limit needs a login provider. Caching works without one. Rate limiting addresses abuse, "
                "caching addresses inefficiency."
            ),
            "learning_outcome": "Apply MCPServer rate limiting and result caching to prevent runaway agent tool abuse",
        },
        {
            "id": "5.8.3",
            "lesson": "5.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You deploy the credit scoring Kaizen agent via Nexus as a REST endpoint. "
                "During a load test, you observe that agent responses are inconsistent: "
                "the same credit application gets different risk scores on consecutive calls. "
                "All requests share one Delegate that was created when the server started. "
                "Which of the following explains this, and what should you change?"
            ),
            "options": [
                "A) LLM temperature causes randomness; temperature=0.0 alone solves the problem",
                "B) Two causes: the shared agent remembers earlier conversations, so the second call is answered with the first one in mind, and the LLM picks words with some randomness. Create a new agent inside the endpoint for each request, and set temperature=0.0. Let a trained model compute the score, and let the agent only explain it",
                "C) Inconsistency only occurs with streaming responses; use blocking calls",
                "D) The Nexus load balancer routes requests to different instances; add sticky sessions",
            ],
            "answer": "B",
            "explanation": (
                "(1) A Delegate remembers its conversation. When all requests share one, an applicant's data can "
                "also reach another applicant's answer. A new agent per request solves both problems. "
                "A Nexus session does not: it is a dictionary for your own notes and does not reset an agent. "
                "(2) A temperature above 0 adds randomness. Even at 0.0 an LLM can vary a little, "
                "so the score itself should come from a trained model, as in Exercise 8."
            ),
            "learning_outcome": "Identify a shared agent's memory and LLM randomness as sources of inconsistent answers",
        },
        {
            "id": "5.2.3",
            "lesson": "5.2",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student builds a Kaizen agent with a custom Signature but the agent "
                "always returns the same answer regardless of the input. "
                "What is the structural bug?"
            ),
            "code": (
                "from kaizen import Signature, InputField, OutputField\n"
                "from kaizen.core.base_agent import BaseAgent\n"
                "\n"
                "class CreditRiskSignature(Signature):\n"
                '    """Assess credit risk from customer features."""\n'
                "    customer_profile: str = InputField(description='Customer features')\n"
                "    risk_level: str = OutputField(description='low/medium/high')\n"
                "    explanation: str = OutputField(description='Reasoning')\n"
                "\n"
                "agent = BaseAgent(config=config, signature=CreditRiskSignature())\n"
                "result = agent.run()  # Bug: no input is passed"
            ),
            "options": [
                "A) OutputField must come before InputField in the class definition",
                "B) agent.run() is called with no arguments, so the customer_profile InputField is never filled. The correct call passes the input by name: result = agent.run(customer_profile=profile_text). Without the input, the LLM receives no customer data and generates a generic response",
                "C) BaseAgent requires the model to be set via agent.configure(), not in its config",
                "D) Signature classes must inherit from BaseSignature, not Signature",
            ],
            "answer": "B",
            "explanation": (
                "A BaseAgent receives its inputs as keyword arguments of run(). "
                "Each InputField in the Signature corresponds to one keyword argument. "
                "Calling run() without arguments means the prompt contains no customer data, "
                "so the agent can only generate a generic answer. "
                "The fix: agent.run(customer_profile='income 45,000, debt ratio 0.42')"
            ),
            "learning_outcome": "Pass InputField values as keyword arguments of agent.run()",
        },
        {
            "id": "5.4.3",
            "lesson": "5.4",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You are building a RAG system for Singapore MAS regulations. "
                "After embedding and indexing 2,000 regulatory pages, "
                "retrieval returns 5 chunks per query. "
                "A compliance officer asks: 'How do you ensure the answer cites the exact "
                "regulation section, not just a paraphrase?' "
                "Which metadata field must be stored with each chunk, "
                "and how does the agent include it in the response?"
            ),
            "options": [
                "A) Store chunk_text only; regulation sections can be inferred from the content",
                "B) Use a reranker to put the most authoritative chunk first; the first chunk's source is the citation",
                "C) Citations are the compliance officer's responsibility; RAG only needs to answer correctly",
                "D) Store source_url, page_number, and section_heading with each chunk as metadata. Configure the RAG agent's Signature with an OutputField for citations: List[Citation] where Citation includes source, section, and excerpt. Instruct the agent to populate citations from the retrieved chunk metadata, not to generate them from parametric memory",
            ],
            "answer": "D",
            "explanation": (
                "Citations must be grounded in retrieved metadata, not LLM-generated guesses. "
                "If source metadata is not stored with each chunk, the agent cannot cite accurately — "
                "it would hallucinate plausible-sounding section references. "
                "A typed Citation OutputField in the Signature ensures every answer includes "
                "structured citation data, which your code can check against the stored metadata. "
                "The agent is instructed: 'cite only from the provided document metadata'."
            ),
            "learning_outcome": "Design RAG chunk metadata schema to enable accurate regulation section citations",
        },
        {
            "id": "5.6.3",
            "lesson": "5.6",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Your ML agent uses DataExplorer as a tool and receives this alert:\n\n"
                "  ALERT [CORRELATION] column_pair=('income', 'employment_income') r=0.91\n"
                "  ALERT [MISSING] column='credit_score' null_fraction=0.34\n"
                "  ALERT [CONSTANT] column='currency' unique_values=1\n\n"
                "The agent must recommend feature engineering actions for each alert. "
                "What is the correct recommendation for each alert type?"
            ),
            "options": [
                "A) Drop all flagged columns; alerts always mean the feature is useless",
                "B) CORRELATION (r=0.91): keep income, drop employment_income (or create ratio feature). MISSING (34%): add binary indicator is_credit_score_null; impute with median. CONSTANT (currency=1): drop immediately — a constant feature has zero information and will cause issues in some models",
                "C) CORRELATION: keep both columns. MISSING: drop the column. CONSTANT: encode as ordinal",
                "D) Only the CONSTANT alert requires action; the others are informational",
            ],
            "answer": "B",
            "explanation": (
                "CORRELATION: keeping both correlated features is redundant and inflates the feature space. "
                "For income/employment_income, keep the more complete/interpretable one or engineer a ratio. "
                "MISSING (34%): dropping would lose all information. A binary indicator preserves "
                "the MNAR signal (missing = no credit history). Median imputation handles the rest. "
                "CONSTANT: a feature with one unique value has zero variance — it contributes nothing "
                "to any model and may cause division-by-zero in normalisation."
            ),
            "learning_outcome": "Map DataExplorer alert types to correct feature engineering actions",
        },
        {
            "id": "5.7.3",
            "lesson": "5.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student uses the supervisor-worker pattern, but the final report contains "
                "no results from the workers. What is the bug?"
            ),
            "code": (
                "from kaizen_agents.patterns.patterns import create_supervisor_worker_pattern\n"
                "\n"
                "as_json = {'response_format': {'type': 'json_object'}}\n"
                "pattern = create_supervisor_worker_pattern(\n"
                "    num_workers=2, model=os.environ['DEFAULT_LLM_MODEL'],\n"
                "    supervisor_config=as_json, worker_config=as_json,\n"
                "    coordinator_config=as_json,\n"
                ")\n"
                "tasks = pattern.delegate('Engineer features, then plan the training')\n"
                "\n"
                "# Bug: a step is missing here\n"
                "report = pattern.aggregate_results(tasks[0]['request_id'])\n"
                "print(report)"
            ),
            "options": [
                "A) delegate() only creates the tasks and assigns them. No worker has run yet. Before aggregate_results(), let each worker do its tasks: for worker in pattern.workers: for task in worker.get_assigned_tasks(): worker.execute_task(task)",
                "B) delegate() should be run(), not delegate()",
                "C) aggregate_results() needs the list of tasks, not a request_id",
                "D) SupervisorWorkerPattern supports only one worker; set num_workers=1",
            ],
            "answer": "A",
            "explanation": (
                "delegate() asks the supervisor to split the request and writes the tasks to the shared memory. "
                "Workers do not start by themselves: execute_task() runs one task and writes its result to the "
                "same memory. aggregate_results(request_id) then reads the results of that request. "
                "Every task of one delegate() call carries the same request_id. "
                "The as_json settings are needed too: these agents read their answers from JSON, and the "
                "pattern does not ask the model for JSON unless you tell it to."
            ),
            "learning_outcome": "Follow the delegate, execute_task, aggregate_results steps of SupervisorWorkerPattern",
        },
    ],
}

if __name__ == "__main__":
    for q in QUIZ["questions"]:
        print(f"\n{'=' * 60}")
        print(f"[{q['id']}] ({q['type']}) — Lesson {q['lesson']}  [{q['difficulty']}]")
        print(f"{'=' * 60}")
        print(q["question"])
        if q.get("code"):
            print(f"\n```python\n{q['code']}\n```")
        for opt in q["options"]:
            print(f"  {opt}")
        print(f"\nAnswer: {q['answer']}")
