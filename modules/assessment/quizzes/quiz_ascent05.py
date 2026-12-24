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
                "A student builds a data analysis chat with a Delegate. Users ask follow-up questions "
                "all day, and in the evening the bill is $47. "
                "Which two things in this setup break the rules of Module 5?"
            ),
            "code": (
                "from kaizen_agents import Delegate\n"
                "\n"
                "delegate = Delegate(\n"
                "    model='gpt-4o',\n"
                ")\n"
                "\n"
                "async def chat(questions):\n"
                "    for question in questions:  # hundreds of questions a day\n"
                "        async for event in delegate.run(question):\n"
                "            print(event)"
            ),
            "options": [
                "A) delegate.run() is iterated and not awaited, and print() cannot show an event",
                (
                    "B) The import path is wrong (it must be kaizen.agents), and model= is not a valid "
                    "argument"
                ),
                "C) The model name is written in the code, and the Delegate has no budget_usd",
                (
                    "D) A Delegate can answer only one question, and the setting multi_turn=True is missing"
                ),
            ],
            "answer": "C",
            "explanation": (
                "(1) Read the model name from the environment, with os.environ['DEFAULT_LLM_MODEL']. Then"
                " you can change to a cheaper model without changing the code. (2) Every Delegate in "
                "Module 5 sets budget_usd. The Delegate adds up the estimated cost of its runs. Once the "
                "total reaches budget_usd, the next run gives a BudgetExhausted event and no answer. The "
                "budget cannot stop one long run halfway. For an agent with tools, also set max_turns, "
                "which limits the model calls in one run. Correct: "
                "Delegate(model=os.environ['DEFAULT_LLM_MODEL'], budget_usd=2.0)"
            ),
            "learning_outcome": "Apply mandatory Delegate setup: env-based model name and cost budget",
        },
        {
            "id": "5.1.2",
            "lesson": "5.1",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "Exercise 1 uses a Delegate and a SimpleQAAgent (built-in Signature). "
                "Suppose you give a Delegate some data tools and ask both agents the same question. "
                "The Delegate makes 8 model calls and writes a long answer, "
                "while SimpleQAAgent makes 1 call and returns a dictionary with named fields. "
                "For a production system that answers 10,000 similar customer questions per day, "
                "with the account data already in the prompt, which approach is preferable and why?"
            ),
            "options": [
                (
                    "A) SimpleQAAgent: 1 model call instead of 8, and it asks for the same named fields every"
                    " time"
                ),
                (
                    "B) Delegate: its 8 model calls check one another, so its answers need no further check"
                ),
                (
                    "C) Delegate: a program can read its long answer more easily than a dictionary with named"
                    " fields"
                ),
                (
                    "D) Either one: a provider charges per question, so 8 model calls cost the same as 1"
                ),
            ],
            "answer": "A",
            "explanation": (
                "A Delegate with tools works in a loop: it calls a tool, reads the result and decides "
                "what to do next. This suits open-ended problems, such as a complex analysis that you do "
                "once. But every step is another model call, and more calls do not guarantee a correct "
                "answer. At 10,000 questions/day: Delegate ≈ 80,000 model calls, SimpleQAAgent ≈ 10,000, "
                "at a far lower cost. SimpleQAAgent's fixed Signature returns a dictionary with named "
                "fields. Kaizen does not check the types of these fields, so your own code checks them "
                "before use. This is the core trade-off between a Delegate (autonomy) and Signature "
                "agents (efficiency)."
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
                "You are building a credit risk explanation agent that must output a structured JSON with"
                " fields: risk_level, primary_factors (list), recommended_action, and confidence_score. "
                "The agent works in a regulated financial service. Should you use a raw Delegate.run() "
                "call or build a custom Signature with InputField/OutputField, and why?"
            ),
            "options": [
                (
                    "A) Custom Signature: it names the required fields in one place, so every call asks for "
                    "the same fields"
                ),
                (
                    "B) Custom Signature: Kaizen checks the type of each field and asks the model again when "
                    "one is wrong"
                ),
                (
                    "C) Raw Delegate.run(): a prompt that asks for JSON guarantees that all four fields are "
                    "present"
                ),
                (
                    "D) Raw Delegate.run(): a Signature can return only plain text, and not a list such as "
                    "primary_factors"
                ),
            ],
            "answer": "A",
            "explanation": (
                "A Signature lists the input and output fields. The agent asks the model for exactly "
                "these fields, and an auditor can read this contract in one place. When a field is "
                "missing, the result holds an 'error' entry instead of an answer. A wrong type or an "
                "impossible value passes through: confidence_score could arrive as text. Kaizen does not "
                "retry. For a regulated credit decision, check the 'error' entry, the types and the "
                "ranges in your own code, and stop or ask a person when a check fails."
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
                "An agent that follows the ReAct pattern, as in Exercise 3, produces this trace:\n"
                "\n"
                "  Thought: I need to understand the data distribution first\n"
                "  Action: profile_data('loan_applications')\n"
                "  Observation: 15,000 rows, default_rate=8.2%, 12 features, 3 alerts\n"
                "  Thought: I should check for highly correlated features before recommending engineering\n"
                "  Action: check_correlations(threshold=0.8)\n"
                "  Observation: income x employment_income corr=0.91 (HIGH)\n"
                "  Thought: One of the pair should be removed or combined\n"
                "  Answer: Remove employment_income; its correlation with income is 0.91...\n"
                "\n"
                "What does this trace show about ReAct, compared with one model call without tools, and "
                "when would you choose ReAct?"
            ),
            "options": [
                (
                    "A) The agent plans all its tool calls before it sees a result. Choose it when the steps "
                    "are known in advance"
                ),
                (
                    "B) The agent makes two tool calls that one model call could replace. Choose it when the "
                    "cost does not matter"
                ),
                (
                    "C) The agent answers from its training and uses the tools to confirm it. Choose it when "
                    "the model knows the topic"
                ),
                (
                    "D) The agent calls a tool, reads the result and then reasons again. Choose it when the "
                    "answer depends on the data"
                ),
            ],
            "answer": "D",
            "explanation": (
                "A single call without tools can only answer from the text in its prompt. A ReAct agent "
                "repeats a loop: reason, act (call a tool), observe the result, and reason again. Here it"
                " could not know the correlation of 0.91 before the second tool call. In Exercise 3 the "
                "Delegate reports each step as an event: ToolCallStart when it calls a tool and "
                "ToolCallEnd with the result. So choose ReAct when the answer depends on data that the "
                "model must look up, or when you want to check each tool call and its result. In "
                "regulated ML workflows, being able to audit 'the agent checked correlations after it "
                "profiled the data' is a record that a single answer cannot give."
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
                "import os\n"
                "from kaizen_agents import Delegate\n"
                "\n"
                "async def tool_profile_data(dataset_name: str) -> str:\n"
                '    """Profile a dataset using DataExplorer."""\n'
                "    ...  # returns the profile as text\n"
                "\n"
                "async def main():\n"
                "    agent = Delegate(\n"
                "        model=os.environ['DEFAULT_LLM_MODEL'],\n"
                "        budget_usd=3.0,\n"
                "        max_turns=15,\n"
                "    )\n"
                "    async for event in agent.run('Analyse the credit dataset'):\n"
                "        print(event)"
            ),
            "options": [
                (
                    "A) tool_profile_data has no @agent.tool decorator, so the Delegate cannot find it"
                ),
                (
                    "B) tool_profile_data is async, and a Delegate can call only synchronous functions"
                ),
                (
                    "C) The tool is not in a ToolRegistry that the Delegate receives with tools=registry"
                ),
                (
                    "D) The prompt must name tool_profile_data; the Delegate then finds the function by its "
                    "name"
                ),
            ],
            "answer": "C",
            "explanation": (
                "The model only knows the tools in the ToolRegistry that the Delegate receives. It sees "
                "each tool's name, description and parameters, and asks for a call. Without a registry, "
                "the agent writes an answer without ever calling a function. Writing the function, or "
                "naming it in the prompt, is not enough: the registry connects it to the model. Create a "
                "ToolRegistry, call registry.register(name=..., description=..., parameters=..., "
                "executor=tool_profile_data), and pass tools=registry to the Delegate."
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
                "What problem does overlap reduce, and what is the risk of chunks that are too small?"
            ),
            "options": [
                (
                    "A) Overlap reduces the storage space of the index. Chunks that are too small make each "
                    "search return too much text"
                ),
                (
                    "B) Overlap reduces the number of chunks per document. Chunks that are too small no "
                    "longer fit into the prompt"
                ),
                (
                    "C) Overlap reduces duplicates in the search results. Chunks that are too small take "
                    "longer to embed than large ones"
                ),
                (
                    "D) Overlap reduces the loss of context where chunks meet. Chunks that are too small may "
                    "hold too little of the answer"
                ),
            ],
            "answer": "D",
            "explanation": (
                "With overlap, the end of one chunk is repeated at the start of the next, so a sentence "
                "at the boundary is whole, or nearly whole, in one of them. Without it, a sentence about "
                "'the penalty' is hard to use if the sentence that names the regulation ended the "
                "previous chunk. 50 tokens are only one or two sentences. A definition on another page is"
                " still missing, so regulatory texts are often split at their section headings as well. "
                "The price of overlap is that some text is stored and searched twice. Very small chunks "
                "match a question well but say little, and the model may fill the gap with invented "
                "details. The system must then retrieve more chunks to collect the full rule."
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
                "async def profile_data(dataset_name: str) -> str:\n"
                '    """Profile a dataset."""\n'
                "    return await _run_profiler(dataset_name)\n"
                "\n"
                "server.run()"
            ),
            "options": [
                "A) The @server.tool() decorator is missing, so clients get an empty tool list",
                (
                    "B) The class MCPServer in kailash_mcp has no tools; it must come from kailash_mcp.server"
                ),
                (
                    "C) The server has no port number, and without one no client can ask for the list of "
                    "tools"
                ),
                (
                    "D) profile_data returns a string, but a tool must return a dictionary with a status "
                    "field"
                ),
            ],
            "answer": "A",
            "explanation": (
                "MCP tool discovery works by clients sending tools/list — the server returns its "
                "registry. The decorator @server.tool() registers a function, and it must run before "
                "server.run(). If no tools are registered, the server starts, but it returns an empty "
                "list and agents have nothing to call. The correct pattern, as in Exercise 5:\n"
                "@server.tool()\n"
                "async def profile_data(dataset_name: str) -> str: ...\n"
                "The name, description and parameters come from the function's name, docstring and type "
                "hints."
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
                (
                    "A) stdio: the server copies itself for each client, and all copies share one memory"
                ),
                (
                    "B) Neither: an MCP server can serve only one client, so each agent needs its own server"
                ),
                (
                    "C) Either one: many clients can share one server in both cases, and stdio is only faster"
                ),
                (
                    "D) Streamable HTTP: the server runs at a web address, so many clients can connect to it"
                ),
            ],
            "answer": "D",
            "explanation": (
                "With stdio, each client starts its own copy of the server as a program and talks to it "
                "through a pipe, so clients cannot share one server. stdio is appropriate for local "
                "development and for tools on the same computer. With Streamable HTTP, one server listens"
                " at a URL and many agents send it independent tool calls. Streamable HTTP replaced the "
                "older HTTP + SSE transport. Not every library supports every transport: the kailash-mcp "
                "version in this course runs a server over stdio or WebSocket, so check before you plan a"
                " shared server."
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
                "What is wrong with this result, and what should the prompt "
                "have specified to prevent it?"
            ),
            "options": [
                (
                    "A) The score comes from the training rows. Ask for a choice on validation data and a "
                    "final score on unused test rows"
                ),
                (
                    "B) An AUC of 0.91 is too low for a credit model. Ask the agent to go on training until "
                    "the AUC is above 0.95"
                ),
                (
                    "C) AUC does not suit a credit model, because defaults are rare. Ask for the F1-score on "
                    "the training rows"
                ),
                (
                    "D) One run is not enough. Ask the agent to train ten times and to report the average AUC"
                    " on the training set"
                ),
            ],
            "answer": "A",
            "explanation": (
                "The agent scored the model on the rows it had learned from, so 0.91 says little about "
                "new customers. An agent with a vague goal ('choose the best model') may report whatever "
                "score is easiest to get. A model can reach a high AUC on its training rows by memorising"
                " them (overfitting). The test set must also stay out of the choice: if you pick the "
                "model with the best test score, that score is too optimistic as well. A better prompt: "
                "'Compare the models on validation data or with cross-validation, then report the score "
                "of the chosen model on a test set that you used for nothing else.' Write such rules into"
                " the prompt and check them in your own code, because a prompt is only a request. Module "
                "6 shows how to describe an agent's limits as an operating envelope."
            ),
            "learning_outcome": "Identify evaluation on training data in autonomous ML agent output and write corrective constraints",
        },
        # ── Lesson 7: Multi-agent patterns ────────────────────────────────
        {
            "id": "5.7.1",
            "lesson": "5.7",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You are designing a multi-agent ML pipeline with three stages: feature engineering, "
                "model training, and evaluation. Some parts can run at the same time, but training needs "
                "the finished features. Which choice is appropriate, SupervisorWorkerPattern or three "
                "independent Delegate instances, and for which reason?"
            ),
            "options": [
                (
                    "A) Three independent Delegates: they share one conversation memory, so a supervisor adds"
                    " nothing"
                ),
                (
                    "B) SupervisorWorkerPattern: the supervisor notices that training needs the features and "
                    "waits for them by itself"
                ),
                (
                    "C) SupervisorWorkerPattern: the supervisor gives tasks to workers and collects the "
                    "results from a shared memory"
                ),
                (
                    "D) SupervisorWorkerPattern: when a worker fails, the pattern gives the task to another "
                    "worker by itself"
                ),
            ],
            "answer": "C",
            "explanation": (
                "SupervisorWorkerPattern provides: (1) delegate(): the supervisor turns one request into "
                "tasks and assigns them to workers; (2) a shared memory, where workers leave their "
                "results; (3) aggregate_results(): the supervisor combines the results of one request. "
                "Three independent Delegates have none of this. The pattern does not know that training "
                "depends on the features, and it does not repair failures by itself. Your code starts "
                "training only after the features are ready, and it calls check_failures() and "
                "reassign_task() on the supervisor. asyncio.gather() runs calls at the same time, but it "
                "has no tasks, memory or summary."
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
                (
                    "A) Nexus must be imported from kailash.nexus, and the address is "
                    "/nexus/credit_scoring/predict"
                ),
                (
                    "B) app.start() blocks, so app.register() is never reached, and the address is "
                    "/workflows/credit_scoring/execute"
                ),
                (
                    "C) app.register() accepts only the result of workflow.build(), and the address is "
                    "/credit_scoring/predict"
                ),
                (
                    "D) Nexus() needs an explicit port, as in Nexus(port=8080), and /predict must be called "
                    "with GET, not with POST"
                ),
            ],
            "answer": "B",
            "explanation": (
                "app.start() blocks: the lines after it run only when the server has stopped. register() "
                "needs a name and a workflow, and the name becomes part of the address. Correct pattern: "
                "register first, then start:\n"
                "app = Nexus()\n"
                "app.register('credit_scoring', credit_scoring_workflow)\n"
                "app.start()\n"
                "Then send POST requests to /workflows/credit_scoring/execute, not to /predict."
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
                (
                    "A) A table in a database that Nexus fills with each request. You still need a backup of "
                    "that database"
                ),
                (
                    "B) An encrypted file with the history on the server. You still need a safe place for the"
                    " key of that file"
                ),
                (
                    "C) A signed token that holds the history and travels with each request. You still need a"
                    " way to renew it"
                ),
                (
                    "D) One id and one dictionary in memory that channels can share. You still need a "
                    "database for the history"
                ),
            ],
            "answer": "D",
            "explanation": (
                "app.create_session() returns an id, and app.sync_session(id, channel) returns the "
                "session's dictionary. Code for REST, CLI and MCP can share it, so a user who starts on "
                "one channel can continue on another. Nexus keeps these dictionaries in memory. They do "
                "not expire, a restart deletes them, and a second copy of the server does not see them. "
                "For multi-turn credit assessments, save the history in a database under the session id, "
                "for example with DataFlow."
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
                "200 customer segments instead of 1?' You plan a new Delegate for each segment. "
                "What is the estimated total cost, and what limits it?"
            ),
            "options": [
                (
                    "A) About $38 for the estimate, but budget_usd=2.0 stops the whole job as soon as $2.00 "
                    "is spent"
                ),
                (
                    "B) About $38. Each Delegate has its own budget of $2.00, so together they could spend "
                    "about $400"
                ),
                (
                    "C) About $38. The 200 Delegates share one budget, and Kaizen stops all of them when it "
                    "is used up"
                ),
                (
                    "D) About $0.19. The model remembers the first analysis, so the other 199 segments cost "
                    "nothing"
                ),
            ],
            "answer": "B",
            "explanation": (
                "Linear estimate: $0.19 × 200 = $38, if the segments need similar work. Every Delegate "
                "counts only its own runs, so the budget of $2.00 starts again with each new one: 200 × "
                "$2.00 = $400 in the worst case, and a single long run can go past its budget. One "
                "Delegate for all segments would stop after 11 of them at the latest, and probably "
                "sooner, because it sends all earlier segments to the model again each time. consumed_usd"
                " is a rough estimate from the tokens and the model name, so plan a margin. Ask the "
                "person responsible to approve a total, add up consumed_usd after each run in your own "
                "code, and stop when the total is reached. Set a spending limit in your provider account "
                "as well."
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
                (
                    "A) The type float is too loose. Change the field to confidence_score: str and convert "
                    "the text to a number"
                ),
                (
                    "B) Kaizen checks only that a number is there. Clamp it with min(1.0, max(0.0, score)) "
                    "before you save it"
                ),
                (
                    "C) Kaizen does not check the value. Check it in your own code with a Pydantic model and "
                    "Field(ge=0.0, le=1.0)"
                ),
                (
                    "D) The model did not see the description. Write the range into the system prompt, and it"
                    " cannot be broken again"
                ),
            ],
            "answer": "C",
            "explanation": (
                "The type and the description tell the model what you want, but Kaizen does not check the"
                " value. After agent.run(), put the result into a Pydantic model with confidence_score: "
                "float = Field(ge=0.0, le=1.0). For 1.2, Pydantic raises ValidationError, and your code "
                "decides what happens next, such as asking again or sending the case to a person. Kaizen "
                "does not ask the model again: you write that step. Clamping turns 1.2 into 1.0, so a "
                "faulty answer looks like full confidence. An instruction in the prompt makes a wrong "
                "value less likely but cannot rule it out."
            ),
            "learning_outcome": "Check the values of a Signature agent's answer with a Pydantic model in your own code",
        },
        {
            "id": "5.4.2",
            "lesson": "5.4",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student writes their own RAG prompt for regulatory questions. "
                "The retrieval step works. But when the retrieved documents do not hold the answer, "
                "the model still gives a confident answer with invented details. "
                "What is missing from the prompt?"
            ),
            "code": (
                "context_docs = store.search(query, top_k=5)\n"
                "context_text = '\\n'.join(doc['content'] for doc in context_docs)\n"
                "\n"
                'prompt = f"""\n'
                "Here are some documents:\n"
                "{context_text}\n"
                "\n"
                "Answer this question about Singapore financial regulations:\n"
                "{query}\n"
                '"""'
            ),
            "options": [
                (
                    "A) A rule to read only the first document, so that the model cannot mix details from "
                    "several"
                ),
                (
                    "B) A rule to answer only from the documents, and to say so when they do not hold the "
                    "answer"
                ),
                (
                    "C) The documents in JSON format, because a model skips documents that come as plain text"
                ),
                (
                    "D) The question at the start, because the model begins to answer before it has read "
                    "everything"
                ),
            ],
            "answer": "B",
            "explanation": (
                "Add to the prompt: 'Use only the documents above. If they do not contain the answer, say"
                " that you cannot find it.' Without this instruction, the model may mix the documents "
                "with what it learned in training, and it tries to answer even when the documents say "
                "nothing about the question. The instruction makes invented answers less likely, but it "
                "cannot rule them out, so also show the sources and check that they support the answer. "
                "Option D is wrong: the model reads the whole prompt before it writes the first word. "
                "With long documents, putting the question last often works better."
            ),
            "learning_outcome": "Write a RAG prompt that ties the answer to the retrieved documents to reduce hallucination",
        },
        {
            "id": "5.6.2",
            "lesson": "5.6",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You are building an ML agent that autonomously selects and trains models. The agent has "
                "access to TrainingPipeline, ModelRegistry.promote_model(), and DataExplorer. A security "
                "review flags: 'The agent can promote its own trained models to production.' Which change"
                " prevents self-promotion most robustly? (PACT, a topic of Module 6, stores which actions"
                " a role may do.)"
            ),
            "options": [
                (
                    "A) A PACT role envelope without promote_model, and a call to engine.verify_action() "
                    "inside the promotion tool"
                ),
                (
                    "B) A tool list without promote_model(), because no other tool or code could then promote"
                    " a model"
                ),
                (
                    "C) A DriftMonitor that counts the promotions and raises an alert when the agent promotes"
                    " too many models a week"
                ),
                (
                    "D) A line in the agent's prompt that tells it to ask a person before it promotes a model"
                    " to production"
                ),
            ],
            "answer": "A",
            "explanation": (
                "Removing the tool limits what the agent can call. It is a good first step, but other "
                "tools or code could still promote a model. A line in the prompt is only a request. A "
                "PACT role envelope, a topic of Module 6, limits what the role may do: "
                "set_role_envelope() stores the allowed and blocked actions in one place for every tool, "
                "and verify_action() answers with a verdict. An engine with an audit chain also records "
                "it. PACT does not watch your code by itself: the rule works only where your code calls "
                "verify_action() and obeys the verdict. Put the check inside the promotion tool: call "
                "engine.verify_action(role_address, 'promote_model'), and call "
                "ModelRegistry.promote_model() only when verdict.allowed is True."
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
                (
                    "A) Describe the columns with FeatureField(nullable=False) in a FeatureSchema; "
                    "TrainingPipeline then refuses null values"
                ),
                (
                    "B) Pass the data as a Polars DataFrame, and tell the Training Agent to skip every column"
                    " that holds a null value"
                ),
                (
                    "C) Describe the data with ModelSpec and EvalSpec, and read in the training report which "
                    "columns hold null values"
                ),
                (
                    "D) Describe the columns with FeatureField(nullable=False) in a FeatureSchema, and count "
                    "the nulls yourself before training"
                ),
            ],
            "answer": "D",
            "explanation": (
                "FeatureField(nullable=False) states that a column must not hold null values. "
                "TrainingPipeline does not check this for you, so check it at the handoff: "
                "df[field.name].null_count() must be 0 for every such field. If it is not, do not start "
                "the Training Agent. FeatureStore.compute() makes the same check and raises ValueError, "
                "if you use a feature store. A training crash after hours becomes a clear message within "
                "seconds."
            ),
            "learning_outcome": "Describe an inter-agent handoff with a FeatureSchema and check it before the next agent starts",
        },
        {
            "id": "5.3.3",
            "lesson": "5.3",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Your ReAct agent is given a 15-feature credit dataset and the task 'identify which "
                "features to keep'. The agent's trace shows:\n"
                "\n"
                "  Action: check_correlations(threshold=0.8)\n"
                "  Observation: income x employment_income corr=0.91\n"
                "  Thought: employment_income is redundant; drop it\n"
                "  Answer: Drop employment_income\n"
                "\n"
                "The agent stopped after one tool call without profiling the data first. What did the "
                "agent miss by not calling profile_data before check_correlations?"
            ),
            "options": [
                (
                    "A) It missed the other pairs of features, because only profile_data can compare more "
                    "than one pair"
                ),
                (
                    "B) It missed the importance of each feature, because profile_data trains a small model "
                    "and ranks them"
                ),
                (
                    "C) It missed null rates, identifier columns and constant columns, which also decide what"
                    " to keep"
                ),
                (
                    "D) It missed the exact correlation, because check_correlations works with rounded "
                    "numbers only"
                ),
            ],
            "answer": "C",
            "explanation": (
                "Feature selection requires an understanding of the whole dataset, not just of "
                "correlation. A correlation check finds pairs that say the same thing. It does not say "
                "which of the two is better, and it says nothing about the other 13 features. "
                "DataExplorer reports nulls, high-cardinality columns, constant features and skewed "
                "columns. Perhaps income is the column with many gaps, and employment_income is the "
                "better one to keep. An identifier column should go even though it correlates with "
                "nothing. A high null rate alone is no reason to drop a feature: imputation or a missing "
                "indicator may keep its information. But the agent must know about it to decide. A "
                "complete trace: profile_data → interpret the alerts → check_correlations → combine the "
                "findings."
            ),
            "learning_outcome": "Design complete ReAct tool sequences that profile before performing feature selection",
        },
        {
            "id": "5.5.3",
            "lesson": "5.5",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "Several agents share one MCP server like the one in Exercise 5. "
                "Some of them are stuck in a loop and together call profile_dataset 500 times per minute, "
                "always with the same arguments. "
                "The DataExplorer computation is expensive (2 seconds per call). "
                "Which two changes address this, one on the server and one in the agents?"
            ),
            "options": [
                (
                    "A) Run a second copy of the MCP server, and give every agent a larger budget_usd"
                ),
                (
                    "B) Restart the MCP server every minute, and set a longer timeout for the calls in the "
                    "agents"
                ),
                (
                    "C) Cache the tool's results with cache_key and cache_ttl, and set max_turns in the "
                    "agents"
                ),
                (
                    "D) Remove the docstring of the tool so that nobody finds it, and raise max_turns in the "
                    "agents"
                ),
            ],
            "answer": "C",
            "explanation": (
                "On the server, @server.tool(cache_key='profile', cache_ttl=300) returns the stored "
                "result when a call repeats the same arguments within 5 minutes. With this cache, the "
                "server computes the profile once, and the repeated calls get the stored answer. The "
                "cache looks at the arguments, so another dataset or sample_size is computed separately. "
                "Choose cache_ttl to suit the data: for up to 5 minutes, agents may see an old profile. "
                "The cache makes the calls cheap for the server, but each agent still pays for its model "
                "calls. max_turns ends the loop itself: Delegate(..., max_turns=20) stops an agent after "
                "20 model calls in one run. Use both, and find out why the agents repeat the call."
            ),
            "learning_outcome": "Apply MCPServer result caching and an agent turn limit to stop runaway tool calls",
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
                (
                    "A) Only the temperature adds randomness. Set temperature=0.0, and keep the shared agent "
                    "so that it learns the scores"
                ),
                (
                    "B) The shared agent remembers earlier calls, and the LLM adds randomness. Use a new "
                    "agent per request and temperature=0.0"
                ),
                (
                    "C) Streaming can deliver the words in a different order. Collect all the events first, "
                    "and then return the answer"
                ),
                (
                    "D) The Nexus load balancer sends the calls to different servers. Use sticky sessions, so"
                    " that a user stays on one"
                ),
            ],
            "answer": "B",
            "explanation": (
                "(1) A Delegate remembers its conversation, so it answers the second call with the first "
                "one in mind. When all requests share one, an applicant's data can also reach another "
                "applicant's answer. A new agent inside the endpoint for each request solves both "
                "problems. A Nexus session does not: it is a dictionary for your own notes and does not "
                "reset an agent. (2) A temperature above 0 adds randomness. Even at 0.0 an LLM can vary a"
                " little, so the score itself should come from a trained model, and the agent should only"
                " explain it, as in Exercise 8."
            ),
            "learning_outcome": "Identify a shared agent's memory and LLM randomness as sources of inconsistent answers",
        },
        {
            "id": "5.2.3",
            "lesson": "5.2",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student builds a Kaizen agent with a custom Signature, but the agent "
                "always returns a generic answer that fits no customer. "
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
                "result = agent.run()"
            ),
            "options": [
                (
                    "A) The OutputFields must come before the InputField, or the model does not see the "
                    "profile"
                ),
                (
                    "B) agent.run() gets no customer_profile, so the LLM receives no data about a customer"
                ),
                (
                    "C) The model must be set with agent.configure(), because BaseAgent ignores it in the "
                    "config"
                ),
                (
                    "D) The class must inherit from BaseSignature, because Signature does not read the fields"
                ),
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
                "What must be stored with each chunk, "
                "and how does the citation get into the response?"
            ),
            "options": [
                (
                    "A) Its text only. The agent finds the section number in the text and copies it into the "
                    "answer"
                ),
                (
                    "B) Its source and a reranker score. Your code cites the source of the chunk with the "
                    "highest score"
                ),
                (
                    "C) Its id and its embedding. The agent writes the section number, and your code checks "
                    "that it is a number"
                ),
                (
                    "D) Its id, source, page and section. The agent names the ids it used, and your code "
                    "looks up the section"
                ),
            ],
            "answer": "D",
            "explanation": (
                "Citations must come from stored metadata, not from the model's memory. Without metadata,"
                " the model can only guess, and it may invent section numbers that look right. Put the id"
                " next to each passage in the prompt, and give the Signature an OutputField for the ids "
                "the answer relies on. The OutputField asks for the ids but does not check them: an id "
                "can be missing or wrong. Your code can check the ids, because it knows which chunks were"
                " retrieved. It then takes the section and the page from the stored metadata. A correct "
                "id still does not prove that the passage supports the answer, so show the passage next "
                "to the answer for the officer to read."
            ),
            "learning_outcome": "Design RAG chunk metadata schema to enable accurate regulation section citations",
        },
        {
            "id": "5.6.3",
            "lesson": "5.6",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Your ML agent uses DataExplorer as a tool and receives these alerts:\n\n"
                "  high_correlation  columns=['income', 'employment_income']  value=0.91\n"
                "  high_nulls        column=credit_score  value=0.34\n"
                "  constant          column=currency\n\n"
                "The agent must recommend feature engineering actions for each alert. "
                "What is a sensible recommendation for each alert type?"
            ),
            "options": [
                (
                    "A) Correlation: drop both columns. Nulls: drop the column credit_score. Constant: drop "
                    "the column"
                ),
                (
                    "B) Correlation: keep one or combine them. Nulls: impute and add an indicator. Constant: "
                    "drop the column"
                ),
                (
                    "C) Correlation: keep both unchanged. Nulls: drop the rows with a gap. Constant: encode "
                    "it as ordinal"
                ),
                (
                    "D) Correlation: keep one or combine them. Nulls: fill the gaps with 0. Constant: scale "
                    "it like the others"
                ),
            ],
            "answer": "B",
            "explanation": (
                "high_correlation: two features that say nearly the same thing add little, and they make "
                "the coefficients of a linear model unstable. Keep, for example, the more complete one. "
                "high_nulls: dropping the column would lose the 66% of values that are there. Impute the "
                "gaps, for example with the median, and add a binary column credit_score_is_null. This "
                "indicator keeps the fact that a score is missing, which may mean that the customer has "
                "no credit history. A 0 would look like a real, very low score. constant: a feature with "
                "one value cannot separate any customers. These are starting points: a person or a "
                "validation score should confirm them."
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
                "import os\n"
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
                "report = pattern.aggregate_results(tasks[0]['request_id'])\n"
                "print(report)"
            ),
            "options": [
                (
                    "A) No worker has run: delegate() only assigns the tasks, and nobody calls execute_task()"
                ),
                (
                    "B) The pattern has no method delegate(): the tasks must be started with pattern.run()"
                ),
                (
                    "C) aggregate_results() needs the list of all tasks, and here it gets only a request_id"
                ),
                (
                    "D) The pattern supports only one worker, so with num_workers=2 the results are dropped"
                ),
            ],
            "answer": "A",
            "explanation": (
                "delegate() asks the supervisor to split the request and writes the tasks to the shared "
                "memory. Workers do not start by themselves: execute_task() runs one task and writes its "
                "result to the same memory. So before aggregate_results(), let each worker do its tasks: "
                "for worker in pattern.workers: for task in worker.get_assigned_tasks(): "
                "worker.execute_task(task). aggregate_results(request_id) then reads the results of that "
                "request. Every task of one delegate() call carries the same request_id. The as_json "
                "settings are needed too: these agents read their answers from JSON, and the pattern does"
                " not ask the model for JSON unless you tell it to."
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
