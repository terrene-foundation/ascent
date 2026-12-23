# Chapter 10: Multi-Agent Orchestration Patterns

## Overview

Kailash Kaizen provides five formal multi-agent coordination patterns, each implementing a distinct collaboration model. All patterns inherit from `BaseMultiAgentPattern`, and each has a `create_*()` function that builds its agents for you. No API key is needed here: we build each pattern and look at its agents. Comments show the calls that need a real model. This chapter teaches you how to choose between supervisor-worker delegation, democratic consensus, adversarial debate, tiered handoff, and staged pipeline -- and when each pattern is the right tool.

## Prerequisites

- Python 3.10+ installed
- Kaizen Agents installed (`pip install kaizen-agents`; this also installs Kailash Kaizen)
- Completion of Chapters 1-9 (all individual agent types, GovernedSupervisor, Pipeline, ToT)
- Understanding of multi-agent composition from Chapter 8 (Pipeline)

## Concepts

### Concept 1: BaseMultiAgentPattern

All orchestration patterns inherit from `BaseMultiAgentPattern`, which gives every pattern the same basic methods: who takes part, where the agents leave their results, and whether the pattern is complete. The method that runs the pattern is different for each one.

- **What**: An abstract base class that defines the contract for all multi-agent patterns
- **Why**: You can inspect any pattern in the same way with `get_agents()`, `get_agent_ids()` and `validate_pattern()`
- **How**: Subclass `BaseMultiAgentPattern` and add your own method that runs the agents
- **When**: When building a new coordination pattern that is not covered by the five built-in ones

### Concept 2: Supervisor-Worker Pattern

A supervisor agent splits a request into tasks. Worker agents do the tasks. The supervisor then combines the results. A coordinator watches progress.

- **What**: One supervisor + N workers + one coordinator, where the supervisor plans and workers execute
- **Why**: Complex analysis benefits from specialist decomposition -- one agent cannot be expert at everything
- **How**: `create_supervisor_worker_pattern(num_workers=2)` builds the team; `delegate()`, `execute_task()` and `aggregate_results()` run it
- **When**: When a task naturally decomposes into specialist sub-tasks (e.g., data analysis split across data analyst, model builder, and evaluator)

### Concept 3: Consensus Pattern

One agent makes a proposal, several agents vote on it, and an aggregator reports the final decision. This is democratic decision-making for high-stakes scenarios where no single agent's judgment should be definitive.

- **What**: One proposer, N voters, and one aggregator that reports the verdict
- **Why**: High-stakes decisions (model selection, risk assessment) benefit from diverse perspectives and democratic validation
- **How**: `create_consensus_pattern(num_voters=3)` or `create_consensus_pattern(voter_perspectives=[...])` sets up the pattern
- **When**: When the cost of a wrong decision is high and multiple independent perspectives reduce risk

### Concept 4: Debate Pattern

An adversarial pattern with three fixed roles: a proponent argues FOR a position, an opponent argues AGAINST, and a judge evaluates both arguments to decide. Multiple rounds of debate are supported. This forces robust reasoning through challenge.

- **What**: Proponent + Opponent + Judge in structured argumentation rounds
- **Why**: Adversarial challenge reveals weaknesses that collaborative agents miss -- if an argument survives opposition, it is more robust
- **How**: `create_debate_pattern()` creates the agents; `debate(topic, rounds=2)` runs the debate
- **When**: Risk assessment, policy review, production readiness evaluation -- any decision where devil's advocacy adds value

### Concept 5: Handoff and Sequential Pipeline Patterns

Two patterns that use agents in a fixed order. **Handoff** arranges agents in tiers, like a support desk. Tier 1 looks at the task first. If it cannot handle the task, the next tier gets it. **Sequential Pipeline** runs every stage in order, and each stage gets the output of the stage before it.

- **What**: Handoff stops at the first tier that can do the task; a pipeline always runs all stages
- **Why**: Handoff saves strong, costly models for hard tasks. Pipelines fit work with fixed steps, such as document processing
- **How**: `create_handoff_pattern(num_tiers=3)` creates the tiers; `create_sequential_pipeline()` with `add_stage()` creates the pipeline
- **When**: Use handoff when tasks differ in difficulty; use a pipeline when every task needs the same steps

### Key API

| Class / Method                       | Parameters                                 | Returns                     | Description                        |
| ------------------------------------ | ------------------------------------------ | --------------------------- | ---------------------------------- |
| `BaseMultiAgentPattern`              | --                                         | (abstract)                  | Base class for all patterns        |
| `SupervisorWorkerPattern`            | --                                         | `SupervisorWorkerPattern`   | Delegation-based coordination      |
| `create_supervisor_worker_pattern()` | `num_workers`, `llm_provider`, `model`     | `SupervisorWorkerPattern`   | Factory for supervisor-worker      |
| `ConsensusPattern`                   | --                                         | `ConsensusPattern`          | Democratic voting coordination     |
| `create_consensus_pattern()`         | `num_voters`, `voter_perspectives`, ...    | `ConsensusPattern`          | Factory for consensus              |
| `DebatePattern`                      | --                                         | `DebatePattern`             | Adversarial reasoning coordination |
| `create_debate_pattern()`            | `llm_provider`, `model`, ...               | `DebatePattern`             | Factory for debate                 |
| `HandoffPattern`                     | --                                         | `HandoffPattern`            | Tiers from easy to hard            |
| `create_handoff_pattern()`           | `num_tiers`, `tier_configs`, ...           | `HandoffPattern`            | Factory for handoff                |
| `SequentialPipelinePattern`          | --                                         | `SequentialPipelinePattern` | Stage-based sequential processing  |
| `create_sequential_pipeline()`       | `stages`, `stage_configs`, ...             | `SequentialPipelinePattern` | Factory for sequential pipeline    |

### Agent Roles

Each pattern uses specialized agent classes:

| Pattern             | Agent Classes                                        |
| ------------------- | ---------------------------------------------------- |
| Supervisor-Worker   | `SupervisorAgent`, `WorkerAgent`, `CoordinatorAgent` |
| Consensus           | `ProposerAgent`, `VoterAgent`, `AggregatorAgent`     |
| Debate              | `ProponentAgent`, `OpponentAgent`, `JudgeAgent`      |
| Handoff             | `HandoffAgent`                                       |
| Sequential Pipeline | `PipelineStageAgent`, or your own stage              |

## Code Walkthrough

### Imports and Setup

```python
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

from kaizen import InputField, OutputField, Signature
from kaizen.core.base_agent import BaseAgent, BaseAgentConfig
from kaizen_agents.patterns.patterns import (
    # Supervisor-Worker
    SupervisorWorkerPattern,
    SupervisorAgent,
    WorkerAgent,
    CoordinatorAgent,
    create_supervisor_worker_pattern,
    # Consensus
    ConsensusPattern,
    ProposerAgent,
    VoterAgent,
    AggregatorAgent,
    create_consensus_pattern,
    # Debate
    DebatePattern,
    ProponentAgent,
    OpponentAgent,
    JudgeAgent,
    create_debate_pattern,
    # Handoff
    HandoffPattern,
    HandoffAgent,
    create_handoff_pattern,
    # Sequential Pipeline
    SequentialPipelinePattern,
    create_sequential_pipeline,
    # Base
    BaseMultiAgentPattern,
)

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

# "mock" is an offline provider. For real use, name your provider here,
# for example "openai" or "anthropic".
settings = {"llm_provider": "mock", "model": model}
```

All patterns and their agent classes are imported from `kaizen_agents.patterns.patterns`. Each pattern has a class (e.g., `SupervisorWorkerPattern`), role-specific agents (e.g., `SupervisorAgent`, `WorkerAgent`), and a factory function (e.g., `create_supervisor_worker_pattern`). Use the factory function: creating `SupervisorAgent`, `VoterAgent` and so on directly is deprecated.

`"mock"` is an offline provider. For real use, name your provider in `settings`, for example `"openai"` or `"anthropic"`.

### Pattern Hierarchy

```python
assert issubclass(SupervisorWorkerPattern, BaseMultiAgentPattern)
assert issubclass(ConsensusPattern, BaseMultiAgentPattern)
assert issubclass(DebatePattern, BaseMultiAgentPattern)
assert issubclass(HandoffPattern, BaseMultiAgentPattern)
assert issubclass(SequentialPipelinePattern, BaseMultiAgentPattern)
```

All five patterns inherit from `BaseMultiAgentPattern`. It provides `get_agents()` and `get_agent_ids()` (who takes part), `shared_memory` (where the agents leave results) and `validate_pattern()` (is the pattern complete?).

### Supervisor-Worker Pattern

```python
team = create_supervisor_worker_pattern(num_workers=2, **settings)

assert isinstance(team.supervisor, SupervisorAgent)
assert all(isinstance(worker, WorkerAgent) for worker in team.workers)
assert isinstance(team.coordinator, CoordinatorAgent)
assert team.get_agent_ids() == [
    "supervisor_1",
    "worker_1",
    "worker_2",
    "coordinator_1",
]
assert team.validate_pattern() is True

# With a real model:
#
#   tasks = team.delegate("Analyze and model the dataset", num_tasks=2)
#   for worker in team.workers:
#       for task in worker.get_assigned_tasks():
#           worker.execute_task(task)
#   report = team.aggregate_results(tasks[0]["request_id"])
#   print(report["final_result"])
```

The supervisor uses a model to split the task and assign the parts to workers. The `CoordinatorAgent` watches progress. With two workers, the team has four agents: supervisor, two workers, coordinator.

### Consensus Pattern

```python
panel = create_consensus_pattern(
    voter_perspectives=["accuracy", "cost", "fairness"],
    **settings,
)

assert isinstance(panel.proposer, ProposerAgent)
assert all(isinstance(voter, VoterAgent) for voter in panel.voters)
assert [voter.perspective for voter in panel.voters] == ["accuracy", "cost", "fairness"]
assert isinstance(panel.aggregator, AggregatorAgent)

# With a real model:
#
#   proposal = panel.create_proposal("Which model for credit scoring?")
#   for voter in panel.voters:
#       voter.vote(proposal)
#   decision = panel.determine_consensus(proposal["proposal_id"])
#   print(decision["consensus_reached"], decision["final_decision"])
```

Consensus needs N + 2 agents: one proposer, N voters, and one aggregator. Each voter can judge from its own point of view, such as accuracy, cost or fairness.

### Debate Pattern

```python
debate = create_debate_pattern(**settings)

assert isinstance(debate.proponent, ProponentAgent)
assert isinstance(debate.opponent, OpponentAgent)
assert isinstance(debate.judge, JudgeAgent)

# With a real model:
#
#   result = debate.debate("Should we deploy the credit model?", rounds=2)
#   print(result["judgment"]["winner"], result["judgment"]["reasoning"])
```

Debate is a fixed three-agent pattern: proponent, opponent, judge. The `rounds` argument of `debate()` sets how many exchanges take place before the judge decides.

### Handoff Pattern

```python
desk = create_handoff_pattern(
    num_tiers=3,
    tier_configs={3: {"temperature": 0.0}},
    **settings,
)

assert sorted(desk.tiers) == [1, 2, 3]
assert all(isinstance(tier, HandoffAgent) for tier in desk.tiers.values())
assert desk.tiers[3].config.temperature == 0.0, "Only tier 3 was changed"
assert desk.tiers[1].config.temperature == 0.7, "The default"

# With a real model:
#
#   result = desk.execute_with_handoff("Debug this failing job", max_tier=3)
#   print(result["final_tier"], result["escalation_count"], result["result"])
```

Handoff lets a cheap model answer easy questions and passes only the hard ones to a stronger model. `tier_configs` sets the options for each tier.

### Sequential Pipeline Pattern

```python
class StageSignature(Signature):
    """Process one stage of a pipeline."""

    stage_input: str = InputField(description="Output of the stage before")
    stage_output: str = OutputField(description="Input for the next stage")


class TextStage(BaseAgent):
    """A pipeline stage that applies one function to the text."""

    def __init__(self, name: str, function) -> None:
        super().__init__(
            config=BaseAgentConfig(**settings),
            signature=StageSignature(),
            agent_id=name,
        )
        self.function = function

    def process_stage(self, stage_input: str, context: str = "", pipeline_id=None):
        return {
            "stage_output": self.function(stage_input),
            "stage_status": "success",
        }


pipeline = create_sequential_pipeline()
pipeline.add_stage(TextStage("clean", str.strip))
pipeline.add_stage(TextStage("shout", str.upper))
assert pipeline.get_agent_ids() == ["clean", "shout"]

outcome = pipeline.execute_pipeline("  market opportunity ")
assert outcome["final_output"] == "MARKET OPPORTUNITY"
assert outcome["stage_count"] == 2
assert outcome["status"] == "success"
```

A stage is a `BaseAgent` with a `process_stage()` method, which returns the stage's output and its status. Our stages use plain Python instead of a model, so the whole pipeline runs here.

### Choosing the Right Pattern

| Pattern    | Best For                       | Agent Count   | Key Characteristic         |
| ---------- | ------------------------------ | ------------- | -------------------------- |
| Supervisor | Complex delegated tasks        | N workers + 2 | Top-down decomposition     |
| Consensus  | High-stakes decisions          | N voters + 2  | Democratic validation      |
| Debate     | Risk assessment, policy review | 3 (fixed)     | Adversarial challenge      |
| Handoff    | Easy tasks first, hard ones up | N tiers       | Stops when a tier can help |
| Pipeline   | Step-by-step processing        | N stages      | Runs every stage           |

The supervisor count is for `create_supervisor_worker_pattern()`, which adds a supervisor and a coordinator. `Pipeline.supervisor_worker()` in Chapter 8 adds no coordinator, so there it is N workers + 1.

## Common Mistakes

| Mistake                                   | Correct Pattern                                        | Why                                                                                            |
| ----------------------------------------- | ------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| Using debate for collaborative tasks      | Use consensus or ensemble instead                      | Debate is adversarial by design -- it challenges rather than collaborates                      |
| Using consensus for simple decisions      | Use a single agent or supervisor-worker                | Consensus overhead (N + 2 agents) is wasted on decisions that do not need multiple perspectives |
| Hardcoding delegation logic in supervisor | Let the supervisor LLM reason about task decomposition | Fixed rules in code break on tasks you did not expect                                          |
| Using handoff when every step must run    | Use a sequential pipeline                              | Handoff stops at the first tier that can do the task, so later tiers may never run             |

## Exercises

1. For each of the five patterns, describe a real-world use case in ML engineering where that pattern would be the best choice. Explain why the other four patterns would be worse fits for each case.
2. Draw the agent communication diagram for a consensus pattern with 3 voters. How many agents are there, and how many LLM calls are needed if each agent makes one call? Check your agent count with `len(pattern.get_agents())`.
3. Design a debate pattern for evaluating whether a trained model should be deployed to production. Define the proponent's position, the opponent's position, and what criteria the judge should use. How many rounds would you configure, and why?

## Key Takeaways

- Five formal patterns cover the full spectrum of multi-agent coordination: supervisor-worker, consensus, debate, handoff, and sequential pipeline
- All patterns inherit from `BaseMultiAgentPattern` which provides `get_agents()`, `shared_memory` and `validate_pattern()`
- Factory functions (`create_*_pattern()`) are the recommended entry point for each pattern
- Pattern choice depends on the task: delegation for complex decomposition, consensus for high-stakes decisions, debate for adversarial validation, handoff for tasks of different difficulty, pipeline for fixed steps
- Agent counts: supervisor-worker N + 2, consensus N + 2, debate 3, handoff N tiers, pipeline N stages
- Agent roles (SupervisorAgent, ProposerAgent, JudgeAgent, etc.) encode the responsibilities specific to each pattern
