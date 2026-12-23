# Chapter 6: Streaming Chat Agent

## Overview

The **StreamingChatAgent** shows the interface for streaming chat. With streaming, you do not wait for the complete response. You receive it in small chunks and show each one at once -- a "typing" effect. This chapter teaches you the streaming pattern, the dual-mode interface (`.stream()` vs `.run()`), and how to configure chunk sizes for the latency-throughput trade-off.

**Important:** in this version of the SDK, `.stream()` does not call a model. It yields one fixed sample sentence, whatever message you send. Use this chapter to learn the interface. To stream from a real model, use the Delegate from [Chapter 1](01_delegate.md).

## Prerequisites

- Python 3.10+ installed
- Kaizen Agents installed (`pip install kaizen-agents`; this also installs Kailash Kaizen)
- Completion of Chapters 1-4 (Delegate, SimpleQA, ReAct, CoT)
- Familiarity with Python async iterators (`async for`)

## Concepts

### Concept 1: Streaming vs Buffered

Traditional agents buffer the entire response and return it as a dict. Streaming agents yield tokens incrementally as the LLM generates them. This reduces perceived latency -- the user sees the first token immediately rather than waiting for the complete response.

- **What**: An async iterator that yields text tokens as they are generated
- **Why**: For chat interfaces, perceived responsiveness is critical -- streaming makes the first token appear in milliseconds instead of seconds
- **How**: `async for chunk in agent.stream("message"): print(chunk, end="", flush=True)`
- **When**: Use for chat interfaces, real-time dashboards, and any UI where incremental display improves the experience

### Concept 2: StreamingStrategy

`StreamingStrategy` is the execution strategy behind `.stream()`. In this version it is only a demonstration, because its text is fixed. When `streaming=True`, the agent uses this strategy. When `streaming=False`, it falls back to the default `AsyncSingleShotStrategy` and only `.run()` works -- `.stream()` raises `ValueError`.

- **What**: An execution strategy that yields text in chunks instead of one full response
- **Why**: The strategy abstraction cleanly separates streaming from non-streaming behavior without conditional logic in the agent
- **How**: Automatically selected when `streaming=True` in the constructor; verified via `isinstance(agent.strategy, StreamingStrategy)`
- **When**: Whenever the `StreamingChatAgent` is instantiated with `streaming=True` (the default)

### Concept 3: Chunk Size

Chunk size controls the latency-throughput trade-off. `StreamingStrategy` counts words, not model tokens. `chunk_size=1` yields one word at a time (lowest latency, more overhead). Larger values (5, 10, 20) batch words for higher throughput at the cost of slightly delayed display.

- **What**: The number of words yielded per iteration of the async iterator
- **Why**: Word-by-word streaming has per-yield overhead; batching reduces this cost
- **How**: Set `chunk_size=N` in the constructor; each `async for` iteration yields up to N words
- **When**: Use `chunk_size=1` for chat UIs, larger values for batch processing or high-throughput pipelines

### Concept 4: Dual-Mode Interface

StreamingChatAgent provides two interfaces: `.stream(message)` for streaming output and `.run(message=...)` for standard dict output. Use `.run()` with `streaming=False` to get a real answer from a model. `.stream()` needs `streaming=True` and raises `ValueError` without it.

- **What**: Two methods for two delivery modes
- **Why**: Some consumers need streaming (chat UIs), others need the full response at once (batch processing, testing)
- **How**: `.stream()` -> `async for chunk in ...`; `.run()` -> `dict` with `response` key
- **When**: Use `.stream()` for interactive interfaces, `.run()` for programmatic consumption

### Key API

| Class / Method          | Parameters                                         | Returns               | Description                              |
| ----------------------- | -------------------------------------------------- | --------------------- | ---------------------------------------- |
| `StreamingChatAgent()`  | `llm_provider`, `model`, `streaming`, `chunk_size` | `StreamingChatAgent`  | Create a streaming chat agent            |
| `agent.stream()`        | `message: str`                                     | `AsyncIterator[str]`  | Yield sample text in chunks              |
| `agent.run()`           | `message: str`                                     | `dict`                | Get the full response as a dict          |
| `StreamingChatConfig()` | `streaming`, `chunk_size`, `temperature`, ...      | `StreamingChatConfig` | Configuration for streaming behavior     |
| `ChatSignature`         | --                                                 | `Signature`           | Minimal chat I/O (message -> response)   |
| `StreamingStrategy`     | --                                                 | `Strategy`            | Demonstration of streaming in chunks     |

## Code Walkthrough

### Imports and Setup

```python
from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

load_dotenv()

from kaizen_agents.agents import StreamingChatAgent
from kaizen_agents.agents.specialized.streaming_chat import (
    ChatSignature,
    StreamingChatConfig,
)
from kaizen.core.base_agent import BaseAgent
from kaizen.strategies.streaming import StreamingStrategy

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")
```

### ChatSignature -- Minimal Chat I/O

```python
assert "message" in ChatSignature._signature_inputs
assert "response" in ChatSignature._signature_outputs

# Each field is stored as a dictionary
message_field = ChatSignature._signature_inputs["message"]
assert message_field["required"] is True
```

The simplest possible signature: one required input (`message`) and one output (`response`). This reflects the natural chat interface -- user sends a message, agent sends a response.

### StreamingChatConfig

```python
config = StreamingChatConfig()

assert config.streaming is True, "Streaming enabled by default"
assert config.chunk_size == 1, "Word-by-word streaming by default"
assert config.temperature == 0.7, "Higher temperature for conversational style"
assert config.max_tokens == 500
```

Notable defaults: `streaming=True` (opt-out, not opt-in), `chunk_size=1` for the smoothest typing effect, and `temperature=0.7` -- higher than factual agents (0.1) because conversational style benefits from some variation.

Chunk size trade-offs:

| `chunk_size` | Behavior       | Best For                    |
| ------------ | -------------- | --------------------------- |
| 1            | Word by word   | Chat UIs (lowest latency)   |
| 5            | Small batches  | Balanced latency/throughput |
| 20           | Large batches  | High-throughput pipelines   |

### Streaming Mode Agent

```python
agent = StreamingChatAgent(
    llm_provider="mock",
    model=model,
    streaming=True,
    chunk_size=1,
)

assert isinstance(agent, StreamingChatAgent)
assert isinstance(agent, BaseAgent)
assert isinstance(
    agent.strategy, StreamingStrategy
), "Streaming mode uses StreamingStrategy"
assert agent.chat_config.streaming is True
```

With `streaming=True`, the agent uses `StreamingStrategy`, so `.stream()` works.

### Non-Streaming Mode Agent

```python
sync_agent = StreamingChatAgent(
    llm_provider="mock",
    model=model,
    streaming=False,
)

assert sync_agent.chat_config.streaming is False
assert not isinstance(
    sync_agent.strategy, StreamingStrategy
), "Non-streaming mode uses default strategy"


# stream() requires StreamingStrategy
async def collect(chat_agent: StreamingChatAgent, message: str) -> list[str]:
    """Print each chunk as it arrives and return them all."""
    chunks = []
    async for chunk in chat_agent.stream(message):
        print(chunk, end="", flush=True)  # flush=True shows it immediately
        chunks.append(chunk)
    print()  # Newline after streaming completes
    return chunks


try:
    asyncio.run(collect(sync_agent, "test"))
    assert False, "stream() should raise ValueError without StreamingStrategy"
except ValueError as e:
    assert "StreamingStrategy" in str(e)
```

With `streaming=False`, the agent falls back to `AsyncSingleShotStrategy`. Calling `.stream()` raises `ValueError` with a clear message. To get a model's full answer in one piece, use `StreamingChatAgent(streaming=False)` and `.run(message=...)`. That needs an API key, so we do not call it here.

The `collect()` function reads a stream. `asyncio.run()` works in a script. In a Jupyter notebook, use `await collect(...)` instead.

### Streaming Consumption Pattern

```python
chunks = asyncio.run(collect(agent, "What is Python?"))
assert len(chunks) > 1, "The response arrives in several pieces"
assert all(isinstance(chunk, str) for chunk in chunks)

# This check shows the limit described in section 1: a different question
# gives the same sample sentence.
assert asyncio.run(collect(agent, "What is 2 + 2?")) == chunks
```

`collect()` above is the standard streaming pattern. `.stream()` is an async generator, so read it with `async for`. Each item is a string, and the loop ends when the response is complete. `flush=True` shows each chunk immediately; without it, Python may hold the output back. The last check shows the limit of this version: a different question gives the same sample sentence.

### Custom Chunk Size

```python
batch_agent = StreamingChatAgent(
    llm_provider="mock",
    model=model,
    streaming=True,
    chunk_size=10,
)

assert batch_agent.chat_config.chunk_size == 10
assert isinstance(batch_agent.strategy, StreamingStrategy)

big_chunks = asyncio.run(collect(batch_agent, "What is Python?"))
assert len(big_chunks) < len(chunks), "Fewer, larger pieces"
assert "".join(big_chunks) == "".join(chunks), "The text is the same"
```

Larger chunk sizes reduce the number of yields, trading latency for throughput. A `chunk_size=10` agent yields up to 10 words per iteration.

### Environment Variable Configuration

All settings can be configured via `KAIZEN_*` environment variables:

| Variable              | Effect                   |
| --------------------- | ------------------------ |
| `KAIZEN_STREAMING`    | Enable/disable streaming |
| `KAIZEN_CHUNK_SIZE`   | Words per chunk          |
| `KAIZEN_LLM_PROVIDER` | Provider selection       |
| `KAIZEN_MODEL`        | Model selection          |

The config reads these at instantiation time.

## Common Mistakes

| Mistake                                      | Correct Pattern                              | Why                                                                                    |
| -------------------------------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------- |
| Forgetting `flush=True` in the print loop    | `print(chunk, end="", flush=True)`           | Without flush, Python buffers output and the streaming effect is invisible             |
| Calling `.stream()` on a non-streaming agent | Check `agent.chat_config.streaming` first    | `.stream()` raises `ValueError` when `StreamingStrategy` is not active                 |
| Using `chunk_size=1` for batch processing    | Use `chunk_size=10-20` for throughput        | Word-by-word streaming has per-yield overhead that adds up in batch workloads        |
| Setting `temperature=0.1` for chat           | Use `0.7` (default) for conversational style | Very low temperature makes responses robotic and repetitive in conversational contexts |

## Exercises

1. Create two `StreamingChatAgent` instances: one with `streaming=True` and one with `streaming=False`. Verify the strategy type of each using `isinstance()`. Then try calling `.stream()` on the non-streaming agent and catch the expected `ValueError`.
2. Create three streaming agents with `chunk_size` values of 1, 5, and 20. For each, describe the expected user experience in a chat UI. Which would you choose for a mobile app with high latency?
3. Compare `StreamingChatConfig.temperature` (0.7) with `SimpleQAConfig.temperature` (0.1) and `ChainOfThoughtConfig.temperature` (0.1). Explain why chat uses a higher temperature.

## Key Takeaways

- `StreamingChatAgent` shows how to read a response in chunks, but in this version its text is a fixed sample
- Dual-mode interface: `.stream()` for streaming, `.run()` for buffered dict output
- `StreamingStrategy` is used when `streaming=True`; `AsyncSingleShotStrategy` when False
- `chunk_size` controls the latency-throughput trade-off (1 = smoothest, 20 = fastest)
- `.stream()` raises `ValueError` without `StreamingStrategy` -- always check or use `streaming=True`
- Higher temperature (0.7) produces more natural conversational style

## Next Chapter

[Chapter 7: Governed Supervisor](07_governed_supervisor.md) -- Use PACT governance to build budget-governed multi-agent supervisors with audit trails and clearance enforcement.
