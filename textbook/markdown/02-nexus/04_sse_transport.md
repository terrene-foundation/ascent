# Chapter 4: SSE Transport

## Overview

Server-Sent Events (SSE) provide one-way real-time streaming from server to client over HTTP. Nexus uses SSE to stream EventBus events to browser dashboards, monitoring tools, and other clients. This chapter covers the `register_sse_endpoint()` function and its limits, the `EventBus` class, event publishing and subscription, and how SSE filtering works. SSE is the bridge between Nexus's internal event system and external consumers.

## Prerequisites

- Completed Chapters 1-3 (Nexus basics, HTTP/MCP transports)
- Understanding of HTTP streaming concepts
- Familiarity with async generators in Python

## Concepts

### What Are Server-Sent Events?

SSE is a W3C standard for one-way streaming from server to client over HTTP. Unlike WebSockets (bidirectional), SSE is server-to-client only, making it simpler and sufficient for monitoring dashboards and event feeds. The format is plain text:

```
data: {"event_type": "handler.called", "timestamp": "...", ...}\n\n
```

### The EventBus

Nexus's `EventBus` is the source of all events. It uses a `janus.Queue` to bridge synchronous publishers (any thread) and asynchronous consumers (SSE endpoint, subscribers). The bus maintains a bounded history (default 256 events) and supports filtered subscriptions.

### Why Is SSE Opt-In?

SSE adds an HTTP endpoint, and it needs a running EventBus. Not every application needs real-time event streaming, so you turn it on yourself.

> **Known problems in this version:** `register_sse_endpoint(app)` adds `GET /events/stream`, but this route answers every request with a 422 error. Also, `app.start()` does not start the EventBus. Step 8 shows both problems, and a small route of your own that works.

## Key API

| Method / Property                            | Parameters                                                      | Returns         | Description                                       |
| -------------------------------------------- | --------------------------------------------------------------- | --------------- | ------------------------------------------------- |
| `register_sse_endpoint(app)`                 | `app: Nexus`                                                    | `None`          | Add `GET /events/stream` (answers 422: see Step 8) |
| `EventBus.sse_url()`                         | --                                                              | `str`           | Returns the canonical SSE path `"/events/stream"` |
| `EventBus(capacity)`                         | `capacity: int = 256`                                           | `EventBus`      | Create a bounded event bus                        |
| `bus.publish(event)`                         | `event: NexusEvent`                                             | `None`          | Publish an event (sync, thread-safe)              |
| `bus.publish_handler_registered(name)`       | `name: str`                                                     | `None`          | Convenience: publish a HANDLER_REGISTERED event   |
| `bus.subscribe()`                            | --                                                              | `asyncio.Queue` | Subscribe to all events                           |
| `bus.subscribe_filtered(predicate)`          | `predicate: Callable`                                           | `asyncio.Queue` | Subscribe to matching events only                 |
| `bus.subscriber_count`                       | --                                                              | `int`           | Number of active subscribers                      |
| `bus.get_history(event_type, limit)`         | `event_type: str`, `limit: int`                                 | `list[dict]`    | Read from bounded history deque                   |
| `NexusEvent(event_type, handler_name, data)` | `event_type: NexusEventType`, `handler_name: str`, `data: dict` | `NexusEvent`    | Create an event                                   |
| `event.to_dict()`                            | --                                                              | `dict`          | Serialize for JSON transport                      |
| `NexusEvent.from_dict(d)`                    | `d: dict`                                                       | `NexusEvent`    | Deserialize from dict                             |

## Code Walkthrough

### Step 1: Register the SSE Endpoint

```python
from nexus import Nexus, register_sse_endpoint

app = Nexus(api_port=8000, enable_durability=False)
register_sse_endpoint(app)
```

This adds the route `GET /events/stream`. It should stream events from the EventBus in SSE format, but in this version it answers with a 422 error. Step 8 shows a route that works.

### Step 2: EventBus SSE URL

```python
from nexus.events import EventBus

sse_path = EventBus.sse_url()
assert sse_path == "/events/stream"
```

`sse_url()` returns the canonical path, matching the Rust SDK's `EventBus::sse_url()`.

### Step 3: Access the Internal EventBus

```python
bus = app._event_bus
assert isinstance(bus, EventBus)
```

Nexus creates an EventBus internally with a default capacity of 256 events.

### Step 4: Publish Events

```python
from nexus.events import NexusEvent, NexusEventType

event = NexusEvent(
    event_type=NexusEventType.HANDLER_CALLED,
    handler_name="greet",
    data={"user": "Alice"},
)
bus.publish(event)

# Convenience method
bus.publish_handler_registered("my_handler")
```

`publish()` is thread-safe and non-blocking. Events enter the janus sync queue and are dispatched to subscribers once `bus.start()` launches the async dispatch loop.

### Step 5: Event Serialization

```python
event_dict = event.to_dict()
assert event_dict["event_type"] == "handler.called"
assert event_dict["handler_name"] == "greet"
assert event_dict["data"]["user"] == "Alice"

restored = NexusEvent.from_dict(event_dict)
assert restored.event_type == event.event_type
```

`to_dict()` produces JSON-serializable output for SSE transport. `from_dict()` reconstructs the event for round-trip serialization.

### Step 6: Subscribe to Events

```python
import asyncio

q_all = bus.subscribe()
assert isinstance(q_all, asyncio.Queue)

q_filtered = bus.subscribe_filtered(
    lambda evt: evt.event_type == NexusEventType.HANDLER_CALLED
)
assert isinstance(q_filtered, asyncio.Queue)

assert bus.subscriber_count == 2
```

`subscribe()` returns a queue that receives all events. `subscribe_filtered()` takes a predicate function and only delivers matching events.

### Step 7: Query Event History

```python
history = bus.get_history()
assert isinstance(history, list)

history_filtered = bus.get_history(event_type="handler.called", limit=10)
```

`get_history()` reads from the internal bounded deque with optional filters. The dispatch loop fills the history, so it stays empty until `bus.start()` runs.

### Step 8: Make the Stream Work

First see the problem. This function asks the built-in route for its status code, inside this process:

```python
import httpx


def answer_of_built_in_route() -> int:
    """Ask GET /events/stream for its status code, without opening a port."""

    async def run() -> int:
        transport = httpx.ASGITransport(app=app.fastapi_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost"
        ) as client:
            response = await client.get("/events/stream")
            return response.status_code

    return asyncio.run(asyncio.wait_for(run(), timeout=10))


assert answer_of_built_in_route() == 422  # An error, not a stream
```

So add your own route, and start the bus together with the server:

```python
from contextlib import asynccontextmanager

from nexus.sse import _sse_generator
from starlette.requests import Request
from starlette.responses import StreamingResponse


def add_live_events(app: Nexus, path: str = "/events/live") -> None:
    """Add a working SSE route, and run the EventBus with the server."""

    async def live_events(request: Request) -> StreamingResponse:
        event_type = request.query_params.get("event_type")
        stream = _sse_generator(app, event_type=event_type)
        return StreamingResponse(stream, media_type="text/event-stream")

    server = app.fastapi_app
    server.add_api_route(path, live_events, methods=["GET"], response_model=None)

    # The lifespan is the code that a server runs when it starts and stops
    original_lifespan = server.router.lifespan_context

    @asynccontextmanager
    async def lifespan_with_bus(server_app):
        async with original_lifespan(server_app) as state:
            await app._event_bus.start()
            try:
                yield state
            finally:
                await app._event_bus.stop()

    server.router.lifespan_context = lifespan_with_bus
```

Call `add_live_events(app)` before `app.start()`. Clients then connect to `GET /events/live`, or to `GET /events/live?event_type=handler.called` for one type of event.

This check runs the startup steps of an app without opening a port. Without `add_live_events()`, the event is not delivered:

```python
def events_delivered(live: bool) -> int:
    """Run an app's startup steps, publish one event, count what arrives."""
    demo = Nexus(enable_durability=False)
    if live:
        add_live_events(demo)
        assert "/events/live" in [route.path for route in demo.fastapi_app.routes]

    async def run() -> int:
        inbox = demo._event_bus.subscribe()  # The SSE generator does the same
        server = demo.fastapi_app
        async with server.router.lifespan_context(server):
            demo._event_bus.publish(event)
            await asyncio.sleep(0.2)
        return inbox.qsize()

    return asyncio.run(run())


assert events_delivered(live=False) == 0
assert events_delivered(live=True) == 1
```

> **Security warning:** everyone who can reach the port can read this stream. Before you publish private data, add a login check (Chapter 6).

> **In a notebook:** `asyncio.run()` fails there, because a notebook already runs an event loop. Run this step as a `.py` file.

## Common Mistakes

| Mistake                                         | Problem                                                         | Fix                                                      |
| ----------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------------------- |
| Expecting history before `bus.start()`          | Events are in the janus queue, not history, until dispatch runs | Run the dispatch loop or check the queue directly        |
| Relying on `register_sse_endpoint(app)`         | `/events/stream` answers 422                                    | Add your own route, as in Step 8                         |
| Not starting the EventBus                       | Clients connect but get no events                               | Start it with the server, as in Step 8                   |
| Not handling SSE keepalives                     | Client may disconnect after 15s silence                         | The SSE generator sends keepalive comments automatically |
| Creating EventBus with very small capacity      | Events evicted before consumers read them                       | Use capacity >= 256 for production                       |

## Exercises

1. **Event Round-Trip**: Create five `NexusEvent` instances with different event types. Serialize each with `to_dict()`, then restore with `from_dict()`. Verify all fields survive the round trip.

2. **Filtered Subscriptions**: Create an EventBus and add three subscribers: one unfiltered, one for `HANDLER_CALLED` events only, and one for `HANDLER_ERROR` events only. Verify the subscriber count is 3.

3. **History Capacity**: Create an EventBus with `capacity=5`. Directly append 10 events to `_history`. Verify that only the 5 most recent events survive, demonstrating the bounded deque behavior.

## Key Takeaways

- `register_sse_endpoint(app)` adds `GET /events/stream`, but in this version the route answers 422. Add your own route.
- `app.start()` does not start the EventBus. Start it with the server.
- `EventBus.sse_url()` returns the canonical SSE path `"/events/stream"`.
- Events are published via `bus.publish()` (sync, thread-safe).
- SSE format: `data: {json}\n\n` with 15-second keepalive comments.
- Optional `?event_type=` query parameter enables server-side filtering.
- EventBus stores bounded history (default 256 events) and drops the oldest first.

## Next Chapter

[Chapter 5: Middleware](05_middleware.md) -- Add middleware to Nexus for CORS, security headers, CSRF protection, and response caching.
