# Chapter 3: MCP Transport

## Overview

The MCP (Model Context Protocol) transport enables AI agents to interact with Nexus handlers as MCP tools. When registered, each handler becomes an MCP tool that agents can invoke directly. This chapter covers `MCPTransport` configuration, the tool naming convention, the background thread architecture, what a Nexus application really offers to agents, and how to offer a tool that works. MCP is the bridge between your code and the AI agent ecosystem.

## Prerequisites

- Completed Chapters 1-2 (Nexus basics, HTTP transport)
- Understanding of the Transport ABC
- Conceptual familiarity with MCP (Model Context Protocol)

## Concepts

### What Is MCP Transport?

MCPTransport registers Nexus handlers as MCP tools via FastMCP. AI agents can call these tools over the MCP protocol, enabling them to use your workflows as capabilities.

### Tool Naming Convention

When a handler named `"greet"` is registered, MCPTransport creates an MCP tool named `"{namespace}_{handler_name}"`. With the default namespace `"nexus"`, the tool becomes `"nexus_greet"`. This namespace prevents collisions when multiple Nexus instances serve tools through the same MCP platform.

### Background Thread Architecture

MCPTransport runs the FastMCP server in a **daemon thread** with its own asyncio event loop. This is necessary because the main thread is blocked by uvicorn (HTTP), so MCP needs its own loop. When you call these methods:

1. `start()` -- creates FastMCP, registers tools, spawns daemon thread
2. `stop()` -- signals the loop to stop, joins the thread (5s timeout)

The daemon flag ensures the thread dies with the process.

### What Works in This Version

In this version, a Nexus app does **not** offer your handlers to agents by itself:

- `app.start()` runs only the HTTP server. The log line "MCP Tool: workflow_greet" is misleading.
- `app.add_transport(MCPTransport(...))` only puts the transport in a list inside Nexus. `app.start()` does not start it, a new handler is not passed on to it, and `app.stop()` does not stop it.
- The option `enable_http_transport=True` makes Nexus create an MCP server, but that server offers no tools.

To use an `MCPTransport`, your own code must call its `start()` and `stop()`. It also needs the separate `fastmcp` package. If `fastmcp` is missing, `start()` only writes a log message and the transport does not run, so check `mcp.is_running`.

To offer a tool to agents, use `MCPServer` from the `kailash-mcp` package. Step 6 shows how.

## Key API

| Method / Property                        | Parameters                                                                           | Returns           | Description                                  |
| ---------------------------------------- | ------------------------------------------------------------------------------------ | ----------------- | -------------------------------------------- |
| `MCPTransport()`                         | `port: int = 3001`, `namespace: str = "nexus"`, `server_name: str = "kailash-nexus"` | `MCPTransport`    | Create an MCP transport                      |
| `mcp.name`                               | --                                                                                   | `str`             | Always returns `"mcp"`                       |
| `mcp.port`                               | --                                                                                   | `int`             | WebSocket port for MCP server                |
| `mcp.is_running`                         | --                                                                                   | `bool`            | Whether the transport is active              |
| `mcp._namespace`                         | --                                                                                   | `str`             | Tool name prefix                             |
| `mcp._server`                            | --                                                                                   | `FastMCP \| None` | The underlying FastMCP server                |
| `mcp._thread`                            | --                                                                                   | `Thread \| None`  | The daemon thread (None before start)        |
| `mcp.health_check()`                     | --                                                                                   | `dict`            | Transport health status                      |
| `mcp.on_handler_registered(handler_def)` | `handler_def: HandlerDef`                                                            | `None`            | Add one MCP tool; Nexus does not call it     |
| `app.add_transport(transport)`           | `transport: Transport`                                                               | `Nexus`           | List a transport in Nexus; does not start it |
| `MCPServer(name)`                        | `name: str`                                                                          | `MCPServer`       | An MCP server from `kailash-mcp` that works  |
| `@server.tool()`                         | --                                                                                   | decorator         | Offer a function to agents as a tool         |

## Code Walkthrough

### Step 1: Create an MCPTransport

```python
from nexus.transports import MCPTransport, Transport

mcp = MCPTransport(
    port=4001,
    namespace="myapp",
    server_name="my-nexus-service",
)

assert isinstance(mcp, MCPTransport)
assert isinstance(mcp, Transport)
assert mcp.name == "mcp"
assert mcp.port == 4001
assert mcp.is_running is False
assert mcp._server is None
```

Key parameters: `port` sets the WebSocket port (default 3001), `namespace` sets the tool name prefix, and `server_name` sets the FastMCP server identity.

### Step 2: Understand Tool Naming

```python
assert mcp._namespace == "myapp"
# Handler "greet" becomes MCP tool "myapp_greet"
```

The namespace prevents tool name collisions. If two Nexus instances both register a `"greet"` handler, namespaces `"app1"` and `"app2"` produce distinct tools `"app1_greet"` and `"app2_greet"`.

### Step 3: Default Configuration

```python
mcp_default = MCPTransport()

assert mcp_default.port == 3001
assert mcp_default._namespace == "nexus"
assert mcp_default._server_name == "kailash-nexus"
```

The defaults produce MCP tools like `"nexus_handler_name"`.

### Step 4: Add to Nexus

To see what Nexus does with an added transport, use an `MCPTransport` that notes each call it gets:

```python
import asyncio

from nexus import Nexus


class RecordingMCPTransport(MCPTransport):
    """An MCPTransport that notes each call it gets from Nexus."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.calls: list[str] = []

    async def start(self, registry) -> None:
        self.calls.append("start")

    async def stop(self) -> None:
        self.calls.append("stop")

    def on_handler_registered(self, handler_def) -> None:
        self.calls.append("on_handler_registered")


app = Nexus(api_port=8000, enable_durability=False)
custom_mcp = RecordingMCPTransport(port=5001, namespace="tutorial")
result = app.add_transport(custom_mcp)

assert result is app  # add_transport() returns the app, so calls can be chained
assert custom_mcp in app._transports
```

### Step 5: See What `app.start()` Really Starts

Register a handler:

```python
@app.handler("greet", description="Greet a user")
async def greet(name: str) -> dict:
    return {"message": f"Hello, {name}!"}


assert custom_mcp.calls == []  # The added transport was not told
```

Now call `app.start()`. Normally it opens a port and waits. Here we replace the function that opens the port, so that it only writes down its name:

```python
servers_started: list[str] = []
app._http_transport.run_blocking = lambda host: servers_started.append("HTTP")

app.start()
app.stop()

assert servers_started == ["HTTP"]
assert app._mcp_server is None  # Nexus made no MCP server
assert custom_mcp.calls == []  # Never started, and never stopped
```

`app.start()` started the HTTP server and nothing else. The option `enable_http_transport=True` does not help. It creates an MCP server, but the server offers no tools:

```python
option_app = Nexus(enable_durability=False, enable_http_transport=True)


@option_app.handler("greet", description="Greet a user")
async def greet_again(name: str) -> dict:
    return {"message": f"Hello, {name}!"}


assert asyncio.run(option_app._mcp_server._mcp.list_tools()) == []
```

### Step 6: Offer a Tool to Agents with MCPServer

The `kailash-mcp` package has an MCP server that works. Named arguments work as you expect:

```python
from kailash_mcp import MCPServer

tool_server = MCPServer("greeter")


@tool_server.tool()
async def greet_user(name: str) -> dict:
    """Greet a user."""
    return {"message": f"Hello, {name}!"}


# Ask the server the way an agent does: list the tools, then call one
tools = asyncio.run(tool_server._mcp.list_tools())
assert [tool.name for tool in tools] == ["greet_user"]
assert list(tools[0].inputSchema["properties"]) == ["name"]

reply = asyncio.run(tool_server._mcp.call_tool("greet_user", {"name": "Ada"}))
assert "Hello, Ada!" in str(reply)
```

To use it, put the server in its own file and end the file with `tool_server.run()`. The agent's program starts that file and talks to it through standard input and output. No network port is opened.

> **In a notebook:** `asyncio.run()` fails there, because a notebook already runs an event loop. Write `await` in front of the call instead, for example `tools = await tool_server._mcp.list_tools()`.

### Step 7: Health Check

```python
health = mcp.health_check()

assert health["transport"] == "mcp"
assert health["running"] is False
assert health["port"] == 4001
assert health["server"] is False
```

## Common Mistakes

| Mistake                                                 | Problem                                  | Fix                                                               |
| ------------------------------------------------------- | ---------------------------------------- | ----------------------------------------------------------------- |
| Expecting agents to see your Nexus handlers             | `app.start()` runs only the HTTP server  | Offer the tool with `MCPServer` from `kailash-mcp`                |
| Expecting `app.start()` to start an added transport     | `add_transport()` only lists it          | Start the transport in your own code, and check `mcp.is_running`  |
| Using the same namespace for multiple instances         | Tool name collisions                     | Use unique namespaces per Nexus instance                          |
| Forgetting the daemon thread runs a separate event loop | Shared async state issues                | Keep MCP handler logic self-contained                             |
| Using the same port for HTTP and MCP                    | Port conflict                            | Use different ports (e.g., 8000 for HTTP, 5001 for `MCPTransport`) |

## Exercises

1. **Namespace Design**: Create three `MCPTransport` instances with namespaces `"analytics"`, `"auth"`, and `"payments"`. For each, write out what the MCP tool name would be for a handler called `"process"`.

2. **Health Check Comparison**: Create both an `HTTPTransport` and an `MCPTransport`. Call `health_check()` on each and compare the returned dictionaries. What keys are shared? What keys are unique to each transport type?

3. **Multi-Transport Nexus**: Create a Nexus instance and add two `RecordingMCPTransport` instances from Step 4 with different ports and namespaces. Register a handler. Verify that both are in `app._transports`, and that neither got a call.

## Key Takeaways

- MCPTransport registers handlers as MCP tools for AI agents.
- Tool names follow the pattern `"{namespace}_{handler_name}"` to avoid collisions.
- The transport runs in a background daemon thread with its own event loop.
- `app.add_transport()` lists a transport, but `app.start()` does not start it.
- In this version, `app.start()` runs only the HTTP server, so agents cannot reach your handlers.
- To offer a tool to agents, use `MCPServer` from `kailash-mcp`.
- `health_check()` reports transport status for monitoring.
- `on_handler_registered()` adds one tool to a running transport, but Nexus does not call it for you.

## Next Chapter

[Chapter 4: SSE Transport](04_sse_transport.md) -- Configure Server-Sent Events for real-time event streaming from the Nexus EventBus.
