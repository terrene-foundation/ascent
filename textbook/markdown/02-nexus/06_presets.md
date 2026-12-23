# Chapter 6: Presets

## Overview

Presets provide one-line middleware configuration for common deployment scenarios. Instead of manually adding each middleware, choose a preset: `none`, `lightweight`, `standard`, `saas`, or `enterprise`. This chapter also covers `NexusConfig` for centralized settings, the `NexusEngine` builder pattern, the login check and rate limit that no preset gives you, and the `Preset` enum for cross-SDK parity with the Rust implementation.

## Prerequisites

- Completed Chapter 5: Middleware
- Understanding of middleware stacks and their purpose
- Familiarity with the builder pattern

## Concepts

### What Are Presets?

A preset is a named collection of middleware and plugin factories. Each factory receives a `NexusConfig` and returns a middleware or plugin tuple. Presets are progressive -- each level lists everything from the previous level plus more:

| Preset        | Middleware Factories | Plugin Factories | Lists                               | Really Installed in This Version |
| ------------- | -------------------- | ---------------- | ----------------------------------- | -------------------------------- |
| `none`        | 0                    | 0                | Nothing                             | Nothing                          |
| `lightweight` | 2                    | 0                | CORS + Security Headers             | CORS + Security Headers          |
| `standard`    | 5                    | 0                | + CSRF + Rate Limit + Error Handler | + CSRF                           |
| `saas`        | 5                    | 4                | + JWT + RBAC + Tenant + Audit       | Same as `standard`               |
| `enterprise`  | 5                    | 6                | + SSO + Feature Flags               | Same as `standard`               |

> **Security warning:** in this version many factories are placeholders. They write the log message "not yet implemented" and install nothing. **No preset checks logins, and no preset limits the number of requests**, even when you set `jwt_secret`, `enable_auth=True` or `rate_limit`. Step 4 shows how to add both with `NexusAuthPlugin`.

### NexusConfig

`NexusConfig` centralizes all settings that preset factories need: CORS origins, JWT secrets, rate limits, audit settings, and more. Secrets are redacted in `__repr__()` for safety.

### NexusEngine

`NexusEngine` wraps `Nexus` with enterprise middleware and a fluent builder API. It matches `kailash-rs NexusEngine` for cross-SDK parity.

## Key API

| Method / Property                 | Parameters                                                            | Returns                   | Description                                           |
| --------------------------------- | --------------------------------------------------------------------- | ------------------------- | ----------------------------------------------------- |
| `PRESETS`                         | --                                                                    | `dict[str, PresetConfig]` | All named presets                                     |
| `get_preset(name)`                | `name: str`                                                           | `PresetConfig`            | Get preset by name (raises `ValueError` for unknowns) |
| `PresetConfig`                    | `.name`, `.description`, `.middleware_factories`, `.plugin_factories` | dataclass                 | Preset definition                                     |
| `NexusConfig()`                   | `cors_origins`, `jwt_secret`, `rate_limit`, `environment`, etc.       | config object             | Centralized settings                                  |
| `apply_preset(app, name, config)` | `app: Nexus`, `name: str`, `config: NexusConfig`                      | `None`                    | Apply preset manually                                 |
| `NexusEngine.builder()`           | --                                                                    | `NexusEngineBuilder`      | Start building a NexusEngine                          |
| `.preset(p)`                      | `p: Preset`                                                           | builder                   | Set preset on builder                                 |
| `.bind(addr)`                     | `addr: str`                                                           | builder                   | Set the port (the host is ignored: see Step 5)        |
| `.config(**kwargs)`               | keyword args                                                          | builder                   | Set Nexus config                                      |
| `.build()`                        | --                                                                    | `NexusEngine`             | Build the engine                                      |
| `.enterprise(config)`             | `EnterpriseMiddlewareConfig`                                          | builder                   | Set enterprise config                                 |
| `Preset` enum                     | `NONE`, `SAAS`, `ENTERPRISE`                                          | enum                      | Cross-SDK preset enum                                 |
| `NexusAuthPlugin(jwt, rate_limit)` | `jwt: JWTConfig`, `rate_limit: RateLimitConfig`                       | `NexusAuthPlugin`         | Login check with JWT tokens, and a rate limit         |
| `app.add_plugin(plugin)`          | `plugin`                                                              | `Nexus`                   | Install a plugin                                      |

## Code Walkthrough

### Step 1: Explore the Preset Registry

```python
from nexus.presets import PRESETS, get_preset

assert "none" in PRESETS
assert "lightweight" in PRESETS
assert "standard" in PRESETS
assert "saas" in PRESETS
assert "enterprise" in PRESETS

lightweight = get_preset("lightweight")
assert lightweight.name == "lightweight"
assert len(lightweight.middleware_factories) == 2
```

### Step 2: NexusConfig

```python
import os
import secrets

from nexus.presets import NexusConfig

# In a real app, always read the secret from the environment (.env), and stop
# if it is missing. Never write a secret in your code.
jwt_secret = os.environ.get("JWT_SECRET_KEY") or secrets.token_urlsafe(32)

config = NexusConfig(
    cors_origins=["https://app.example.com"],
    jwt_secret=jwt_secret,
    rate_limit=200,
    environment="production",
)

# Secrets are redacted in repr
repr_str = repr(config)
assert "[REDACTED]" in repr_str
assert jwt_secret not in repr_str
```

### Step 3: Using Presets with Nexus Constructor

```python
from nexus import Nexus

app = Nexus(
    preset="lightweight",
    cors_origins=["https://app.example.com"],
    enable_durability=False,
)

assert app._active_preset == "lightweight"
```

This is the simplest way to apply a preset -- pass `preset=` to the constructor.

### Step 4: Add a Login Check and a Rate Limit

This function sends requests to an app inside this process, without a token:

```python
import asyncio

import httpx


def send(app: Nexus, method: str, path: str, times: int = 1) -> httpx.Response:
    """Send requests without a token, inside this process. Return the last answer."""

    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app.fastapi_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost"
        ) as client:
            for _ in range(times):
                response = await client.request(method, path)
            return response

    return asyncio.run(run())
```

First see the problem. Here we ask for a login check (`enable_auth`) and a limit of 5 requests per minute. Nexus accepts both settings, and enforces neither:

```python
saas_app = Nexus(
    preset="saas",
    api_port=8002,
    enable_auth=True,
    rate_limit=5,
    enable_durability=False,
)

assert [m.name for m in saas_app.middleware] == [
    "CORSMiddleware",
    "SecurityHeadersMiddleware",
    "CSRFMiddleware",
]
assert saas_app.plugins == {}  # No JWT, RBAC, tenant or audit plugin

# Danger: no token is needed, and the 20th request still gets an answer
assert send(saas_app, "GET", "/workflows", times=20).status_code == 200
```

To get both, install `NexusAuthPlugin`. (The import shows a `DeprecationWarning`: this part of Nexus is moving to a new place.)

```python
from nexus.auth import JWTConfig, NexusAuthPlugin, RateLimitConfig

safe_app = Nexus(preset="saas", api_port=8003, enable_durability=False)
safe_app.add_plugin(
    NexusAuthPlugin(
        jwt=JWTConfig(secret=jwt_secret),
        rate_limit=RateLimitConfig(requests_per_minute=5, burst_size=0),
    )
)

assert "nexus_auth" in safe_app.plugins
assert send(safe_app, "GET", "/workflows").status_code == 401  # Protected
assert send(safe_app, "GET", "/health").status_code == 200  # Open to everyone
assert send(safe_app, "GET", "/metrics").status_code == 200  # Open to everyone

# Three requests are used. The fifth is the last one allowed this minute.
assert send(safe_app, "GET", "/health", times=2).status_code == 200
assert send(safe_app, "GET", "/health").status_code == 429  # Too many requests
```

A request without a valid token now gets a 401 answer, except on a short list of open routes. By default these are `/health`, `/metrics`, `/docs`, `/openapi.json`, `/redoc`, `/auth/login`, `/auth/refresh` and `/auth/sso/*`. So everyone can read your metrics and your API description. To choose your own list, use `JWTConfig(secret=..., exempt_paths=["/health"])`.

> **In a notebook:** `asyncio.run()` fails there, because a notebook already runs an event loop. Run this step as a `.py` file.

### Step 5: NexusEngine Builder

```python
from nexus import NexusEngine, Preset

engine = (
    NexusEngine.builder()
    .preset(Preset.SAAS)
    .bind("0.0.0.0:8080")
    .config(enable_durability=False)
    .build()
)

assert isinstance(engine.nexus, Nexus)
assert engine.bind_addr == "0.0.0.0:8080"
```

The builder pattern provides fluent configuration.

> **Security warning:** the engine uses only the **port** of `bind()`. In this version `start()` listens on every network interface (`0.0.0.0`), even if you ask for `127.0.0.1`. Use a firewall to keep the port private.

This check replaces the function that opens the port, so that it only notes the host:

```python
local_engine = (
    NexusEngine.builder()
    .bind("127.0.0.1:8081")
    .config(enable_durability=False)
    .build()
)
hosts: list[str] = []
local_engine.nexus._http_transport.run_blocking = lambda host: hosts.append(host)
local_engine.start()
local_engine.close()

assert hosts == ["0.0.0.0"]  # Not 127.0.0.1
```

### Step 6: EnterpriseMiddlewareConfig

```python
from nexus.engine import EnterpriseMiddlewareConfig

enterprise_config = EnterpriseMiddlewareConfig(
    enable_csrf=True,
    enable_audit=True,
    enable_metrics=True,
    enable_rate_limiting=True,
    rate_limit_rpm=500,
    enable_cors=True,
    cors_origins=["https://api.example.com"],
)

engine2 = (
    NexusEngine.builder()
    .enterprise(enterprise_config)
    .bind("0.0.0.0:9090")
    .config(enable_durability=False)
    .build()
)

assert engine2.enterprise_config.rate_limit_rpm == 500  # Only a stored value
assert [m.name for m in engine2.nexus.middleware] == [
    "CORSMiddleware",
    "SecurityHeadersMiddleware",
    "CSRFMiddleware",
]
```

The engine passes the CORS origins and the metrics switch on to Nexus. The other switches, such as `enable_audit`, are stored but add no middleware. `rate_limit_rpm` is stored too, but nothing enforces it. Use `NexusAuthPlugin`, as in Step 4: `engine2.nexus.add_plugin(...)`.

### Step 7: Register Workflows on NexusEngine

```python
from kailash import WorkflowBuilder

wb = WorkflowBuilder()
wb.add_node("PythonCodeNode", "double", {
    "code": "output = n * 2",
    "inputs": {"n": "int"},
    "output_type": "int",
})

engine.register("double", wb.build(name="double"))
assert "double" in engine.nexus._workflows
```

`NexusEngine.register()` delegates to the underlying Nexus instance.

## Common Mistakes

| Mistake                                                  | Problem                         | Fix                                    |
| -------------------------------------------------------- | ------------------------------- | -------------------------------------- |
| Expecting a preset to check logins                       | Anyone can call your workflows  | Install `NexusAuthPlugin`              |
| Expecting `rate_limit=` to limit requests                | Nothing limits them             | Use `RateLimitConfig` in the plugin    |
| Expecting the login check on every route                 | `/metrics` and `/docs` are open | Set `exempt_paths` in `JWTConfig`      |
| Misspelling preset name                                  | `ValueError: Unknown preset`    | Check `PRESETS.keys()` for valid names |
| Overriding preset with `add_middleware()` after applying | Duplicate middleware            | Choose one approach: preset OR manual  |
| Logging NexusConfig with secrets                         | Security leak                   | Use `repr()` which redacts secrets     |

## Exercises

1. **Preset Inventory**: Iterate over all presets and print their name, middleware count, and plugin count. Create a table showing the progressive growth from `none` to `enterprise`.

2. **NexusConfig Defaults**: Create a `NexusConfig()` with no arguments. Print all default values. Which settings are development-friendly? Which are security-conscious?

3. **Engine Builder**: Build a `NexusEngine` with the `ENTERPRISE` preset, a bind address of `"0.0.0.0:8443"`, and a workflow of your own. Add a login check and a limit of 3 requests per minute to `engine.nexus`. Use `send()` from Step 4 to show that both work.

## Key Takeaways

- Five named presets provide progressive middleware stacks: none, lightweight, standard, saas, enterprise.
- `get_preset(name)` retrieves a preset; `ValueError` for unknown names.
- `NexusConfig` centralizes all settings with secret redaction in `repr()`.
- `Nexus(preset="lightweight")` is the simplest one-line middleware setup.
- `NexusEngine.builder()` provides a fluent builder. It ignores the host in `bind()`.
- The `Preset` enum (`NONE`, `SAAS`, `ENTERPRISE`) maintains cross-SDK parity.
- `EnterpriseMiddlewareConfig` sets the CORS origins and metrics for the engine.
- No preset checks logins or limits requests. Install `NexusAuthPlugin`, and check its open routes.

## Next Chapter

[Chapter 7: Event Bus](07_event_bus.md) -- Deep dive into the EventBus for event-driven patterns, including publishing, subscribing, filtering, and history management.
