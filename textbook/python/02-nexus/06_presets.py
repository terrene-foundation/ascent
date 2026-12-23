# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Nexus / Presets
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Use built-in presets (lightweight, standard, saas, enterprise)
#            and the NexusEngine builder pattern
# LEVEL: Intermediate
# PARITY: Full — Rust has Preset enum and NexusEngine::builder()
# VALIDATES: Preset, PresetConfig, NexusConfig, apply_preset, get_preset,
#            NexusEngine, NexusEngineBuilder, EnterpriseMiddlewareConfig,
#            NexusAuthPlugin
#
# Run: uv run python textbook/python/02-nexus/06_presets.py
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os
import secrets

from nexus import Nexus
from nexus.presets import PRESETS, NexusConfig, PresetConfig, apply_preset, get_preset

# ── 1. Preset registry ─────────────────────────────────────────────
# Nexus ships with five named presets, each encoding a middleware stack
# as best practice. PRESETS is a dict mapping name -> PresetConfig.

assert isinstance(PRESETS, dict)
assert "none" in PRESETS
assert "lightweight" in PRESETS
assert "standard" in PRESETS
assert "saas" in PRESETS
assert "enterprise" in PRESETS

# ── 2. PresetConfig structure ──────────────────────────────────────
# Each preset has a name, description, and two lists of factory
# functions: middleware_factories and plugin_factories.
# Factories receive a NexusConfig and return middleware/plugin tuples.

lightweight = get_preset("lightweight")

assert isinstance(lightweight, PresetConfig)
assert lightweight.name == "lightweight"
assert "CORS" in lightweight.description
assert len(lightweight.middleware_factories) == 2  # CORS + Security Headers
assert len(lightweight.plugin_factories) == 0  # No plugins

# ── 3. Inspect all presets ─────────────────────────────────────────
# Each preset lists more factories than the one before it.

none_preset = get_preset("none")
assert len(none_preset.middleware_factories) == 0
assert len(none_preset.plugin_factories) == 0

standard = get_preset("standard")
assert (
    len(standard.middleware_factories) == 5
)  # CORS + SecHeaders + CSRF + RateLimit + ErrorHandler

saas = get_preset("saas")
assert len(saas.middleware_factories) == 5
assert len(saas.plugin_factories) == 4  # JWT + RBAC + Tenant + Audit

enterprise = get_preset("enterprise")
assert len(enterprise.middleware_factories) == 5
assert len(enterprise.plugin_factories) == 6  # SaaS plugins + SSO + FeatureFlags

# IMPORTANT: many factories are placeholders in this version. They write a
# log message, "not yet implemented", and install nothing. What you really
# get:
#   lightweight                 -> CORS + security headers
#   standard, saas, enterprise  -> CORS + security headers + CSRF
# NO preset checks logins, and NO preset limits the number of requests.
# Section 8 shows this, and how to add both yourself.

# ── 4. get_preset validation ──────────────────────────────────────
# get_preset() raises ValueError for unknown preset names.

try:
    get_preset("nonexistent")
    assert False, "Should have raised ValueError"
except ValueError as e:
    assert "Unknown preset" in str(e)
    assert "nonexistent" in str(e)

# ── 5. NexusConfig ─────────────────────────────────────────────────
# NexusConfig holds all configuration that preset factories need.
# It covers CORS, JWT, RBAC, rate limiting, audit, SSO, and more.
# Secrets are redacted in __repr__() for safety.

# In a real app, always read the secret from the environment (.env), and stop
# if it is missing. This tutorial makes a random one if you have not set it.
jwt_secret = os.environ.get("JWT_SECRET_KEY") or secrets.token_urlsafe(32)

config = NexusConfig(
    cors_origins=["https://app.example.com"],
    cors_allow_credentials=False,
    jwt_secret=jwt_secret,
    jwt_algorithm="HS256",
    rate_limit=200,
    audit_enabled=True,
    environment="production",
)

assert config.cors_origins == ["https://app.example.com"]
assert config.jwt_algorithm == "HS256"
assert config.rate_limit == 200
assert config.environment == "production"

# Secrets are redacted in repr
repr_str = repr(config)
assert "[REDACTED]" in repr_str
assert jwt_secret not in repr_str

# ── 6. NexusConfig defaults ───────────────────────────────────────
# The defaults are made for development, not for a public server.

defaults = NexusConfig()

assert defaults.cors_origins == ["*"]  # Permissive for dev
assert defaults.cors_allow_credentials is False  # Secure default
assert defaults.jwt_secret is None  # No JWT by default
assert defaults.rate_limit == 100  # Stored, but not enforced: see section 8
assert defaults.audit_enabled is True
assert defaults.tenant_header == "X-Tenant-ID"
assert defaults.environment == "development"

# ── 7. Using presets with Nexus constructor ────────────────────────
# The simplest way to apply a preset: pass preset= to the Nexus
# constructor. Nexus builds a NexusConfig from its own parameters
# and calls apply_preset() internally.

app = Nexus(
    preset="lightweight",
    cors_origins=["https://app.example.com"],
    enable_durability=False,
)

assert isinstance(app, Nexus)
assert app._active_preset == "lightweight"

# ── 8. Applying presets manually ──────────────────────────────────
# For more control, create a NexusConfig and call apply_preset()
# directly. This lets you customize the config before applying.

app2 = Nexus(api_port=8001, enable_durability=False)

custom_config = NexusConfig(
    cors_origins=["https://custom.example.com"],
    rate_limit=500,
    environment="staging",
)

apply_preset(app2, "lightweight", custom_config)

# The preset middleware is now applied to app2.
assert [m.name for m in app2.middleware] == [
    "CORSMiddleware",
    "SecurityHeadersMiddleware",
]

# WARNING: the "saas" preset does not protect your app. Here we ask for a
# login check (enable_auth) and a limit of 5 requests per minute. Nexus
# accepts both settings, and enforces neither.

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

# To get a login check and a rate limit, install NexusAuthPlugin. (The import
# shows a DeprecationWarning: this part of Nexus is moving to a new place.)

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

# A request without a valid token gets a 401 answer, except on a short list
# of open routes. By default these are /health, /metrics, /docs,
# /openapi.json, /redoc, /auth/login, /auth/refresh and /auth/sso/*. So
# everyone can read your metrics and your API description. To choose your
# own list, use JWTConfig(secret=..., exempt_paths=["/health"]).

# ── 9. NexusEngine builder pattern ─────────────────────────────────
# NexusEngine wraps Nexus with enterprise middleware and a fluent
# builder API. This matches kailash-rs NexusEngine for cross-SDK
# parity.

from nexus import NexusEngine, Preset
from nexus.engine import EnterpriseMiddlewareConfig, NexusEngineBuilder

# The Preset enum has three values
assert Preset.NONE.value == "none"
assert Preset.SAAS.value == "saas"
assert Preset.ENTERPRISE.value == "enterprise"

# ── 10. NexusEngine.builder() ──────────────────────────────────────
# builder() returns a NexusEngineBuilder with fluent methods.

builder = NexusEngine.builder()
assert isinstance(builder, NexusEngineBuilder)

# Chain configuration methods
engine = (
    NexusEngine.builder()
    .preset(Preset.SAAS)
    .bind("0.0.0.0:8080")
    .config(enable_durability=False)
    .build()
)

assert isinstance(engine, NexusEngine)
assert isinstance(engine.nexus, Nexus)
assert engine.bind_addr == "0.0.0.0:8080"

# WARNING: the engine uses only the PORT of bind(). In this version start()
# listens on every network interface (0.0.0.0), even if you ask for
# 127.0.0.1. Use a firewall to keep the port private. To see this, we replace
# the function that opens the port, so that it only notes the host.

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

# ── 11. EnterpriseMiddlewareConfig ─────────────────────────────────
# You can pass an explicit EnterpriseMiddlewareConfig to the builder. The
# engine passes the CORS origins and the metrics switch on to Nexus. The
# other switches, such as enable_audit, are stored but add no middleware.
# rate_limit_rpm is stored too, but nothing enforces it.

enterprise_config = EnterpriseMiddlewareConfig(
    enable_csrf=True,
    enable_audit=True,
    enable_metrics=True,
    enable_rate_limiting=True,
    rate_limit_rpm=500,
    enable_cors=True,
    cors_origins=["https://api.example.com"],
)

assert enterprise_config.rate_limit_rpm == 500
assert enterprise_config.enable_csrf is True

engine2 = (
    NexusEngine.builder()
    .enterprise(enterprise_config)
    .bind("0.0.0.0:9090")
    .config(enable_durability=False)
    .build()
)

assert engine2.enterprise_config is enterprise_config
assert engine2.enterprise_config.rate_limit_rpm == 500  # Only a stored value
assert [m.name for m in engine2.nexus.middleware] == [
    "CORSMiddleware",
    "SecurityHeadersMiddleware",
    "CSRFMiddleware",
]

# ── 12. NexusEngine registration ──────────────────────────────────
# NexusEngine delegates register() and start() to the underlying
# Nexus instance. Register workflows on the engine directly.

from kailash import WorkflowBuilder

wb = WorkflowBuilder()
wb.add_node(
    "PythonCodeNode",
    "double",
    {
        "code": "output = n * 2",
        "inputs": {"n": "int"},
        "output_type": "int",
    },
)

engine.register("double", wb.build(name="double"))

# The workflow is registered on the underlying Nexus instance
assert "double" in engine.nexus._workflows

# ── 13. Zero-config NexusEngine ────────────────────────────────────
# The simplest NexusEngine: no preset, default bind address.

simple = NexusEngine.builder().config(enable_durability=False).build()
assert isinstance(simple, NexusEngine)
assert simple.bind_addr == "0.0.0.0:3000"  # Default port 3000
assert simple.enterprise_config is None  # No enterprise features

# ── 14. Key concepts ──────────────────────────────────────────────
# - PRESETS: dict of 5 named presets (none, lightweight, standard, saas, enterprise)
# - get_preset(name) -> PresetConfig (raises ValueError for unknowns)
# - NexusConfig: all settings factories need (CORS, JWT, rate limit, etc.)
# - Nexus(preset="lightweight"): one-line middleware stack
# - apply_preset(app, name, config): manual preset application
# - NexusEngine.builder(): fluent builder with .preset(), .bind(), .build()
# - Preset enum: NONE, SAAS, ENTERPRISE (cross-SDK parity)
# - EnterpriseMiddlewareConfig: CORS origins and metrics for the builder
# - NexusAuthPlugin: the login check and rate limit that no preset adds
# - NOTE: We don't call start() because it blocks

print("PASS: 02-nexus/06_presets")
