# RISK — kailash-mcp 0.2.1 CLI entry point broken on PyPI

**Date**: 2026-04-13
**Source**: Session venv bump verification
**Status**: Reported upstream as [kailash-py#435](https://github.com/terrene-foundation/kailash-py/issues/435)

## The risk

The `kailash-mcp==0.2.1` wheel on PyPI installs a console script `kailash-mcp` whose generated bin file references a module path that does not exist in the installed package:

```python
#!/...venv/bin/python3
from kailash.mcp.platform_server import main  # ← wrong
```

The installed module is `kailash_mcp.platform_server`, and the wheel's own `entry_points.txt` correctly declares `kailash-mcp = kailash_mcp.platform_server:main`. Something in the wheel build or pip/uv generation step translates the underscore-named package into a dot-named path during bin creation.

Running `kailash-mcp --help` fails with:

```
ModuleNotFoundError: No module named 'kailash.mcp.platform_server'
```

Force-reinstall with `--no-cache` does not fix it (the bug is in the wheel, not uv's cache).

## ASCENT impact

- **Zero impact on exercise runtime.** ASCENT code uses `from kailash_mcp import MCPServer` (and `from kaizen_agents import Delegate`) — both importable paths work correctly.
- **Medium impact on instructor demos.** Any instructor following the pattern "run `kailash-mcp serve my_server.py` to start a local MCP server" will hit the ModuleNotFoundError and have to fall back to `.venv/bin/python -c "from kailash_mcp.platform_server import main; main()"`.
- **No impact on tests.** M5/ex_5 (the MCP exercise) only imports `MCPServer` programmatically; it never invokes the CLI.

## Workaround

In M5/ex_5 the "production deployment flow" comment has been updated from the old `python -m kailash.mcp_server serve ...` command to `python modules/ascent05/solutions/ex_5_server.py` — a direct script invocation that does not depend on the broken CLI entry point.

## Fix path

1. Upstream fix in kailash-py lands in the kailash-mcp wheel build
2. New release (0.2.2 or later) publishes to PyPI
3. ASCENT bumps the floor in `pyproject.toml` and runs `uv sync`
4. `kailash-mcp --help` starts working

Tracked at [kailash-py#435](https://github.com/terrene-foundation/kailash-py/issues/435).
