# Red Team Round 4 — Security Audit — 2026-04-13

## Summary

CRITICAL: 0 / HIGH: 0 / MEDIUM: 1 / LOW: 1 / INFO: 1

## Findings

### MEDIUM | ascent07/solutions/ex_7.py:191, ex_8.py:107; ascent08/solutions/ex_7.py:175, ex_8.py:184; ascent09/solutions/ex_6.py:714 | Predictable temp-file SQLite paths

Each retrofit builds a SQLite DB at a fixed name in the global temp dir, e.g.
`os.path.join(tempfile.gettempdir(), "ascent07_capstone.db")` and then `os.remove`s any pre-existing file before opening. On a multi-user host (`/tmp` is world-writable, sticky-bit) this is a TOCTOU / symlink race surface: an attacker could pre-create the path or symlink it elsewhere, and the unlink + create runs with the student's permissions. The `*-shm` / `*-wal` / `*-journal` cleanup in ascent08 widens the surface (5 fixed names per exercise).
**Mitigation:** Use `tempfile.mkdtemp(prefix="ascent07_")` and place the DB inside the per-run directory, or `tempfile.NamedTemporaryFile(suffix=".db", delete=False)`. Education-only context, single-user laptops dominate the audience — hence MEDIUM, not HIGH.

### LOW | ascent05/solutions/ex_5.py:35-38 | Env-gated SystemExit pattern

`if not model or not os.environ.get("OPENAI_API_KEY"): print(...); raise SystemExit(0)` exits with code 0 on missing credentials. Not a security bug per se, but it masks a misconfiguration as success in CI/notebook validation. Consider exiting non-zero or `pytest.skip()`.
**Mitigation:** `raise SystemExit(1)` or guard with `pytest.skip` when invoked under pytest.

### INFO | ascent09/solutions/ex_6.py:43 | LLM model env-var pattern is correct but unused

`llm_model = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))` is bound at module top but the variable is never referenced in the rest of the file. No security impact (it correctly avoids hardcoding) — flag as dead code for `/codify`.

## Clean checks

1. **Hardcoded credentials** — `rg "api_key\s*=\s*[\"']|password\s*=\s*[\"']|secret\s*=\s*[\"']|token\s*=\s*[\"']"` over the six retrofit dirs → 0 matches.
2. **API key literals** — `rg "sk-[a-zA-Z0-9]{20}|ANTHROPIC_API_KEY\s*=\s*[\"'][^\"']+[\"']|OPENAI_API_KEY\s*=\s*[\"'][^\"']+[\"']"` over entire ascent tree → 0 matches.
3. **Hardcoded model names** — `rg "gpt-[34]|claude-3|claude-4|gemini-|mistral-|deepseek-"` over solutions dirs → 0 matches. (Quiz files contain `gpt-4o` only inside intentionally-broken example code that the question text labels `# Bug 1: hardcoded model name` — pedagogical, not a leak.)
4. **Raw SQL f-string injection** — `rg "execute\(f[\"']|execute\([\"'].*\{|fetchall\(f[\"']"` over solutions → 0 matches. All DB writes go through `ConnectionManager`, `DataFlow`, or `ModelRegistry` engines.
5. **Bare except** — `rg "except:\s*pass|except\s+Exception:\s*pass"` over solutions → 0 matches. The retrofits use typed `except Exception as exc:` with print-and-continue or re-raise; not silent swallowing.
6. **eval/exec/shell=True** — `rg "eval\(|exec\(|shell\s*=\s*True"` over solutions → only `model.eval()` calls in ascent04/ex_7.py:268,298 (sklearn/torch model API, NOT Python builtin `eval`).
7. **Dynamic identifier injection in DDL** — `rg "f[\"'].*\{model_name\}|f[\"'].*\{table"` over solutions → 0 matches. `model_name` flows into engine kwargs, never into raw DDL strings.
8. **kailash_mcp import** — `from kailash_mcp import MCPServer; server = MCPServer(name="kailash-ml-tools")`. Server name is a static literal, no URL/transport config accepted at construction. Tool decorators (`@server.tool()`) wrap async functions whose inputs are typed (`dataset: str`, `column: str`) and dispatched via `if dataset == "credit"` allowlist — no shell, no eval, no SQL. Clean.
9. **Quiz code blocks** — quiz_ascent04.py:280-294 (4.6.2) shows a DriftMonitor setup using `ConnectionManager('sqlite:///ascent04_drift.db')`. No credentials, no bare except, no eval. The intentional bug is the missing `feature_columns=` kwarg — pedagogically sound and not an insecure-pattern teaching example. quiz_ascent05.py:30 contains `model='gpt-4o'` inside the broken example, explicitly labeled `# Bug 1: hardcoded model name` — this is the _anti-pattern_ the question teaches against, not advocacy. Clean.
10. **DriftMonitor API rename** — ascent04/ex_6.py:80, ascent10/ex_2.py, ex_4.py: all call `set_reference_data(model_name=..., reference_data=..., feature_columns=...)` with keyword arguments. `model_name` value is a static string literal in every case; values are never user-controlled. Clean.

## Notes

- Report-only run; no source modifications made.
- Production-readiness check PR7 (SQLite file permissions 0o600 + WAL/SHM) is technically applicable to the temp-file finding above but is out-of-scope for educational solution scripts on a single-user laptop. Calling out for `/codify` consideration only.
