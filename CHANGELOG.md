# Changelog

## 0.1.2 - 2026-12-09

- README: kosa8 Cloud needs a paid plan; the README links the pricing page and no longer mentions a free Starter plan or an allowance. No code changes.

## 0.1.1 - 2026-12-09

- README: install from PyPI, Zero Trust tagline and current pricing (Starter free, no card). No code changes.

## 0.1.0

- First release. `Kosa8CodeExecutor` (ADK `BaseCodeExecutor`): one sandbox per ADK session, per executor or per code block; template, size, region, egress allow-list, timeout, lifetime, env and labels; stdout, stderr, exit code and output files as ADK artifacts; input files; a timeout gives exit code 124; `stateful=True` keeps Python variables through kosa8's code interpreter; a deleted sandbox is replaced once; `close()` deletes every sandbox the executor made.
- `kosa8_mcp_toolset()`: kosa8's remote MCP server (`https://api.kosa8.com/mcp`) as an ADK `McpToolset`, with `SANDBOX_TOOLS` for the sandbox tools only.
- Examples (`python_coder`, `egress_locked`, `mcp_tools`, `executor_only.py`), unit tests against a fake kosa8 API, and a live tier against kosa8 Cloud.
