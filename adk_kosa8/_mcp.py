"""kosa8's remote MCP server as an ADK toolset."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset

__all__ = ['DEFAULT_MCP_URL', 'SANDBOX_TOOLS', 'kosa8_mcp_toolset', 'resolve_api_key']

DEFAULT_MCP_URL = 'https://api.kosa8.com/mcp'
KEY_PREFIXES = ('k8c_live_', 'k8c_tok_')

#: The kosa8 MCP tools that start, use and delete sandboxes (no GitHub, previews,
#: snapshots or usage). Pass as ``tool_filter=SANDBOX_TOOLS``.
SANDBOX_TOOLS: tuple[str, ...] = (
    'run',
    'templates_list',
    'sandbox_create',
    'sandbox_get',
    'sandbox_list',
    'sandbox_exec',
    'sandbox_exec_status',
    'file_read',
    'file_write',
    'file_list',
    'sandbox_delete',
)


def _saved_login(env: Mapping[str, str]) -> tuple[str, str]:
    """The key and API address `kosa8 login` keeps in ``~/.kosa8/cloud.json``."""
    home = env.get('HOME') or env.get('USERPROFILE') or os.path.expanduser('~')
    try:
        with open(os.path.join(home, '.kosa8', 'cloud.json'), encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return '', ''
    if not isinstance(data, dict):
        return '', ''
    key = data.get('key') or data.get('api_key') or ''
    url = data.get('api_url') or ''
    return (key.strip() if isinstance(key, str) else ''), (url.strip() if isinstance(url, str) else '')


def resolve_api_key(api_key: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """``api_key``, else ``KOSA8_API_KEY``, else the key ``kosa8 login`` saved."""
    env = os.environ if env is None else env
    key = (api_key if api_key is not None else env.get('KOSA8_API_KEY', '')).strip()
    if not key and api_key is None:
        key = _saved_login(env)[0]
    if not key:
        raise ValueError('no kosa8 Cloud API key: pass api_key=..., set KOSA8_API_KEY or run `kosa8 login` (keys: https://app.kosa8.com)')
    if not key.startswith(KEY_PREFIXES):
        raise ValueError('a kosa8 Cloud API key starts with k8c_live_ (a capability token with k8c_tok_)')
    return key


def _mcp_url(url: str | None, env: Mapping[str, str]) -> str:
    if url:
        return url
    base = env.get('KOSA8_CLOUD_URL', '').strip()
    return base.rstrip('/') + '/mcp' if base else DEFAULT_MCP_URL


def kosa8_mcp_toolset(
    api_key: str | None = None,
    *,
    tool_filter: Any = None,
    url: str | None = None,
    tool_name_prefix: str | None = None,
    timeout: float = 30.0,
    sse_read_timeout: float = 300.0,
    **kwargs: Any,
) -> McpToolset:
    """kosa8's MCP server (``https://api.kosa8.com/mcp``) as an ADK ``McpToolset``.

    The agent gets kosa8's sandbox tools (``run``, ``sandbox_create``,
    ``sandbox_exec``, ``file_read``, ``file_write``, ``sandbox_delete`` and the
    rest), over Streamable HTTP with the API key as a Bearer token.

    Args:
      api_key: A kosa8 Cloud API key. Default: ``KOSA8_API_KEY``, then the key
        ``kosa8 login`` saved.
      tool_filter: The tool names to offer (a list, or ADK's predicate), e.g.
        :data:`SANDBOX_TOOLS`. Default: every tool the server lists.
      url: The MCP endpoint. Default: ``KOSA8_CLOUD_URL`` + ``/mcp``, or
        ``https://api.kosa8.com/mcp``.
      tool_name_prefix: Prefix for the tool names (e.g. ``"kosa8"``).
      timeout: Seconds to wait for the connection.
      sse_read_timeout: Seconds to wait for one tool's answer.
      **kwargs: Passed to ``McpToolset`` (``require_confirmation``, ...).
    """
    try:
        from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
        from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ImportError('kosa8_mcp_toolset needs ADK with MCP support: pip install "google-adk[mcp]"') from e

    key = resolve_api_key(api_key)
    params = StreamableHTTPConnectionParams(
        url=_mcp_url(url, os.environ),
        headers={'Authorization': f'Bearer {key}'},
        timeout=timeout,
        sse_read_timeout=sse_read_timeout,
    )
    if isinstance(tool_filter, tuple):
        tool_filter = list(tool_filter)
    return McpToolset(connection_params=params, tool_filter=tool_filter, tool_name_prefix=tool_name_prefix, **kwargs)
