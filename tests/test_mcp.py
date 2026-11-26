"""kosa8_mcp_toolset: key resolution and the toolset it builds (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset

from adk_kosa8 import DEFAULT_MCP_URL, SANDBOX_TOOLS, kosa8_mcp_toolset, resolve_api_key


def params(ts: McpToolset) -> StreamableHTTPConnectionParams:
    p = ts._connection_params
    assert isinstance(p, StreamableHTTPConnectionParams)
    return p


def test_toolset_uses_bearer_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('KOSA8_CLOUD_URL', raising=False)
    ts = kosa8_mcp_toolset('k8c_live_abc', tool_filter=SANDBOX_TOOLS)
    p = params(ts)
    assert p.url == DEFAULT_MCP_URL == 'https://api.kosa8.com/mcp'
    assert p.headers == {'Authorization': 'Bearer k8c_live_abc'}
    assert ts.tool_filter == list(SANDBOX_TOOLS)


def test_key_from_env_and_url_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('KOSA8_API_KEY', 'k8c_live_env')
    monkeypatch.setenv('KOSA8_CLOUD_URL', 'https://api.example.test/')
    p = params(kosa8_mcp_toolset(tool_name_prefix='kosa8'))
    assert p.headers == {'Authorization': 'Bearer k8c_live_env'}
    assert p.url == 'https://api.example.test/mcp'


def test_key_from_saved_login(tmp_path: Path) -> None:
    (tmp_path / '.kosa8').mkdir()
    (tmp_path / '.kosa8' / 'cloud.json').write_text(json.dumps({'key': 'k8c_live_saved'}))
    assert resolve_api_key(env={'HOME': str(tmp_path)}) == 'k8c_live_saved'


def test_missing_or_bad_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='no kosa8 Cloud API key'):
        resolve_api_key(env={'HOME': str(tmp_path)})
    with pytest.raises(ValueError, match='starts with k8c_live_'):
        resolve_api_key('sk-not-kosa8')
