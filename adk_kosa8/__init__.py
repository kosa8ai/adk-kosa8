"""kosa8 for Google's Agent Development Kit (ADK).

* :class:`Kosa8CodeExecutor` runs the code an ADK agent writes in a kosa8
  Cloud microVM sandbox.
* :func:`kosa8_mcp_toolset` gives an agent kosa8's sandbox tools through
  kosa8's remote MCP server.
"""

from ._executor import DEFAULT_TEMPLATE, TIMEOUT_EXIT_CODE, Kosa8CodeExecutor, SandboxScope
from ._mcp import DEFAULT_MCP_URL, SANDBOX_TOOLS, kosa8_mcp_toolset, resolve_api_key

__version__ = '0.1.2'

__all__ = [
    'DEFAULT_MCP_URL',
    'DEFAULT_TEMPLATE',
    'SANDBOX_TOOLS',
    'TIMEOUT_EXIT_CODE',
    'Kosa8CodeExecutor',
    'SandboxScope',
    '__version__',
    'kosa8_mcp_toolset',
    'resolve_api_key',
]
