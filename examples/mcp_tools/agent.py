"""An agent with kosa8's sandbox tools from kosa8's remote MCP server.

The model calls the tools itself: run, sandbox_create, sandbox_exec,
file_write, file_read, sandbox_delete and the rest of SANDBOX_TOOLS.

    python examples/run.py mcp_tools "Start a python sandbox, run python3 -c 'print(2**100)' in it, then delete it."
"""

import os

from google.adk.agents import LlmAgent

from adk_kosa8 import SANDBOX_TOOLS, kosa8_mcp_toolset


def _model() -> object:
    """ADK_MODEL, default Gemini. `anthropic/<model>` calls the Anthropic API with ANTHROPIC_API_KEY."""
    name = os.environ.get('ADK_MODEL', 'gemini-flash-latest')
    if name.startswith('anthropic/'):
        from google.adk.models.anthropic_llm import AnthropicLlm

        return AnthropicLlm(model=name.removeprefix('anthropic/'))
    return name


root_agent = LlmAgent(
    name='kosa8_tools',
    model=_model(),
    instruction=('You run code with the kosa8 sandbox tools. Use the python template. Delete every sandbox you create before you answer.'),
    tools=[kosa8_mcp_toolset(tool_filter=SANDBOX_TOOLS)],
)
