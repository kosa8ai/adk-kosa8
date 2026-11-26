"""An agent whose sandbox can reach one host only: pypi.org.

kosa8 enforces the policy on the host, outside the sandbox's VM, so code in the
sandbox cannot change it. A request to any other host fails at DNS.

    python examples/run.py egress_locked "Fetch https://pypi.org/simple/ and https://example.com and report the status of each."
"""

import os

from google.adk.agents import LlmAgent

from adk_kosa8 import Kosa8CodeExecutor


def _model() -> object:
    """ADK_MODEL, default Gemini. `anthropic/<model>` calls the Anthropic API with ANTHROPIC_API_KEY."""
    name = os.environ.get('ADK_MODEL', 'gemini-flash-latest')
    if name.startswith('anthropic/'):
        from google.adk.models.anthropic_llm import AnthropicLlm

        return AnthropicLlm(model=name.removeprefix('anthropic/'))
    return name


code_executor = Kosa8CodeExecutor(
    allow_hosts=['pypi.org'],  # [] would mean no network at all
    sandbox_scope='call',  # a fresh sandbox for every code block
)

root_agent = LlmAgent(
    name='egress_locked',
    model=_model(),
    instruction=(
        'Write Python in a ```python block to do what is asked; it runs in a sandbox whose network '
        'reaches only pypi.org. Use urllib.request with a 10 second timeout, catch exceptions, and '
        'print the outcome of each request. Then report exactly what the output says.'
    ),
    code_executor=code_executor,
)
