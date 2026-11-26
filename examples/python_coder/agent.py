"""An agent that writes Python and runs it in a kosa8 microVM sandbox.

adk web examples          # pick python_coder
python examples/run.py python_coder "What is the 30th Fibonacci number? Compute it."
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


# One sandbox per ADK session, deleted on close() or after an hour (ttl_s).
code_executor = Kosa8CodeExecutor(
    size='1x2',
    timeout_seconds=120,
)

root_agent = LlmAgent(
    name='python_coder',
    model=_model(),
    instruction=(
        'You solve problems by writing Python. Put code in a ```python block; it runs in a '
        'sandbox and you see its output. Files you save under $ADK_OUTPUT_DIR '
        '(/workspace/outputs) come back as artifacts. Answer from the output, not from memory.'
    ),
    code_executor=code_executor,
)
