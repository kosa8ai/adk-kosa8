"""Kosa8CodeExecutor on its own, without a model: what ADK does with each code block.

KOSA8_API_KEY=k8c_live_... python examples/executor_only.py
"""

from types import SimpleNamespace

from google.adk.code_executors.code_execution_utils import CodeExecutionInput

from adk_kosa8 import Kosa8CodeExecutor

# The executor reads only the session id from ADK's InvocationContext.
ctx = SimpleNamespace(session=SimpleNamespace(id='demo-session'))

with Kosa8CodeExecutor(stateful=True, timeout_seconds=30) as executor:
    for code in ['import statistics\ndata = [3, 1, 4, 1, 5, 9, 2, 6]', 'statistics.mean(data)', '1 / 0']:
        result = executor.execute_code(ctx, CodeExecutionInput(code=code, execution_id='demo-session'))
        print(f'>>> {code!r}\nexit={result.exit_code} stdout={result.stdout!r} stderr={result.stderr[-60:]!r}')
# Leaving the block deleted the sandbox.
