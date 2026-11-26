"""Run one of the example agents once from the command line.

    python examples/run.py python_coder "Plot nothing; just print the first 10 primes."

Needs KOSA8_API_KEY, and a model: Gemini by default (GOOGLE_API_KEY), or set
ADK_MODEL, e.g. ADK_MODEL=anthropic/claude-haiku-4-5 with ANTHROPIC_API_KEY.
"""

import asyncio
import importlib
import os
import sys

from google.adk.runners import InMemoryRunner
from google.genai import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


async def main(example: str, prompt: str) -> None:
    module = importlib.import_module(f'{example}.agent')
    runner = InMemoryRunner(agent=module.root_agent, app_name=example)
    session = await runner.session_service.create_session(app_name=example, user_id='me')
    message = types.Content(role='user', parts=[types.Part(text=prompt)])
    try:
        async for event in runner.run_async(user_id='me', session_id=session.id, new_message=message):
            for part in (event.content.parts if event.content else None) or []:
                if part.executable_code:
                    print(f'--- code\n{part.executable_code.code}')
                elif part.code_execution_result:
                    print(f'--- output\n{part.code_execution_result.output}')
                elif part.function_call:
                    print(f'--- tool call {part.function_call.name}({part.function_call.args})')
                elif part.function_response:
                    print(f'--- tool result {part.function_response.name}: {str(part.function_response.response)[:300]}')
                elif part.text and not part.thought:
                    print(f'--- {event.author}\n{part.text}')
        keys = await runner.artifact_service.list_artifact_keys(app_name=example, user_id='me', session_id=session.id)
        if keys:
            print('--- artifacts:', ', '.join(keys))
    finally:
        await runner.close()
        executor = getattr(module, 'code_executor', None)
        if executor is not None:
            executor.close()  # delete the sandboxes it made


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python examples/run.py <python_coder|egress_locked|mcp_tools> "<prompt>"')
    asyncio.run(main(sys.argv[1], sys.argv[2]))
