"""A whole ADK agent run (scripted model) with Kosa8CodeExecutor on the fake kosa8 API."""

from __future__ import annotations

import kosa8
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

from adk_kosa8 import Kosa8CodeExecutor

from .conftest import ScriptedLlm
from .fake_kosa8 import FakeKosa8

CODE = '```python\nimport os\nprint(sum(range(10)))\nopen(os.environ["ADK_OUTPUT_DIR"] + "/sum.txt", "w").write("45")\n```'


async def test_agent_runs_code_in_kosa8(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    model = ScriptedLlm(model='scripted', replies=[CODE, 'The sum is 45.'], seen=[])
    with Kosa8CodeExecutor(client=cloud) as ex:
        agent = LlmAgent(name='coder', model=model, instruction='Write Python.', code_executor=ex)
        runner = InMemoryRunner(agent=agent, app_name='t')
        session = await runner.session_service.create_session(app_name='t', user_id='u')
        msg = types.Content(role='user', parts=[types.Part(text='Add 0..9')])
        events = [e async for e in runner.run_async(user_id='u', session_id=session.id, new_message=msg)]
        results = [p.code_execution_result for e in events for p in (e.content.parts if e.content else []) if p.code_execution_result]
        assert results and '45' in (results[0].output or '')
        artifacts = await runner.artifact_service.list_artifact_keys(app_name='t', user_id='u', session_id=session.id)
        assert 'sum.txt' in artifacts
        assert ex.sandbox_ids.keys() == {session.id}
        # The model saw the execution result on its second turn.
        assert '45' in str(model.seen[-1].contents[-1])
    assert fake.live() == []
