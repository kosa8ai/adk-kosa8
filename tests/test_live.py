"""The live tier: Kosa8CodeExecutor and kosa8_mcp_toolset against kosa8 Cloud.

Skipped unless KOSA8_API_KEY is set. Every sandbox is labelled with this run's
id and has a 15-minute lifetime as a backstop; the last test checks that none
of this run's sandboxes are left running.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import kosa8
import pytest
from google.adk.agents import LlmAgent
from google.adk.code_executors.code_execution_utils import CodeExecutionInput, File
from google.adk.runners import InMemoryRunner
from google.genai import types

from adk_kosa8 import SANDBOX_TOOLS, TIMEOUT_EXIT_CODE, Kosa8CodeExecutor, kosa8_mcp_toolset

from .conftest import ScriptedLlm, ctx

pytestmark = pytest.mark.kosa8_live

RUN = uuid.uuid4().hex[:10]
TTL_S = 900


@pytest.fixture(scope='module')
def cloud() -> kosa8.Kosa8Cloud:
    return kosa8.Kosa8Cloud()


@pytest.fixture
def make(cloud: kosa8.Kosa8Cloud) -> Iterator[type[Kosa8CodeExecutor]]:
    made: list[Kosa8CodeExecutor] = []

    def factory(**kw: object) -> Kosa8CodeExecutor:
        ex = Kosa8CodeExecutor(client=cloud, ttl_s=TTL_S, labels={'adk_kosa8_test': RUN}, **kw)  # type: ignore[arg-type]
        made.append(ex)
        return ex

    yield factory  # type: ignore[misc]
    for ex in made:
        ex.close()


def run(ex: Kosa8CodeExecutor, code: str, session: str = 'live-1', **kw: object):  # type: ignore[no-untyped-def]
    return ex.execute_code(ctx(session), CodeExecutionInput(code=code, **kw))  # type: ignore[arg-type]


def test_create_run_and_delete(make, cloud: kosa8.Kosa8Cloud) -> None:  # type: ignore[no-untyped-def]
    ex = make()
    r = run(ex, 'import platform, os\nprint("hello from", platform.system(), os.getcwd())')
    assert r.exit_code == 0, r.stderr
    assert r.stdout.strip() == 'hello from Linux /workspace'
    (sid,) = ex.sandbox_ids.values()
    assert cloud.sandboxes.get(sid).state == 'running'
    ex.close()
    assert ex.sandbox_ids == {}
    with pytest.raises(kosa8.Kosa8NotFoundError):
        cloud.sandboxes.get(sid).exec('true')


def test_files_persist_across_calls(make) -> None:  # type: ignore[no-untyped-def]
    ex = make(region='us-ash1')
    run(ex, 'open("state.txt", "w").write("kept between code blocks")')
    r = run(ex, 'print(open("state.txt").read())')
    assert r.stdout == 'kept between code blocks\n'


def test_error_passthrough(make) -> None:  # type: ignore[no-untyped-def]
    ex = make(sandbox_scope='call')
    r = run(ex, 'print("before")\nraise KeyError("missing")')
    assert r.stdout == 'before\n'
    assert "KeyError: 'missing'" in r.stderr
    assert r.exit_code == 1


def test_timeout(make) -> None:  # type: ignore[no-untyped-def]
    ex = make(timeout_seconds=3, sandbox_scope='call')
    r = run(ex, 'import time\nprint("start", flush=True)\ntime.sleep(60)')
    assert r.exit_code == TIMEOUT_EXIT_CODE
    assert 'timed out after 3 seconds' in r.stderr


def test_input_and_output_files(make) -> None:  # type: ignore[no-untyped-def]
    ex = make()
    code = (
        'import csv, os\n'
        'rows = list(csv.reader(open(os.path.join(os.environ["ADK_INPUT_DIR"], "nums.csv"))))\n'
        'total = sum(int(r[0]) for r in rows)\n'
        'open(os.path.join(os.environ["ADK_OUTPUT_DIR"], "total.txt"), "w").write(str(total))\n'
        'print(total)\n'
    )
    r = run(ex, code, input_files=[File(name='nums.csv', content=b'1\n2\n39\n', mime_type='text/csv')])
    assert r.exit_code == 0, r.stderr
    assert r.stdout == '42\n'
    assert [(f.name, f.content, f.mime_type) for f in r.output_files] == [('total.txt', b'42', 'text/plain')]


def test_stateful_variables(make) -> None:  # type: ignore[no-untyped-def]
    ex = make(stateful=True, timeout_seconds=20)
    r1 = ex.execute_code(ctx('s'), CodeExecutionInput(code='import math\nx = 40', execution_id='s'))
    assert r1.exit_code == 0, r1.stderr
    r2 = ex.execute_code(ctx('s'), CodeExecutionInput(code='x + 2', execution_id='s'))
    assert r2.stdout.strip() == '42'
    r3 = ex.execute_code(ctx('s'), CodeExecutionInput(code='import os\nprint(os.getcwd())\n1/0', execution_id='s'))
    assert r3.stdout.strip() == '/workspace'
    assert 'ZeroDivisionError' in r3.stderr and r3.exit_code == 1
    r4 = ex.execute_code(ctx('s'), CodeExecutionInput(code='import time\ntime.sleep(30)', execution_id='s'))
    assert r4.exit_code == TIMEOUT_EXIT_CODE
    r5 = ex.execute_code(ctx('s'), CodeExecutionInput(code='print(math.floor(x / 4))', execution_id='s'))
    assert r5.stdout == '10\n'  # the context survived the timeout


def test_egress_locked_to_one_host(make) -> None:  # type: ignore[no-untyped-def]
    ex = make(allow_hosts=['pypi.org'], sandbox_scope='call')
    code = (
        'import urllib.request\n'
        'print("pypi.org", urllib.request.urlopen("https://pypi.org/simple/", timeout=15).status)\n'
        'try:\n'
        '    urllib.request.urlopen("https://example.com", timeout=10)\n'
        '    print("example.com reachable")\n'
        'except Exception as e:\n'
        '    print("example.com blocked:", type(e).__name__)\n'
    )
    r = run(ex, code)
    assert r.exit_code == 0, r.stderr
    assert 'pypi.org 200' in r.stdout
    assert 'example.com blocked' in r.stdout


async def test_adk_agent_run_scripted_model(make) -> None:  # type: ignore[no-untyped-def]
    """A whole ADK run on kosa8 Cloud: the (scripted) model's code block runs, and its output file becomes an artifact."""
    code = (
        '```python\nimport os, platform\nprint(platform.machine(), sum(range(10)))\n'
        'open(os.environ["ADK_OUTPUT_DIR"] + "/sum.txt", "w").write("45")\n```'
    )
    model = ScriptedLlm(model='scripted', replies=[code, 'The sum is 45.'], seen=[])
    ex = make()
    agent = LlmAgent(name='coder', model=model, instruction='Write Python.', code_executor=ex)
    runner = InMemoryRunner(agent=agent, app_name='live')
    session = await runner.session_service.create_session(app_name='live', user_id='u')
    msg = types.Content(role='user', parts=[types.Part(text='Add 0..9')])
    events = [e async for e in runner.run_async(user_id='u', session_id=session.id, new_message=msg)]
    results = [p.code_execution_result for e in events for p in (e.content.parts if e.content else []) if p.code_execution_result]
    assert results and '45' in (results[0].output or '')
    art = await runner.artifact_service.load_artifact(app_name='live', user_id='u', session_id=session.id, filename='sum.txt')
    assert art is not None and art.inline_data is not None and art.inline_data.data == b'45'


async def test_mcp_toolset_lists_sandbox_tools() -> None:
    ts = kosa8_mcp_toolset(tool_filter=SANDBOX_TOOLS)
    try:
        tools = {t.name: t for t in await ts.get_tools()}
        assert set(tools) == set(SANDBOX_TOOLS)
        assert 'sandbox_exec' in tools and 'github_repos' not in tools
    finally:
        await ts.close()


def test_no_sandboxes_left(cloud: kosa8.Kosa8Cloud) -> None:
    left = [b.id for b in cloud.sandboxes.iter() if (b.info.get('labels') or {}).get('adk_kosa8_test') == RUN and b.state != 'deleted']
    assert left == []
