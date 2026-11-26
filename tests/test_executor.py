"""Kosa8CodeExecutor against the fake kosa8 API."""

from __future__ import annotations

import base64
import copy
import pickle
import threading

import kosa8
import pytest
from google.adk.code_executors.code_execution_utils import CodeExecutionInput, File
from pydantic import ValidationError

from adk_kosa8 import TIMEOUT_EXIT_CODE, Kosa8CodeExecutor

from .conftest import ctx
from .fake_kosa8 import PNG, FakeKosa8


def run(ex: Kosa8CodeExecutor, code: str, session: str = 'sess-1', **kw):  # type: ignore[no-untyped-def]
    return ex.execute_code(ctx(session), CodeExecutionInput(code=code, **kw))


def test_runs_code_and_returns_output(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud) as ex:
        r = run(ex, 'import os, sys\nprint("hello", 6 * 7)\nprint("warn", file=sys.stderr)\nprint(os.getcwd())')
    assert r.stdout.splitlines()[0] == 'hello 42'
    assert r.stdout.splitlines()[1].endswith('/workspace')
    assert r.stderr == 'warn\n'
    assert r.exit_code == 0
    assert fake.live() == []


def test_create_settings(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(
        client=cloud, size='2x4', region='us-ash1', allow_hosts=['pypi.org'], ttl_s=600, env={'A': '1'}, labels={'team': 'x'}
    ) as ex:
        run(ex, 'print(1)')
        (box,) = fake.sandboxes.values()
    body = box['create']
    assert body['template'] == 'python'
    assert body['size'] == '2x4'
    assert body['region'] == 'us-ash1'
    assert body['egress'] == {'allow': ['pypi.org']}
    assert body['ttl_s'] == 600 and body['on_timeout'] == 'delete'
    assert body['env'] == {'A': '1'}
    assert body['labels'] == {'integration': 'adk-kosa8', 'team': 'x'}
    assert 'persistent' not in body


def test_no_network_and_full_policy(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud, allow_hosts=[]) as ex:
        run(ex, 'print(1)')
    with Kosa8CodeExecutor(client=cloud, egress={'presets': ['pypi'], 'deny': ['x.com']}, ttl_s=None) as ex:
        run(ex, 'print(1)')
    a, b = (s['create'] for s in fake.sandboxes.values())
    assert a['egress'] == {'internet': False}
    assert b['egress'] == {'presets': ['pypi'], 'deny': ['x.com']}
    assert 'ttl_s' not in b


def test_error_passthrough(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud) as ex:
        r = run(ex, 'print("before")\nraise ValueError("boom")')
    assert r.stdout == 'before\n'
    assert 'ValueError: boom' in r.stderr and 'Traceback' in r.stderr
    assert r.exit_code == 1


def test_exit_code(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud) as ex:
        assert run(ex, 'import sys; sys.exit(3)').exit_code == 3


def test_timeout(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud, timeout_seconds=1) as ex:
        r = run(ex, 'import time; time.sleep(30)')
    assert r.exit_code == TIMEOUT_EXIT_CODE
    assert 'timed out after 1 seconds' in r.stderr
    exec_req = [d for m, p, d in fake.requests if p.endswith('/exec') and d and 'cell-' in ' '.join(d['cmd'])]
    assert exec_req[0]['timeout_s'] == 1


def test_session_scope_reuses_sandbox_and_files(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud) as ex:
        run(ex, 'open("note.txt", "w").write("kept")')
        r = run(ex, 'print(open("note.txt").read())')
        assert r.stdout == 'kept\n'
        run(ex, 'print(1)', session='sess-2')
        assert set(ex.sandbox_ids) == {'sess-1', 'sess-2'}
        assert len(fake.live()) == 2
        ex.close_session('sess-1')
        assert len(fake.live()) == 1
    assert fake.live() == []


def test_executor_scope(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud, sandbox_scope='executor') as ex:
        run(ex, 'print(1)', session='a')
        run(ex, 'print(1)', session='b')
        assert len(fake.sandboxes) == 1


def test_call_scope_deletes_each_sandbox(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    ex = Kosa8CodeExecutor(client=cloud, sandbox_scope='call')
    run(ex, 'print(1)')
    run(ex, 'print(2)')
    assert len(fake.sandboxes) == 2
    assert fake.live() == []


def test_input_and_output_files(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    code = (
        'import os\n'
        'data = open(os.path.join(os.environ["ADK_INPUT_DIR"], "in.csv")).read()\n'
        'out = os.environ["ADK_OUTPUT_DIR"]\n'
        'open(out + "/result.txt", "w").write(data.upper())\n'
        'os.makedirs(out + "/plots")\n'
        'open(out + "/plots/p.png", "wb").write(b"\\x89PNG")\n'
    )
    files = [File(name='in.csv', content=base64.b64encode(b'a,b').decode(), mime_type='text/csv')]
    with Kosa8CodeExecutor(client=cloud) as ex:
        r = run(ex, code, input_files=files)
        assert r.stderr == ''
        got = {f.name: (f.content, f.mime_type) for f in r.output_files}
        assert got == {'result.txt': (b'A,B', 'text/plain'), 'plots/p.png': (b'\x89PNG', 'image/png')}
        # Outputs are cleared before the next block.
        assert run(ex, 'print(1)').output_files == []


def test_bad_input_names(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud) as ex:
        with pytest.raises(ValueError, match='duplicate'):
            run(ex, 'print(1)', input_files=[File(name='a', content=b'1'), File(name='x/a', content=b'2')])


def test_stateful_keeps_variables(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    fake.extra_results = []
    with Kosa8CodeExecutor(client=cloud, stateful=True) as ex:
        r1 = ex.execute_code(ctx(), CodeExecutionInput(code='x = 41\nprint("set")', execution_id='sess-1'))
        r2 = ex.execute_code(ctx(), CodeExecutionInput(code='x + 1', execution_id='sess-1'))
        r3 = ex.execute_code(ctx(), CodeExecutionInput(code='x', execution_id='other'))
        (box,) = fake.sandboxes.values()
    assert box['create']['persistent'] is True
    assert r1.stdout == 'set\n' and r1.exit_code == 0
    assert r2.stdout == '42'
    assert 'NameError' in r3.stderr and r3.exit_code == 1  # another execution id is another context
    assert fake.live() == []


def test_stateful_timeout_and_figures(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    fake.extra_results = [{'type': 'image/png', 'data': PNG, 'name': 'figure-1.png'}]
    with Kosa8CodeExecutor(client=cloud, stateful=True, timeout_seconds=5) as ex:
        r = run(ex, 'print("plot")')
        assert [(f.name, f.mime_type) for f in r.output_files] == [('figure-1.png', 'image/png')]
        assert r.output_files[0].content == base64.b64decode(PNG)
        t = run(ex, 'TIMEOUT_ME = 1')
    assert t.exit_code == TIMEOUT_EXIT_CODE and 'timed out after 5 seconds' in t.stderr
    code_reqs = [d for m, p, d in fake.requests if p.endswith('/code')]
    assert code_reqs[-1]['timeout_s'] == 5


def test_sandbox_gone_is_replaced(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud) as ex:
        run(ex, 'print(1)')
        first = ex.sandbox_ids['sess-1']
        fake.kill(first)
        r = run(ex, 'print(2)')
        assert r.stdout == '2\n'
        assert ex.sandbox_ids['sess-1'] != first
    assert fake.live() == []


def test_platform_errors_raise(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    fake.refuse_create = (402, 'payment_required', 'add a card')
    ex = Kosa8CodeExecutor(client=cloud)
    with pytest.raises(kosa8.Kosa8PaymentRequiredError, match='add a card'):
        run(ex, 'print(1)')


def test_bad_key_raises(fake: FakeKosa8) -> None:
    bad = kosa8.Kosa8Cloud('k8c_live_wrong', base_url='https://api.kosa8.test', opener=fake, retry=kosa8.RetryPolicy(attempts=1))
    with pytest.raises(kosa8.Kosa8AuthError):
        run(Kosa8CodeExecutor(client=bad), 'print(1)')


def test_parallel_sessions(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    out: dict[str, str] = {}
    with Kosa8CodeExecutor(client=cloud) as ex:

        def go(s: str) -> None:
            out[s] = run(ex, f'print("{s}")', session=s).stdout

        threads = [threading.Thread(target=go, args=(f's{i}',)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert out == {f's{i}': f's{i}\n' for i in range(4)}
    assert fake.live() == []


@pytest.mark.parametrize(
    'kw',
    [
        {'stateful': True, 'sandbox_scope': 'call'},
        {'stateful': True, 'timeout_seconds': 81},
        {'egress': {}, 'allow_hosts': []},
        {'optimize_data_file': True},
        {'input_dir': '/workspace/x', 'output_dir': '/workspace/x/y'},
        {'working_dir': 'relative'},
        {'timeout_seconds': 0},
    ],
)
def test_invalid_settings(kw: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Kosa8CodeExecutor(**kw)  # type: ignore[arg-type]


def test_copy_and_pickle_hold_no_sandboxes(fake: FakeKosa8, cloud: kosa8.Kosa8Cloud) -> None:
    with Kosa8CodeExecutor(client=cloud, size='1x2', api_key='k8c_live_secret') as ex:
        run(ex, 'print(1)')
        twin = copy.deepcopy(ex)
        assert twin.size == '1x2' and twin.sandbox_ids == {}
        assert 'secret' not in repr(ex)
        thawed = pickle.loads(pickle.dumps(Kosa8CodeExecutor(size='1x2')))
        assert thawed.size == '1x2' and thawed.sandbox_ids == {}


def test_default_timeouts() -> None:
    assert Kosa8CodeExecutor().effective_timeout == 300
    assert Kosa8CodeExecutor(stateful=True).effective_timeout == 80
