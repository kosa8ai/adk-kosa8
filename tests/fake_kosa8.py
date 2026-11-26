"""A stand-in for the kosa8 Cloud API, for tests. Nothing here talks to the network.

It plugs into ``kosa8.Kosa8Cloud(opener=...)`` and answers the endpoints the
executor uses. Each sandbox is a temporary folder that stands in for its
filesystem: a sandbox path such as ``/workspace/outputs/a.txt`` lives under
that folder. Exec really runs, as a local subprocess, with sandbox paths in
its argv and environment mapped to the folder. The code interpreter
(``POST .../code``) runs cells in-process, one namespace per context, and
answers 409 ``not_persistent`` for a sandbox that is not persistent, as kosa8
Cloud does. Refusals use kosa8 Cloud's body, ``{"error": code, "message": ...}``.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import traceback
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlparse

API_KEY = 'k8c_live_fake'


def _json(status: int, body: Any) -> tuple[int, bytes, dict[str, str]]:
    return status, json.dumps(body).encode(), {'Content-Type': 'application/json'}


def _err(status: int, code: str, message: str) -> tuple[int, bytes, dict[str, str]]:
    return _json(status, {'error': code, 'message': message})


class _CellTimeout(Exception):
    pass


@dataclass
class FakeKosa8:
    sandboxes: dict[str, dict[str, Any]] = field(default_factory=dict)
    roots: dict[str, str] = field(default_factory=dict)
    contexts: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    requests: list[tuple[str, str, Any]] = field(default_factory=list)
    #: Set to answer every create with this refusal, e.g. (402, 'payment_required', '...').
    refuse_create: tuple[int, str, str] | None = None
    #: Results ``POST .../code`` adds to each cell's answer (e.g. a chart).
    extra_results: list[dict[str, Any]] = field(default_factory=list)
    _n: int = 0

    def close(self) -> None:
        for root in self.roots.values():
            shutil.rmtree(root, ignore_errors=True)

    # Helpers for tests --------------------------------------------------------

    def live(self) -> list[str]:
        return [i for i, b in self.sandboxes.items() if b['state'] != 'deleted']

    def host_path(self, sandbox_id: str, path: str) -> str:
        return os.path.join(self.roots[sandbox_id], path.lstrip('/'))

    def kill(self, sandbox_id: str) -> None:
        """Delete a sandbox behind the client's back (as a ttl_s would)."""
        self.sandboxes[sandbox_id]['state'] = 'deleted'

    # The transport ------------------------------------------------------------

    def __call__(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> Any:
        u = urlparse(url)
        query = {k: v[0] for k, v in parse_qs(u.query).items()}
        auth = {k.lower(): v for k, v in headers.items()}.get('authorization')
        if auth != f'Bearer {API_KEY}':
            return _err(401, 'unauthorized', 'bad key')
        parts = [p for p in u.path.split('/') if p]
        is_json = body is not None and 'json' in {k.lower(): v for k, v in headers.items()}.get('content-type', '')
        data = json.loads(body) if is_json and body else None
        self.requests.append((method, u.path, data))
        if parts[:2] != ['v1', 'sandboxes']:
            return _err(404, 'not_found', 'no such route')
        if len(parts) == 2 and method == 'POST':
            return self._create(data or {})
        box = self.sandboxes.get(parts[2]) if len(parts) > 2 else None
        if box is None or box['state'] == 'deleted':
            return _err(404, 'not_found', 'no such sandbox')
        sid = box['id']
        rest = parts[3:]
        if not rest:
            if method == 'GET':
                return _json(200, {'sandbox': box})
            if method == 'DELETE':
                box['state'] = 'deleted'
                return _json(200, {'deleted': sid})
        if rest == ['exec'] and method == 'POST':
            return self._exec(sid, data or {})
        if rest == ['code'] and method == 'POST':
            return self._code(box, data or {})
        if rest == ['files'] and method == 'PUT':
            p = self.host_path(sid, query['path'])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'wb') as f:
                f.write(body or b'')
            return _json(200, {'file': {'path': query['path'], 'size': len(body or b'')}})
        if rest == ['files'] and method == 'GET':
            p = self.host_path(sid, query['path'])
            if not os.path.isfile(p):
                return _err(404, 'not_found', 'no such file')
            with open(p, 'rb') as f:
                return 200, f.read(), {'Content-Type': 'application/octet-stream'}
        if rest == ['files', 'list'] and method == 'GET':
            p = self.host_path(sid, query['path'])
            if not os.path.isdir(p):
                return _err(404, 'not_found', 'no such folder')
            entries = []
            for name in sorted(os.listdir(p)):
                full = os.path.join(p, name)
                entries.append(
                    {
                        'name': name,
                        'path': query['path'].rstrip('/') + '/' + name,
                        'type': 'dir' if os.path.isdir(full) else 'file',
                        'size': os.path.getsize(full),
                    }
                )
            return _json(200, {'files': entries})
        return _err(404, 'not_found', f'no route {method} {u.path}')

    def _create(self, body: dict[str, Any]) -> Any:
        if self.refuse_create:
            status, code, msg = self.refuse_create
            return _err(status, code, msg)
        self._n += 1
        sid = f'sbx_fake{self._n}'
        root = tempfile.mkdtemp(prefix=f'{sid}-')
        os.makedirs(os.path.join(root, 'workspace'))
        self.roots[sid] = root
        box = {
            'id': sid,
            'state': 'running',
            'template': body.get('template', 'base'),
            'persistent': bool(body.get('persistent')),
            'create': body,
            'labels': body.get('labels', {}),
        }
        self.sandboxes[sid] = box
        return _json(200, {'sandbox': box})

    def _map(self, sid: str, s: str) -> str:
        root = self.roots[sid]
        return s.replace('/workspace', os.path.join(root, 'workspace'))

    def _exec(self, sid: str, body: dict[str, Any]) -> Any:
        argv = [self._map(sid, a) for a in body['cmd']]
        env = dict(os.environ)
        env.update(self.sandboxes[sid]['create'].get('env') or {})
        for kv in body.get('env') or []:
            k, _, v = kv.partition('=')
            env[k] = self._map(sid, v)
        timeout = body.get('timeout_s') or 90
        stream = bool(body.get('stream'))
        root = os.path.join(self.roots[sid], 'workspace')

        def text(b: bytes | str | None) -> str:
            if isinstance(b, bytes):
                b = b.decode('utf-8', 'replace')
            return (b or '').replace(root, '/workspace')

        try:
            p = subprocess.run(argv, capture_output=True, env=env, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            msg = f'the command ran longer than its timeout_s of {timeout} s and was stopped'
            if not stream:
                return _err(504, 'exec_timeout', msg)
            frames = [{'stream': 'stdout', 'data': base64.b64encode(text(e.stdout).encode()).decode()}] if e.stdout else []
            frames.append({'done': True, 'error': msg, 'code': 'exec_timeout'})
            return 200, b''.join(json.dumps(f).encode() + b'\n' for f in frames), {'Content-Type': 'application/x-ndjson'}
        out, err = text(p.stdout), text(p.stderr)
        if not stream:
            return _json(200, {'exit': p.returncode, 'stdout': out, 'stderr': err})
        frames = [{'stream': n, 'data': base64.b64encode(v.encode()).decode()} for n, v in (('stdout', out), ('stderr', err)) if v]
        frames.append({'done': True, 'exit': p.returncode})
        return 200, b''.join(json.dumps(f).encode() + b'\n' for f in frames), {'Content-Type': 'application/x-ndjson'}

    def _code(self, box: dict[str, Any], body: dict[str, Any]) -> Any:
        if not box['persistent']:
            return _err(409, 'not_persistent', 'the code interpreter needs a persistent sandbox')
        ctx = body.get('context') or 'default'
        ns = self.contexts.setdefault((box['id'], ctx), {'__name__': '__main__'})
        code = self._map(box['id'], body['code'])
        out, err = io.StringIO(), io.StringIO()
        answer: dict[str, Any] = {'context': ctx, 'results': [], 'stdout': '', 'stderr': ''}
        cwd = os.getcwd()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                if 'TIMEOUT_ME' in code:
                    raise _CellTimeout
                lines = code.rstrip().split('\n')
                try:  # the value of a last expression, as the real kernel answers it
                    last = compile(lines[-1], '<cell>', 'eval')
                    exec(compile('\n'.join(lines[:-1]), '<cell>', 'exec'), ns)
                    value = eval(last, ns)
                    if value is not None:
                        answer['results'].append({'type': 'text', 'data': repr(value)})
                except SyntaxError:
                    exec(compile(code, '<cell>', 'exec'), ns)
        except _CellTimeout:
            answer['error'] = {
                'name': 'TimeoutError',
                'value': 'the cell ran past its time limit and was interrupted',
                'traceback': 'TimeoutError: the cell ran past its time limit and was interrupted\n',
            }
        except Exception as e:
            answer['error'] = {'name': type(e).__name__, 'value': str(e), 'traceback': traceback.format_exc()}
        finally:
            os.chdir(cwd)
        answer['results'] += self.extra_results
        answer['stdout'], answer['stderr'] = out.getvalue(), err.getvalue()
        return _json(200, answer)


PNG = base64.b64encode(b'\x89PNG\r\n\x1a\nfake').decode()
