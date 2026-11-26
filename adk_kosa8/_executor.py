"""`Kosa8CodeExecutor`: ADK code execution in kosa8 Cloud microVM sandboxes."""

from __future__ import annotations

import base64
import binascii
import copy
import dataclasses
import hashlib
import logging
import mimetypes
import posixpath
import threading
import uuid
import weakref
from typing import TYPE_CHECKING, Any, Literal

import kosa8
from google.adk.code_executors.base_code_executor import BaseCodeExecutor
from google.adk.code_executors.code_execution_utils import CodeExecutionInput, CodeExecutionResult, File
from kosa8.errors import Kosa8ExecTimeoutError, Kosa8NotFoundError
from pydantic import ConfigDict, Field, PrivateAttr, model_validator
from typing_extensions import override

if TYPE_CHECKING:
    from google.adk.agents.invocation_context import InvocationContext

logger = logging.getLogger('adk_kosa8')

__all__ = ['DEFAULT_TEMPLATE', 'Kosa8CodeExecutor', 'SandboxScope']

SandboxScope = Literal['session', 'executor', 'call']

DEFAULT_TEMPLATE = 'python'
#: Exit code reported when the code ran past its timeout (as `timeout(1)` and ADK's ContainerCodeExecutor do).
TIMEOUT_EXIT_CODE = 124
#: The longest cell the kosa8 code interpreter (stateful mode) takes.
MAX_STATEFUL_TIMEOUT_S = 80
DEFAULT_TIMEOUT_S = 300
#: Output files: at most this many, and this many bytes in all, are returned per execution.
MAX_OUTPUT_FILES = 100
MAX_OUTPUT_BYTES = 32 * 1024 * 1024

_EXIT_CODE_FIELD = 'exit_code' in {f.name for f in dataclasses.fields(CodeExecutionResult)}
_EXECUTOR_KEY = '__executor__'


def _result(stdout: str, stderr: str, files: list[File], exit_code: int | None) -> CodeExecutionResult:
    # `exit_code` arrived in later google-adk 2.x releases; older ones lack the field.
    if _EXIT_CODE_FIELD:
        return CodeExecutionResult(stdout=stdout, stderr=stderr, output_files=files, exit_code=exit_code)
    return CodeExecutionResult(stdout=stdout, stderr=stderr, output_files=files)  # pragma: no cover


def _timed_out(timeout_s: int) -> str:
    return f'Code execution timed out after {timeout_s} seconds.'


def _join(a: str, b: str) -> str:
    if not a:
        return b
    return a if not b else (a if a.endswith('\n') else a + '\n') + b


def _input_bytes(f: File) -> bytes:
    if isinstance(f.content, bytes):
        return f.content
    try:
        return base64.b64decode(f.content, validate=True)
    except (binascii.Error, ValueError):
        return f.content.encode('utf-8')


def _mime(name: str) -> str:
    return mimetypes.guess_type(name)[0] or 'application/octet-stream'


class _Box:
    """One sandbox the executor holds, with the lock that serializes its executions."""

    def __init__(self, sandbox: Any) -> None:
        self.sandbox = sandbox
        self.lock = threading.Lock()
        self.contexts: set[str] = set()


class _State:
    """Everything an executor holds at runtime; shared with its finalizer, so no reference to the executor."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cloud: Any = None
        self.boxes: dict[str, _Box] = {}


def _delete_all(state: _State) -> list[str]:
    with state.lock:
        boxes = list(state.boxes.values())
        state.boxes.clear()
    failed = []
    for box in boxes:
        try:
            box.sandbox.delete()
        except Kosa8NotFoundError:
            pass
        except Exception as e:
            failed.append(box.sandbox.id)
            logger.warning('could not delete kosa8 sandbox %s: %s', box.sandbox.id, e)
    return failed


class Kosa8CodeExecutor(BaseCodeExecutor):
    """Runs the code an ADK agent writes in a kosa8 Cloud microVM sandbox.

    Each sandbox is its own microVM, so the code never runs on the machine that
    runs the agent. By default an ADK session gets one sandbox, created on its
    first code block and reused for the session's later blocks, so files the
    code writes are still there next time.

    Args:
      api_key: A kosa8 Cloud API key. Default: ``KOSA8_API_KEY``, then the key
        ``kosa8 login`` saved in ``~/.kosa8/cloud.json``.
      base_url: The kosa8 Cloud API. Default: ``KOSA8_CLOUD_URL`` or
        ``https://api.kosa8.com``.
      template: The kosa8 template for new sandboxes. It needs ``python3``.
      size: vCPU x GiB, e.g. ``"2x4"`` (see ``kosa8.CLOUD_SIZES``). Default:
        the template's size.
      region: The kosa8 region, e.g. ``"us-ash1"``. A named region (like a
        persistent sandbox or an egress policy) always runs on a kosa8 host,
        never on kosa8's overflow capacity. Default: chosen by kosa8.
      egress: The sandbox's network policy, as kosa8's egress API takes it:
        ``{"internet": bool, "allow": [...], "deny": [...], "presets": [...]}``.
        Default: the organization's policy (kosa8's default allow-list of
        package registries, GitHub, Hugging Face and the main AI APIs, unless
        the organization changed it).
      allow_hosts: Shorthand for ``egress={"allow": allow_hosts}``: only these
        hosts (exact names, ``*.domain`` wildcards, IPv4 addresses or CIDRs).
        ``[]`` means no network at all.
      sandbox_scope: ``"session"`` (one sandbox per ADK session), ``"executor"``
        (one sandbox for everything this executor runs) or ``"call"`` (a new
        sandbox for each code block, deleted when it finishes).
      stateful: Keep Python variables, imports and functions from one code
        block to the next, as in a notebook. Runs each block in kosa8's code
        interpreter, in a persistent sandbox, one context per ADK session.
        Needs ``sandbox_scope`` ``"session"`` or ``"executor"``, and a timeout
        of at most 80 seconds.
      timeout_seconds: How long one code block may run. Default 300 (80 when
        stateful). When it runs out, the code is stopped in the sandbox and the
        result has exit code 124 and a note in stderr.
      ttl_s: The lifetime of each new sandbox, after which kosa8 deletes it
        even if ``close()`` was never called (60 s to 90 days; ``None`` for
        none). Default one hour.
      sleep_after_s: Idle seconds before a sandbox sleeps (it wakes on the next
        code block). Default: kosa8's.
      env: Environment variables for the code.
      labels: kosa8 labels for new sandboxes.
      working_dir: Where the code runs. Default ``/workspace``.
      input_dir: Where input files are written. Default ``/workspace/inputs``.
      output_dir: Every file the code writes here is returned as an output
        file (an ADK artifact). Default ``/workspace/outputs``. Both
        directories are emptied before each code block.
      client: A ``kosa8.Kosa8Cloud`` to use instead of making one.

    Call :meth:`close` (or use the executor as a context manager) to delete
    the sandboxes it made; ``ttl_s`` is the backstop.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: str | None = Field(default=None, repr=False, exclude=True)
    base_url: str | None = None
    template: str | None = DEFAULT_TEMPLATE
    size: str | None = None
    region: str | None = None
    egress: dict[str, Any] | None = None
    allow_hosts: list[str] | None = None
    sandbox_scope: SandboxScope = 'session'
    ttl_s: int | None = 3600
    sleep_after_s: int | None = None
    env: dict[str, str] | None = None
    labels: dict[str, str] | None = None
    working_dir: str = '/workspace'
    input_dir: str = '/workspace/inputs'
    output_dir: str = '/workspace/outputs'
    python: str = 'python3'
    timeout_seconds: int | None = Field(default=None, gt=0)
    client: Any = Field(default=None, repr=False, exclude=True)

    _state: _State = PrivateAttr(default_factory=_State)
    _finalizer: Any = PrivateAttr(default=None)

    @model_validator(mode='after')
    def _check(self) -> Kosa8CodeExecutor:
        if self.egress is not None and self.allow_hosts is not None:
            raise ValueError('give egress or allow_hosts, not both')
        if self.stateful and self.sandbox_scope == 'call':
            raise ValueError("stateful=True keeps a sandbox between code blocks: use sandbox_scope 'session' or 'executor'")
        if self.stateful and self.timeout_seconds is not None and self.timeout_seconds > MAX_STATEFUL_TIMEOUT_S:
            raise ValueError(f'stateful execution takes a timeout of at most {MAX_STATEFUL_TIMEOUT_S} seconds')
        if self.optimize_data_file:
            raise ValueError('optimize_data_file is not supported; add input files with CodeExecutorContext.add_input_files()')
        for name in ('working_dir', 'input_dir', 'output_dir'):
            if not posixpath.isabs(getattr(self, name)):
                raise ValueError(f'{name} must be an absolute path')
        ind, outd = posixpath.normpath(self.input_dir), posixpath.normpath(self.output_dir)
        if posixpath.commonpath([ind, outd]) in (ind, outd):
            raise ValueError('input_dir and output_dir must not be the same or nested in each other')
        return self

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._finalizer = weakref.finalize(self, _delete_all, self._state)

    # Copies (ADK's AdkApp.clone, deepcopy of an agent) get settings, not sandboxes.
    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Kosa8CodeExecutor:
        data = {name: copy.deepcopy(getattr(self, name), memo) for name in type(self).model_fields if name != 'client'}
        return type(self)(**data, client=self.client)

    def __getstate__(self) -> dict[Any, Any]:
        state = super().__getstate__()
        state['__pydantic_private__'] = {}
        return state

    def __setstate__(self, state: dict[Any, Any]) -> None:
        super().__setstate__(state)
        object.__setattr__(self, '__pydantic_private__', {'_state': _State(), '_finalizer': None})
        self._finalizer = weakref.finalize(self, _delete_all, self._state)

    # -- settings -------------------------------------------------------------

    @property
    def effective_timeout(self) -> int:
        if self.timeout_seconds is not None:
            return self.timeout_seconds
        return MAX_STATEFUL_TIMEOUT_S if self.stateful else DEFAULT_TIMEOUT_S

    def _egress(self) -> dict[str, Any] | None:
        if self.allow_hosts is not None:
            return {'allow': list(self.allow_hosts)} if self.allow_hosts else {'internet': False}
        return dict(self.egress) if self.egress is not None else None

    def _cloud(self) -> Any:
        st = self._state
        with st.lock:
            if st.cloud is None:
                st.cloud = self.client if self.client is not None else kosa8.Kosa8Cloud(self.api_key, base_url=self.base_url)
            return st.cloud

    # -- sandboxes ------------------------------------------------------------

    def _create(self, key: str) -> Any:
        labels = {'integration': 'adk-kosa8', **(self.labels or {})}
        kw: dict[str, Any] = {
            'template': self.template,
            'size': self.size,
            'region': self.region,
            'egress': self._egress(),
            'labels': labels,
            'env': self.env or None,
            'sleep_after_s': self.sleep_after_s,
        }
        if self.stateful:
            kw['persistent'] = True
        if self.ttl_s is not None:
            kw['ttl_s'] = self.ttl_s
            kw['on_timeout'] = 'delete'
        box = self._cloud().sandboxes.create(**{k: v for k, v in kw.items() if v is not None})
        logger.info('kosa8 sandbox %s started for %s', box.id, key)
        return box

    def _box(self, key: str) -> _Box:
        st = self._state
        with st.lock:
            held = st.boxes.get(key)
        if held is not None:
            return held
        made = _Box(self._create(key))
        with st.lock:
            held = st.boxes.setdefault(key, made)
        if held is not made:  # another thread made one for this key first
            _quiet_delete(made.sandbox)
        return held

    def _replace(self, key: str, old: _Box) -> _Box:
        """The sandbox is gone (deleted, or its lifetime ran out): start another for the same key."""
        with self._state.lock:
            if self._state.boxes.get(key) is old:
                del self._state.boxes[key]
        return self._box(key)

    @property
    def sandbox_ids(self) -> dict[str, str]:
        """The sandboxes this executor holds, by session id (``__executor__`` for an executor-wide one)."""
        with self._state.lock:
            return {k: b.sandbox.id for k, b in self._state.boxes.items()}

    def close_session(self, session_id: str) -> None:
        """Delete the sandbox of one ADK session, if this executor made one."""
        with self._state.lock:
            box = self._state.boxes.pop(session_id, None)
        if box is not None:
            _quiet_delete(box.sandbox)

    def close(self) -> None:
        """Delete every sandbox this executor made. Safe to call more than once."""
        failed = _delete_all(self._state)
        if failed:
            raise kosa8.Kosa8Error(f'could not delete kosa8 sandboxes {", ".join(failed)}; their ttl_s deletes them later')

    def __enter__(self) -> Kosa8CodeExecutor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- execution ------------------------------------------------------------

    @override
    def execute_code(
        self,
        invocation_context: InvocationContext,
        code_execution_input: CodeExecutionInput,
    ) -> CodeExecutionResult:
        if self.sandbox_scope == 'call':
            box = _Box(self._create('call'))
            try:
                return self._run(box, code_execution_input)
            finally:
                _quiet_delete(box.sandbox)
        if self.sandbox_scope == 'executor':
            key = _EXECUTOR_KEY
        else:
            key = invocation_context.session.id
        box = self._box(key)
        try:
            with box.lock:
                return self._run(box, code_execution_input, context_key=code_execution_input.execution_id or key)
        except Kosa8NotFoundError:
            # Deleted outside this executor, or past its ttl_s: one new sandbox, one more try.
            logger.warning('kosa8 sandbox %s is gone; starting a new one', box.sandbox.id)
            box = self._replace(key, box)
            with box.lock:
                result = self._run(box, code_execution_input, context_key=code_execution_input.execution_id or key)
            if self.stateful:
                result.stderr = _join(result.stderr, 'Note: the sandbox was replaced, so variables from earlier code blocks are gone.')
            return result

    def _run(self, box: _Box, inp: CodeExecutionInput, context_key: str = 'call') -> CodeExecutionResult:
        sb = box.sandbox
        self._prepare(sb, inp.input_files)
        if self.stateful:
            stdout, stderr, files, code = self._run_cell(box, inp.code, context_key)
        else:
            stdout, stderr, code = self._run_script(sb, inp.code)
            files = []
        files = self._output_files(sb, len(files), sum(len(f.content) for f in files)) + files
        return _result(stdout, stderr, files, code)

    def _prepare(self, sb: Any, input_files: list[File]) -> None:
        r = sb.exec(
            ['sh', '-c', 'rm -rf -- "$1" "$2" && mkdir -p -- "$1" "$2" "$3"', 'sh', self.input_dir, self.output_dir, self.working_dir]
        )
        if r.exit_code != 0:
            raise kosa8.Kosa8Error(f'could not prepare {self.input_dir} and {self.output_dir} in {sb.id}: {r.stderr.strip()}')
        seen: set[str] = set()
        for f in input_files:
            name = posixpath.basename(f.name)
            if not name or name in ('.', '..'):
                raise ValueError(f'invalid input file name: {f.name!r}')
            if name in seen:
                raise ValueError(f'duplicate input file name: {name!r}')
            seen.add(name)
            sb.files.write(posixpath.join(self.input_dir, name), _input_bytes(f))

    def _code_env(self) -> dict[str, str]:
        return {'ADK_INPUT_DIR': self.input_dir, 'ADK_OUTPUT_DIR': self.output_dir}

    def _run_script(self, sb: Any, code: str) -> tuple[str, str, int | None]:
        path = posixpath.join(self.working_dir, '.adk-kosa8', f'cell-{uuid.uuid4().hex[:12]}.py')
        sb.files.write(path, code.encode('utf-8'))
        timeout = self.effective_timeout
        argv = ['sh', '-c', 'cd -- "$1" || exit 1; "$2" "$3"; rc=$?; rm -f -- "$3"; exit $rc', 'sh', self.working_dir, self.python, path]
        try:
            r = sb.exec(argv, env=self._code_env(), timeout_s=timeout)
        except Kosa8ExecTimeoutError as e:
            out = getattr(e, 'stdout', None) or ''
            err = getattr(e, 'stderr', None) or ''
            return out, _join(err, _timed_out(timeout)), TIMEOUT_EXIT_CODE
        return r.stdout, r.stderr, r.exit_code

    def _context(self, context_key: str) -> str:
        return 'adk-' + hashlib.sha256(context_key.encode('utf-8')).hexdigest()[:20]

    def _run_cell(self, box: _Box, code: str, context_key: str) -> tuple[str, str, list[File], int | None]:
        sb, ctx = box.sandbox, self._context(context_key)
        timeout = self.effective_timeout
        if ctx not in box.contexts:
            setup = f'import os as _o\n_o.chdir({self.working_dir!r})\n_o.environ.update({self._code_env()!r})\ndel _o'
            r = sb.run_code(setup, context=ctx, timeout_s=30)
            if r.get('error'):
                raise kosa8.Kosa8Error(f'could not start the code context in {sb.id}: {r["error"]}')
            box.contexts.add(ctx)
        r = sb.run_code(code, context=ctx, timeout_s=timeout)
        stdout, stderr = r.get('stdout') or '', r.get('stderr') or ''
        files: list[File] = []
        shown: list[str] = []
        n = 0
        for item in r.get('results') or []:
            kind, data = item.get('type'), item.get('data')
            if not isinstance(data, str):
                continue
            if kind in ('image/png', 'image/jpeg'):
                n += 1
                ext = 'png' if kind == 'image/png' else 'jpg'
                files.append(File(name=item.get('name') or f'figure-{n}.{ext}', content=base64.b64decode(data), mime_type=kind))
            elif kind == 'image/svg+xml':
                n += 1
                files.append(File(name=item.get('name') or f'figure-{n}.svg', content=data.encode('utf-8'), mime_type=kind))
            elif kind == 'text':
                shown.append(data)
        if shown:  # the value of the last expression (and display() calls), as a notebook shows them
            stdout = _join(stdout, '\n'.join(shown))
        err = r.get('error')
        if isinstance(err, dict):
            if err.get('name') == 'TimeoutError' and 'time limit' in str(err.get('value', '')):
                return stdout, _join(stderr, _timed_out(timeout)), files, TIMEOUT_EXIT_CODE
            tb = err.get('traceback') or f'{err.get("name")}: {err.get("value")}'
            return stdout, _join(stderr, tb), files, 1
        return stdout, stderr, files, 0

    def _output_files(self, sb: Any, have: int, have_bytes: int) -> list[File]:
        out: list[File] = []
        total = have_bytes
        pending = [self.output_dir]
        while pending:
            folder = pending.pop()
            try:
                entries = sb.files.list(folder)
            except Kosa8NotFoundError:
                continue
            for e in sorted(entries, key=lambda e: str(e.get('name'))):
                path = e.get('path') or posixpath.join(folder, str(e.get('name')))
                if e.get('type') == 'dir':
                    pending.append(path)
                    continue
                if e.get('type') != 'file':
                    continue
                name = posixpath.relpath(path, self.output_dir)
                if name.startswith('user:'):
                    raise ValueError(f'output file name {name!r} is reserved for user-scoped artifacts')
                size = e.get('size') if isinstance(e.get('size'), int) else 0
                if have + len(out) >= MAX_OUTPUT_FILES or total + size > MAX_OUTPUT_BYTES:
                    logger.warning('skipping output file %s: over %d files or %d bytes', name, MAX_OUTPUT_FILES, MAX_OUTPUT_BYTES)
                    continue
                data = sb.files.read(path)
                total += len(data)
                out.append(File(name=name, content=data, mime_type=_mime(name)))
        return out


def _quiet_delete(sb: Any) -> None:
    try:
        sb.delete()
    except Kosa8NotFoundError:
        pass
    except Exception as e:
        logger.warning('could not delete kosa8 sandbox %s: %s', getattr(sb, 'id', '?'), e)
