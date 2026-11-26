"""Shared fixtures: the fake kosa8 API, a scripted model, and the gate for the live tier."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator, Iterator
from types import SimpleNamespace
from typing import Any

import kosa8
import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from .fake_kosa8 import API_KEY, FakeKosa8


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """The live tier runs only with a non-empty KOSA8_API_KEY."""
    if os.getenv('KOSA8_API_KEY'):
        return
    skip = pytest.mark.skip(reason='live tier: set KOSA8_API_KEY to run it against kosa8 Cloud')
    for item in items:
        if item.get_closest_marker('kosa8_live'):
            item.add_marker(skip)


@pytest.fixture
def fake() -> Iterator[FakeKosa8]:
    f = FakeKosa8()
    yield f
    f.close()


@pytest.fixture
def cloud(fake: FakeKosa8) -> kosa8.Kosa8Cloud:
    return kosa8.Kosa8Cloud(API_KEY, base_url='https://api.kosa8.test', opener=fake, retry=kosa8.RetryPolicy(attempts=1))


def ctx(session_id: str = 'sess-1') -> Any:
    """The part of ADK's InvocationContext an executor reads."""
    return SimpleNamespace(session=SimpleNamespace(id=session_id, state={}))


class ScriptedLlm(BaseLlm):
    """A model that answers with the next of its scripted replies (no network, no credit)."""

    replies: list[str] = []
    seen: list[LlmRequest] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        self.seen.append(llm_request)
        text = self.replies.pop(0) if self.replies else 'Done.'
        yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text=text)]))
