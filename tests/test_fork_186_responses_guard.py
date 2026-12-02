# SPDX-License-Identifier: Apache-2.0
"""(#186) /v1/responses runs under the same guards as chat/completions/anthropic:
engine lease, busy probe, metrics tracker, request budget, and an error +
terminal event when a stream dies after its 200."""

import asyncio
import json
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

import vllm_mlx.server as srv
from vllm_mlx.engine.base import EngineBusy, GenerationAborted


@pytest.fixture(autouse=True)
def server_state(monkeypatch):
    monkeypatch.setattr(srv, "_engine", None)
    monkeypatch.setattr(srv, "_model_name", "test-model")
    monkeypatch.setattr(srv, "_responses_store", OrderedDict())
    monkeypatch.setattr(srv, "_api_key", None)
    monkeypatch.setattr(srv, "_default_chat_template_kwargs", None, raising=False)
    monkeypatch.setattr(srv, "_reasoning_parser", None)


class _Tracker:
    def __init__(self):
        self.finished = []
        self.ttft = 0

    def observe_ttft(self):
        self.ttft += 1

    def finish(self, **kwargs):
        self.finished.append(kwargs)


@pytest.fixture()
def tracker(monkeypatch):
    t = _Tracker()
    monkeypatch.setattr(srv._metrics, "track_inference", lambda *a, **k: t)
    return t


@pytest.fixture()
def lease(monkeypatch):
    counts = {"acquire": 0, "release": 0}

    async def _acquire(**_kw):
        counts["acquire"] += 1
        return srv.get_engine()

    async def _release(**_kw):
        counts["release"] += 1

    monkeypatch.setattr(srv, "_acquire_default_engine", _acquire)
    monkeypatch.setattr(srv, "_release_default_engine", _release)
    return counts


def _out(text, completion_tokens=1, finish_reason=None):
    return SimpleNamespace(
        new_text=text,
        text=text,
        prompt_tokens=7,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        finished=finish_reason is not None,
    )


def _engine(stream_items=(), chat=None):
    engine = MagicMock(spec=["model_name", "preserve_native_tool_format", "chat"])
    engine.model_name = "test-model"
    engine.preserve_native_tool_format = False
    engine.chat = AsyncMock(side_effect=chat) if chat is not None else AsyncMock()

    async def _stream_chat(**_kw):
        for item in stream_items:
            if isinstance(item, BaseException):
                raise item
            yield item

    engine.stream_chat = _stream_chat
    return engine


def _events(body):
    events = []
    for chunk in body.strip().split("\n\n"):
        lines = chunk.splitlines()
        if not lines or not lines[0].startswith("event: "):
            continue
        data = next(x for x in lines if x.startswith("data: "))
        events.append((lines[0][7:], json.loads(data[6:])))
    return events


def _post_stream(client):
    with client.stream(
        "POST",
        "/v1/responses",
        json={"model": "test-model", "input": "hi", "stream": True},
    ) as resp:
        return resp.status_code, "".join(resp.iter_text())


def _assert_failed_tail(events):
    kinds = [k for k, _ in events]
    assert kinds[-2:] == ["error", "response.failed"]
    assert "response.completed" not in kinds
    seqs = [p["sequence_number"] for _, p in events]
    assert seqs == list(range(1, len(seqs) + 1))
    failed = events[-1][1]["response"]
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == events[-2][1]["code"]
    assert failed["id"] == events[0][1]["response"]["id"]


def test_mid_stream_engine_exception_ends_with_error_and_failed(tracker, lease):
    srv._engine = _engine([_out("Hel"), RuntimeError("metal boom")])
    status, body = _post_stream(TestClient(srv.app))
    assert status == 200
    events = _events(body)
    _assert_failed_tail(events)
    err = events[-2][1]
    assert err["code"] == "server_error"
    assert "metal boom" not in body  # internals stay in the log
    assert tracker.finished == [
        {"result": "error", "prompt_tokens": 7, "completion_tokens": 1}
    ]
    assert lease == {"acquire": 1, "release": 1}


def test_generation_aborted_is_retryable_and_not_raised(tracker, lease):
    srv._engine = _engine([_out("a"), GenerationAborted("oom")])
    status, body = _post_stream(TestClient(srv.app))
    assert status == 200
    events = _events(body)
    _assert_failed_tail(events)
    err = events[-2][1]
    assert err["code"] == "server_is_overloaded"
    assert err["error"] == "generation_aborted"
    assert err["kind"] == "oom"
    assert err["retry_after"] == GenerationAborted.retry_after_s
    assert tracker.finished[0]["result"] == "error"
    assert lease == {"acquire": 1, "release": 1}


def test_finish_reason_error_output_becomes_an_error_event(tracker, lease):
    srv._engine = _engine([_out("", completion_tokens=0, finish_reason="error")])
    _, body = _post_stream(TestClient(srv.app))
    events = _events(body)
    _assert_failed_tail(events)
    assert events[-2][1]["message"] == "Internal server error during generation"


def test_happy_stream_finishes_tracker_and_releases_lease(tracker, lease):
    srv._engine = _engine([_out("Hi", 1), _out(" there", 2, "stop")])
    _, body = _post_stream(TestClient(srv.app))
    kinds = [k for k, _ in _events(body)]
    assert kinds[-1] == "response.completed"
    assert "error" not in kinds
    assert tracker.finished == [
        {"result": "success", "prompt_tokens": 7, "completion_tokens": 2}
    ]
    assert tracker.ttft >= 1
    assert lease == {"acquire": 1, "release": 1}


def test_stream_busy_probe_returns_503_before_headers(tracker, lease):
    engine = _engine([_out("x", 1, "stop")])
    engine.raise_if_serialized_busy = MagicMock(side_effect=EngineBusy("busy"))
    srv._engine = engine
    status, _ = _post_stream(TestClient(srv.app))
    assert status == 503
    assert tracker.finished == [{"result": "busy"}]
    assert lease == {"acquire": 1, "release": 1}


def test_non_stream_generation_aborted_is_503_with_retry_after(tracker, lease):
    srv._engine = _engine(chat=GenerationAborted("oom"))
    resp = TestClient(srv.app).post(
        "/v1/responses", json={"model": "test-model", "input": "hi"}
    )
    assert resp.status_code == 503
    assert resp.headers["Retry-After"] == str(GenerationAborted.retry_after_s)
    assert tracker.finished == [{"result": "error"}]
    assert lease == {"acquire": 1, "release": 1}


def test_non_stream_success_tracks_usage_and_uses_remaining_budget(
    tracker, lease, monkeypatch
):
    srv._engine = _engine(
        chat=[
            SimpleNamespace(
                text="ok",
                prompt_tokens=5,
                completion_tokens=2,
                finish_reason="stop",
            )
        ]
    )
    seen = {}
    real_wait = srv._wait_with_disconnect

    async def _spy(coro, raw_request, timeout, **kw):
        seen.setdefault("timeouts", []).append((timeout, kw))
        return await real_wait(coro, raw_request, timeout, **kw)

    monkeypatch.setattr(srv, "_default_timeout", 300.0)
    monkeypatch.setattr(srv, "_wait_with_disconnect", _spy)
    resp = TestClient(srv.app).post(
        "/v1/responses", json={"model": "test-model", "input": "hi"}
    )
    assert resp.status_code == 200
    gen_timeout, gen_kw = seen["timeouts"][-1]
    assert gen_timeout <= 300.0
    assert gen_kw.get("timeout_detail_seconds") == 300.0
    assert tracker.finished == [
        {"result": "success", "prompt_tokens": 5, "completion_tokens": 2}
    ]
    assert lease == {"acquire": 1, "release": 1}


@pytest.mark.anyio
async def test_wrapper_closes_inner_generator_on_early_close():
    closed = []

    async def _stream_chat(**_kw):
        try:
            for i in range(100):
                yield _out(f"t{i}")
        finally:
            closed.append(True)

    engine = _engine()
    engine.stream_chat = _stream_chat
    chat_request = srv.ChatCompletionRequest(
        model="test-model", messages=[srv.Message(role="user", content="hi")]
    )
    request = srv.ResponsesRequest(model="test-model", input="hi", stream=True)
    gen = srv._stream_responses_request(
        request, prepared=(engine, chat_request, [{"role": "user"}], {})
    )
    async for frame in gen:
        if "output_text.delta" in frame:
            break
    await gen.aclose()
    for _ in range(3):  # engine gen is finalized via the asyncgen hook
        await asyncio.sleep(0)
    assert closed == [True]
