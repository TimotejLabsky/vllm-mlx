# SPDX-License-Identifier: Apache-2.0
"""(#187) _disconnect_guard aborts first, then releases the lease; the
deferred close task is strongly held and its failures are visible."""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import vllm_mlx.server as srv


class _Stream:
    """Async iterator whose aclose() stands in for the engine abort."""

    def __init__(self, log, chunks=(), hang=True, aclose_exc=None):
        self.log = log
        self.chunks = list(chunks)
        self.hang = hang
        self.aclose_exc = aclose_exc

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.chunks:
            return self.chunks.pop(0)
        if self.hang:
            await asyncio.sleep(30)
        raise StopAsyncIteration

    async def aclose(self):
        self.log.append("abort")
        if self.aclose_exc is not None:
            raise self.aclose_exc


def _cleanup(log):
    async def _c():
        log.append("release")

    return _c


async def _drain(gen):
    return [c async for c in gen]


@pytest.mark.anyio
async def test_disconnect_releases_lease_only_after_the_abort():
    log = []
    raw = SimpleNamespace(_is_disconnected=True)
    await _drain(
        srv._disconnect_guard(
            _Stream(log), raw, poll_interval=0.01, cleanup=_cleanup(log)
        )
    )
    # The guard has returned, but the lease is still held: the request may
    # still be in the batch until the deferred abort runs.
    assert log == []
    assert len(srv._deferred_close_tasks) == 1
    task = next(iter(srv._deferred_close_tasks))
    await task
    assert log == ["abort", "release"]
    await asyncio.sleep(0)
    assert task not in srv._deferred_close_tasks


@pytest.mark.anyio
async def test_exhausted_stream_releases_inline():
    log = []
    raw = SimpleNamespace(_is_disconnected=False)
    chunks = await _drain(
        srv._disconnect_guard(
            _Stream(log, chunks=["a", "b"], hang=False),
            raw,
            poll_interval=0.01,
            cleanup=_cleanup(log),
        )
    )
    assert chunks == ["a", "b"]
    assert log == ["release"]  # nothing to abort, no deferred task
    assert not srv._deferred_close_tasks


@pytest.mark.anyio
async def test_failed_abort_is_logged_at_warning_and_still_releases(caplog):
    log = []
    raw = SimpleNamespace(_is_disconnected=True)
    await _drain(
        srv._disconnect_guard(
            _Stream(log, aclose_exc=RuntimeError("abort failed")),
            raw,
            poll_interval=0.01,
            cleanup=_cleanup(log),
        )
    )
    with caplog.at_level(logging.WARNING, logger=srv.logger.name):
        await next(iter(srv._deferred_close_tasks))
    assert log == ["abort", "release"]
    assert any(
        r.levelno == logging.WARNING and "abort failed" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.anyio
async def test_wait_with_disconnect_logs_work_that_fails_while_cancelled(caplog):
    async def _work():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            raise RuntimeError("unwind failed")

    raw = SimpleNamespace(_is_disconnected=False)
    with caplog.at_level(logging.WARNING, logger=srv.logger.name):
        with pytest.raises(HTTPException) as excinfo:
            await srv._wait_with_disconnect(_work(), raw, timeout=0.05)
    assert excinfo.value.status_code == 504
    assert any("unwind failed" in r.getMessage() for r in caplog.records)


@pytest.mark.anyio
async def test_wait_with_disconnect_still_honours_its_own_cancellation():
    raw = SimpleNamespace(_is_disconnected=False)
    outer = asyncio.ensure_future(
        srv._wait_with_disconnect(asyncio.sleep(30), raw, timeout=30)
    )
    await asyncio.sleep(0.01)
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer


@pytest.mark.anyio
async def test_registry_context_entry_pins_its_request(monkeypatch):
    released = []

    class _Ctx:
        engine = object()

        async def release(self):
            released.append(self)

    async def _acquire(_model):
        return _Ctx()

    monkeypatch.setattr(srv, "_model_manager", object())
    monkeypatch.setattr(srv, "_active_request_contexts", {})
    monkeypatch.setattr(srv, "_acquire_request_model", _acquire)

    request = SimpleNamespace(_is_disconnected=False)
    await srv._acquire_default_engine_for_request(
        request, total_timeout=5, deadline=srv.time.monotonic() + 5, model="m"
    )
    ((owner, _ctx),) = srv._active_request_contexts.values()
    assert owner is request  # held, so its id cannot be reused meanwhile
    await srv._release_engine_for_request(request)
    assert len(released) == 1
    assert srv._active_request_contexts == {}
