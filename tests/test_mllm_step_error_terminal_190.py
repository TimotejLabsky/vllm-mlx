# SPDX-License-Identifier: Apache-2.0
"""PATCHES.md #190 — the MLLM step-error handler ends every stream and names
its cause the way the text path (#104) does: ``error_kind`` "oom" vs
"generation_error", plus the recovery counters on /v1/status."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_mlx.engine.base import (
    GenerationAborted,
    generation_error_kind,
    raise_if_generation_aborted,
)
from vllm_mlx.engine.batched import BatchedEngine
from vllm_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig
from vllm_mlx.request import RequestOutput

OOM = RuntimeError(
    "[METAL] Command buffer execution failed: Insufficient Memory "
    "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."
)


def _scheduler(request_ids=("a", "b"), queues=None):
    sched = MLLMScheduler.__new__(MLLMScheduler)
    sched.requests = {
        rid: SimpleNamespace(
            output_tokens=[1, 2],
            output_text="partial",
            num_prompt_tokens=10,
            num_output_tokens=2,
            mtp_drafts=0,
            mtp_accepted=0,
        )
        for rid in request_ids
    }
    sched.output_queues = queues or {rid: asyncio.Queue() for rid in request_ids}
    sched.batch_generator = SimpleNamespace(process_pending_removals=MagicMock())

    def abort(rid):
        sched.requests.pop(rid, None)
        return True

    sched.abort_request = MagicMock(side_effect=abort)
    return sched


def _drain(queue):
    items = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


@pytest.mark.parametrize(
    "error, kind",
    [(OOM, "oom"), (ValueError("negative dimensions"), "generation_error")],
)
def test_step_error_names_its_cause_and_counts(error, kind):
    sched = _scheduler()
    sched._fail_requests_after_step_error(error)

    for queue in sched.output_queues.values():
        final, end = _drain(queue)
        assert final.finished and final.finish_reason == "error"
        assert final.error_kind == kind
        assert end is None
        with pytest.raises(GenerationAborted) as exc:
            raise_if_generation_aborted(final)
        assert exc.value.kind == kind
    assert sched.generation_recoveries == 1
    assert sched.recovery_aborted_requests == 2
    sched._fail_requests_after_step_error(error)  # nothing left to fail
    assert sched.generation_recoveries == 2
    assert sched.recovery_aborted_requests == 2


def test_shared_classifier_matches_the_text_path():
    assert generation_error_kind(OOM) == "oom"
    assert generation_error_kind(RuntimeError("boom")) == "generation_error"


def test_a_full_queue_still_gets_the_terminal_output():
    """QueueFull cannot fire on today's unbounded queues; if a queue is ever
    bounded, partial outputs make way for the ending, never the reverse."""
    full = asyncio.Queue(maxsize=2)
    full.put_nowait(RequestOutput(request_id="a", new_text="x"))
    full.put_nowait(RequestOutput(request_id="a", new_text="y"))
    sched = _scheduler(("a",), {"a": full})

    sched._fail_requests_after_step_error(OOM)

    items = _drain(full)
    assert items[0].finished and items[0].error_kind == "oom"


def test_normal_finish_also_ends_a_full_queue():
    full = asyncio.Queue(maxsize=1)
    full.put_nowait(RequestOutput(request_id="a", new_text="x"))
    sched = _scheduler(("a",), {"a": full})
    done = RequestOutput(request_id="a", finished=True, finish_reason="stop")

    sched._deliver_terminal(done)

    assert _drain(full) == [done]


def test_output_queues_are_unbounded():
    import inspect

    src = inspect.getsource(MLLMScheduler.add_request_async)
    assert "self.output_queues[request_id] = asyncio.Queue()" in src


def test_recovery_counters_reach_engine_stats():
    sched = MLLMScheduler.__new__(MLLMScheduler)
    sched.config = MLLMSchedulerConfig()
    sched.batch_generator = None
    sched.waiting = __import__("collections").deque()
    sched.running = {}
    sched.requests = {}
    sched.finished_req_ids = set()
    sched.num_requests_processed = 0
    sched.total_prompt_tokens = 0
    sched.total_completion_tokens = 0
    sched._steps_executed = 0
    sched.queue_cap = 0
    sched.queue_rejections = 0
    sched.max_prompt_tokens = 0
    sched.prompt_rejections = 0
    assert sched.get_stats()["generation_recoveries"] == 0  # class default
    sched.generation_recoveries = 3
    sched.recovery_aborted_requests = 5

    engine = BatchedEngine.__new__(BatchedEngine)
    engine._mllm_scheduler = sched
    engine._engine = None
    engine._loaded = True
    engine._model_name = "test"
    engine._is_mllm = True
    engine._created_at = 0.0
    engine._stream_interval = 1

    stats = engine.get_stats()
    assert stats["generation_recoveries"] == 3
    assert stats["recovery_aborted_requests"] == 5
