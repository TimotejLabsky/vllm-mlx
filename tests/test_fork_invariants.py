"""Fork invariants — the guarantees upstream never sees and a rebase can
silently undo (precedent: upstream #683 disabled the hybrid finish store for a
month, PATCHES.md #100). Each test is named for the PATCHES.md entry it pins
and asserts the CONDITION, not an incidental effect, so a reverted hunk goes
red here even when the feature-level suites still pass.

A rebase is not done until this module is green AND its assertions were
re-read against upstream's diff of the touched functions.
"""

import shutil
import sys
import tempfile
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

from vllm_mlx import batched_system_kv as bkv
from vllm_mlx.batched_system_kv import BatchedSystemKV
from vllm_mlx.cache_state_compat import legacy_state
from vllm_mlx.system_kv_ssd import SystemKVSSDConfig, SystemKVSSDStore

from tests.test_batched_flip_enablement import _mb, _watermarked
from tests.test_batched_system_kv import (
    TOKENS,
    _donor_at,
    _FakeModel,
    _make_scheduler,
)
from tests.test_system_kv_ssd import _make_hybrid_snapshot

DISJOINT = list(range(9000, 9800))


def _wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


# ------------------------------------------------- #103 recovery must not leak


def _running_request(scheduler, rid, uid, base):
    from vllm_mlx.request import Request, SamplingParams

    prompt = list(range(base, base + 800))
    request = Request(
        request_id=rid,
        prompt="x",
        sampling_params=SamplingParams(max_tokens=8),
        prompt_token_ids=prompt,
        num_prompt_tokens=len(prompt),
    )
    scheduler.running[rid] = request
    scheduler.requests[rid] = request
    scheduler.uid_to_request_id[uid] = rid
    scheduler.request_id_to_uid[rid] = uid
    return request


def _seed_ladder(kv, rid, pos=512):
    """What capture_segment / a restoring fetch leave behind for a live row."""
    kv._base_pos[rid] = 0
    kv._restore_source[rid] = 1
    kv.capture_segment(rid, pos, _donor_at(pos))
    assert rid in kv._pending


def test_103_recovery_discards_pending_ladders(monkeypatch):
    """generation_error_recovery skips _cleanup_finished, so it must drop each
    aborted row's in-flight ladder itself (as _do_abort_request does). Found
    live 2026-09-16: every Metal-OOM recovery kept up to 8 recurrent-state
    copies per row alive — and after a HIT, the evicted donor's — so active
    memory ratcheted ~1 GB per recovery (55.9 -> 71.2 GB at running=1) while
    relief evicted entries and freed nothing."""
    scheduler = _make_scheduler(monkeypatch)
    kv = scheduler.hybrid_kv
    assert isinstance(kv, BatchedSystemKV)
    for rid, uid, base in [("oom-a", 21, 1000), ("oom-b", 22, 5000)]:
        request = _running_request(scheduler, rid, uid, base)
        request.prompt_cache = _donor_at(16)
        request._extracted_cache = _donor_at(16)
        _seed_ladder(kv, rid)
    assert kv.stats()["pending_ladders"] == 2
    assert kv.stats()["pending_ladder_mb"] > 0

    aborted = scheduler._recover_from_generation_error()

    assert aborted == {"oom-a", "oom-b"}
    assert kv._pending == {} and kv._base_pos == {} and kv._restore_source == {}
    assert kv.stats()["pending_ladders"] == 0
    assert kv.stats()["pending_ladder_mb"] == 0
    for rid in aborted:
        request = scheduler.requests[rid]
        assert request.prompt_cache is None
        assert request._extracted_cache is None


def test_103_step_error_path_leaves_no_pending_ladder(monkeypatch):
    """The same guarantee through the real ``step()`` except-branch — the
    branch that ``break``s past _cleanup_finished."""
    scheduler = _make_scheduler(monkeypatch)
    kv = scheduler.hybrid_kv
    _running_request(scheduler, "oom-step", 31, 1000)
    _seed_ladder(kv, "oom-step")
    generator = MagicMock()
    generator.next.side_effect = RuntimeError(
        "[METAL] Command buffer execution failed: Insufficient Memory"
    )
    generator.prompt_cache_nbytes = 0
    scheduler.batch_generator = generator

    output = scheduler.step()

    assert "oom-step" in output.finished_request_ids
    assert [o.finish_reason for o in output.outputs] == ["error"]
    assert kv.stats()["pending_ladders"] == 0
    assert not scheduler.running


# ------------------------------------ #103 waiting deque is mutated cross-thread


def test_103_promote_ssd_pending_tolerates_a_mutating_waiting_queue():
    """add_request appends to ``waiting`` on the event loop while the promote
    hook iterates it on the executor. Iterating the live deque raised
    ``deque mutated during iteration`` 15x on 2026-09-16 — each one killed the
    batch generator and aborted every in-flight row."""
    waiting = deque()

    def _request(rid):
        return SimpleNamespace(
            request_id=rid,
            cache_hit_type="ssd_pending",
            _ssd_candidate={"tokens": (1, 2, 3), "file_path": rid},
            prompt_token_ids=[1, 2, 3],
        )

    waiting.extend([_request("w1"), _request("w2")])
    hybrid_kv = MagicMock()

    def _promote(_candidate):
        waiting.append(_request(f"late-{len(waiting)}"))  # the racing append
        return False

    hybrid_kv.promote_ssd.side_effect = _promote
    scheduler = SimpleNamespace(hybrid_kv=hybrid_kv, waiting=waiting)

    bkv.promote_ssd_pending(scheduler)  # must not raise

    assert [r.cache_hit_type for r in list(waiting)[:2]] == ["miss", "miss"]
    assert len(waiting) == 4  # the late arrivals wait for the next pass


# ------------------------------------------ #103 the SSD spill backlog is memory


def _busy_store(tmpdir, **config):
    busy = {"flag": True, "may_write": False}
    store = SystemKVSSDStore(
        SystemKVSSDConfig(cache_dir=tmpdir, **config),
        idle_check=lambda: not busy["flag"],
        can_write_busy=lambda: busy["may_write"],
    )
    store.start_writer()
    return store, busy


def test_103_drop_backlog_releases_queued_and_held_spills():
    """A never-idle engine leaves every spill queued (and one held by the
    writer in its idle-wait): resident unified memory that serves no request.
    drop_backlog must release ALL of it, and the writer must keep working."""
    d = tempfile.mkdtemp(prefix="skv-backlog-")
    try:
        store, busy = _busy_store(d)
        for n in range(3):
            assert store.enqueue_spill(
                tuple(range(n * 100, n * 100 + 48)), _make_hybrid_snapshot(seq=32)
            )
        # the writer dequeues one and parks in the idle-wait holding it
        assert _wait_for(lambda: store.get_stats()["queue_depth"] == 2)
        queued = store.get_stats()["queued_bytes"]
        assert queued > 0

        assert store.drop_backlog() == queued

        assert _wait_for(lambda: store.get_stats()["queued_bytes"] == 0)
        assert _wait_for(lambda: store.get_stats()["backlog_drops"] == 3)
        stats = store.get_stats()
        assert stats["queue_depth"] == 0 and stats["spill_count"] == 0
        assert store.lookup_prefix(tuple(range(60))) is None  # nothing written

        # still alive: an idle engine lands the next spill
        busy["flag"] = False
        tokens = tuple(range(7000, 7048))
        assert store.enqueue_spill(tokens, _make_hybrid_snapshot(seq=32))
        assert _wait_for(lambda: store.lookup_prefix(tokens) is not None, 10.0)
        store.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_103_busy_write_lands_after_a_bounded_wait_when_memory_allows():
    """Defer-until-idle assumes idle windows. After ``busy_write_after_s`` a
    queued spill is written while busy — but only once the caller's memory
    check agrees (2026-09-17: 4 writes vs 30 drops in 3 h of CI)."""
    d = tempfile.mkdtemp(prefix="skv-busywrite-")
    try:
        store, busy = _busy_store(d, busy_write_after_s=0.3)
        tokens = tuple(range(48))
        assert store.enqueue_spill(tokens, _make_hybrid_snapshot(seq=32))
        time.sleep(1.6)
        assert store.lookup_prefix(tokens) is None, "wrote under memory pressure"

        busy["may_write"] = True
        assert _wait_for(lambda: store.lookup_prefix(tokens) is not None, 10.0)
        assert store.get_stats()["busy_writes"] == 1
        store.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_103_never_writes_while_busy_by_default():
    """SimpleEngine keeps the 2026-06-12 contract: no escape hatch unless
    configured."""
    assert SystemKVSSDConfig(cache_dir="x").busy_write_after_s == 0.0


def test_103_writer_releases_the_snapshot_after_writing():
    """Loop locals outlive an iteration: the writer kept the last-written
    snapshot's arrays referenced until the NEXT spill arrived."""
    d = tempfile.mkdtemp(prefix="skv-refs-")
    try:
        store = SystemKVSSDStore(SystemKVSSDConfig(cache_dir=d))
        store.start_writer()
        tokens = tuple(range(48))
        assert store.enqueue_spill(tokens, _make_hybrid_snapshot(seq=32))
        assert _wait_for(lambda: store.lookup_prefix(tokens) is not None, 10.0)

        def _writer_locals():
            frame = sys._current_frames().get(store._writer_thread.ident)
            while frame is not None and frame.f_code.co_name != "_writer_loop":
                frame = frame.f_back
            return dict(frame.f_locals) if frame is not None else None

        def _released():
            held = _writer_locals()
            return held is not None and all(
                held.get(name) is None for name in ("item", "tensors")
            )

        assert _wait_for(_released)
        store.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_103_relief_drops_the_spill_backlog_before_any_entry(monkeypatch):
    """Relief used to evict the chains agents were about to extend while the
    backlog stayed pinned. A breach the backlog can absorb costs no entry."""
    kv, mem = _watermarked(monkeypatch, active_mb=50)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))
    ssd = MagicMock()

    def _drop():
        mem["active"] = _mb(40)
        return _mb(30)

    ssd.drop_backlog.side_effect = _drop
    kv._ssd = ssd
    mem["active"] = _mb(95)
    mem["peak"] = _mb(95)

    assert kv.relieve_pressure() == 0
    ssd.drop_backlog.assert_called_once()
    assert kv.pressure_backlog_drops == 1
    assert kv.stats()["pressure_backlog_drops"] == 1
    assert kv.stats()["entry_count"] == 2 and kv.pressure_evictions == 0


def test_103_relief_still_evicts_when_the_backlog_is_not_enough(monkeypatch):
    kv, mem = _watermarked(monkeypatch, active_mb=50)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))
    ssd = MagicMock()
    ssd.drop_backlog.return_value = 0  # empty backlog
    kv._ssd = ssd
    mem["peak"] = _mb(95)  # a chunk spiked; active already back under

    assert kv.relieve_pressure() == 1
    assert kv.pressure_backlog_drops == 0
    assert kv.stats()["entry_count"] == 1


def test_103_batched_route_caps_the_backlog_and_arms_busy_writes(monkeypatch, tmp_path):
    """The store's 12 GB / idle-only defaults were sized for SimpleEngine's
    turn gaps; the batched bag must not inherit them."""
    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_DIR", str(tmp_path))
    kv = BatchedSystemKV(_FakeModel())
    try:
        assert kv._ssd._config.max_queued_gb == 4.0
        assert kv._ssd._config.busy_write_after_s == 30.0
        assert kv._ssd._can_write_busy() is True  # no watermark armed
        assert "queued_bytes" in kv.stats()["ssd"]
    finally:
        kv._ssd.close()

    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_MAX_QUEUED_GB", "1.5")
    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_BUSY_WRITE_S", "0")
    kv = BatchedSystemKV(_FakeModel())
    try:
        assert kv._ssd._config.max_queued_gb == 1.5
        assert kv._ssd._config.busy_write_after_s == 0.0
    finally:
        kv._ssd.close()


def test_103_metrics_export_the_unaccounted_memory():
    """Both holders were invisible to every gauge while they pinned the 27B
    route at its watermark with an EMPTY bag (cache_memory_bytes read 0)."""
    import pytest

    pytest.importorskip("prometheus_client")
    from vllm_mlx.metrics import MetricsCollector

    collector = MetricsCollector()
    collector.configure(enabled=True)
    collector._init_prometheus()
    engine = MagicMock()
    engine.get_stats.return_value = {
        "engine_type": "batched",
        "system_kv_cache": {
            "hits": 1,
            "misses": 0,
            "evictions": 0,
            "hit_rate": 1.0,
            "tokens_saved": 0,
            "partial_hits": 0,
            "pending_ladder_mb": 2.0,
            "ssd": {"queued_bytes": 12345},
        },
    }
    body, _ = collector.render_metrics(engine=engine, mcp_manager=None)
    values = {
        name: float(value)
        for name, _, value in (
            line.rpartition(" ") for line in body.decode().splitlines()
        )
        if name.startswith("vllm_mlx_cache_")
    }
    assert values["vllm_mlx_cache_pending_ladder_bytes"] == _mb(2)
    assert values["vllm_mlx_cache_ssd_queued_bytes"] == 12345


# ----------------------- #104 an engine-side abort must not read as an answer

import asyncio  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import pytest  # noqa: E402

# opencode's retry policy (session/retry.ts): status >= 500, or a message
# matching one of these. A frame that matches neither is treated as fatal.
_AGENT_RETRY_RE = re.compile(
    r"429|500|502|503|504|524|overloaded|service unavailable|internal error",
    re.IGNORECASE,
)


def _aborted_output(**overrides):
    base = dict(
        output_text="",
        new_text="",
        output_token_ids=[],
        prompt_tokens=7,
        completion_tokens=0,
        finished=True,
        finish_reason="error",
        error_kind="oom",
        mtp_drafts=0,
        mtp_accepted=0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_104_only_engine_aborts_become_generation_aborted():
    from vllm_mlx.engine.base import GenerationAborted, raise_if_generation_aborted

    with pytest.raises(GenerationAborted) as caught:
        raise_if_generation_aborted(_aborted_output())
    assert caught.value.kind == "oom" and caught.value.code == "generation_aborted"
    assert _AGENT_RETRY_RE.search(str(caught.value))

    with pytest.raises(GenerationAborted) as caught:
        raise_if_generation_aborted(_aborted_output(error_kind=None))
    assert caught.value.kind == "generation_error"

    # prompt_too_long keeps its non-retryable 400 path; normal finishes pass
    raise_if_generation_aborted(_aborted_output(error_kind="prompt_too_long"))
    raise_if_generation_aborted(_aborted_output(finish_reason="stop"))
    raise_if_generation_aborted(_aborted_output(finish_reason="length"))


def test_104_recovery_names_the_cause_and_counts_itself(monkeypatch):
    scheduler = _make_scheduler(monkeypatch)
    _running_request(scheduler, "oom-kind", 41, 1000)
    generator = MagicMock()
    generator.next.side_effect = RuntimeError(
        "[METAL] Command buffer execution failed: Insufficient Memory "
        "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."
    )
    generator.prompt_cache_nbytes = 0
    scheduler.batch_generator = generator

    output = scheduler.step()

    assert [(o.finish_reason, o.error_kind) for o in output.outputs] == [
        ("error", "oom")
    ]
    stats = scheduler.get_stats()
    assert stats["generation_recoveries"] == 1
    assert stats["recovery_aborted_requests"] == 1

    # anything that is not a Metal OOM is still an abort, just named honestly
    _running_request(scheduler, "other-kind", 42, 5000)
    generator = MagicMock()
    generator.next.side_effect = RuntimeError("deque mutated during iteration")
    generator.prompt_cache_nbytes = 0
    scheduler.batch_generator = generator
    output = scheduler.step()
    assert [o.error_kind for o in output.outputs] == ["generation_error"]
    assert scheduler.get_stats()["generation_recoveries"] == 2


class _AbortingCore:
    """An engine core whose request is taken down by recovery after ``emit``
    good chunks — what BatchedEngine sees from engine_core today."""

    def __init__(self, emit=0):
        self.emit = emit

    async def add_request(self, prompt, sampling_params, prefix_boundary=0):
        return "req-abort"

    async def stream_outputs(self, request_id):
        for i in range(self.emit):
            yield _aborted_output(
                output_text="tok" * (i + 1),
                new_text="tok",
                output_token_ids=[i],
                completion_tokens=i + 1,
                finished=False,
                finish_reason=None,
                error_kind=None,
            )
        yield _aborted_output()

    async def generate(self, prompt, sampling_params):
        return _aborted_output()

    async def abort_request(self, request_id):
        return True


def _batched_engine(emit=0):
    from vllm_mlx.engine.batched import BatchedEngine

    engine = BatchedEngine.__new__(BatchedEngine)
    engine._loaded = True
    engine._is_mllm = False
    engine._mllm_scheduler = None
    engine._engine = _AbortingCore(emit)
    engine._tokenizer = SimpleNamespace(encode=lambda s, **k: [1])
    return engine


def test_104_batched_engine_raises_instead_of_returning_an_empty_turn():
    from vllm_mlx.engine.base import GenerationAborted

    with pytest.raises(GenerationAborted):
        asyncio.run(_batched_engine().generate(prompt="x"))

    seen = []

    async def consume():
        async for out in _batched_engine(emit=2).stream_generate(prompt="x"):
            seen.append(out)

    with pytest.raises(GenerationAborted):
        asyncio.run(consume())
    # the good chunks still reached the caller; the abort never did as text
    assert [o.new_text for o in seen] == ["tok", "tok"]
    assert all(o.finish_reason != "error" for o in seen)


def test_104_non_stream_abort_is_a_retryable_503():
    import vllm_mlx.server as srv
    from fastapi import HTTPException
    from vllm_mlx.engine.base import GenerationAborted

    with pytest.raises(HTTPException) as caught:
        srv._raise_generation_aborted(GenerationAborted("oom"))
    assert caught.value.status_code == 503
    assert caught.value.headers["Retry-After"] == "15"
    assert caught.value.detail["error"] == "generation_aborted"
    assert caught.value.detail["kind"] == "oom"

    # every non-stream endpoint that maps EngineBusy must map this too
    source = open(srv.__file__).read()
    assert source.count("except GenerationAborted as exc:\n") >= 6
    assert (
        source.count("_raise_generation_aborted(exc)")
        == source.count("_raise_engine_busy(exc)") - 1
    )  # the pre-stream probe has no generation to abort


class _AbortingChatEngine:
    model_name = "test-model"

    def __init__(self, emit=0):
        self.emit = emit

    async def _stream(self):
        from vllm_mlx.engine.base import GenerationAborted, GenerationOutput

        for i in range(self.emit):
            yield GenerationOutput(
                text=f"tok{i}",
                new_text=f"tok{i}",
                finished=False,
                finish_reason=None,
                prompt_tokens=4,
                completion_tokens=i + 1,
            )
        raise GenerationAborted("oom")

    def stream_chat(self, messages, **kwargs):
        return self._stream()

    def stream_generate(self, **kwargs):
        return self._stream()


def _sse(chunks):
    out = []
    for line in "".join(chunks).splitlines():
        if line.startswith("data: ") and line[6:].strip() != "[DONE]":
            out.append(json.loads(line[6:]))
    return out


class _Tracker:
    def __init__(self):
        self.calls = []

    def observe_ttft(self):
        pass

    def finish(self, **kwargs):
        self.calls.append(kwargs)


@pytest.mark.parametrize("emit", [0, 2])
def test_104_chat_stream_abort_is_a_503_shaped_frame(monkeypatch, emit, caplog):
    """Headers are long gone, so the frame has to say "retryable": the 09-16
    recoveries all ended as 200 + an empty delta + finish_reason="error"."""
    import vllm_mlx.server as srv

    monkeypatch.setattr(srv, "_model_name", "test-model")
    monkeypatch.setattr(srv, "_reasoning_parser_name", None)
    monkeypatch.setattr(srv, "_reasoning_parser", None)
    monkeypatch.setattr(srv, "_enable_auto_tool_choice", False)
    monkeypatch.setattr(srv, "_tool_call_parser", None)
    request = srv.ChatCompletionRequest(
        model="test-model",
        messages=[srv.Message(role="user", content="Hello")],
        stream=True,
    )
    tracker = _Tracker()
    chunks = []

    async def consume():
        async for chunk in srv.stream_chat_completion(
            _AbortingChatEngine(emit),
            request.messages,
            request,
            metrics_tracker=tracker,
        ):
            chunks.append(chunk)

    with caplog.at_level("WARNING"):
        asyncio.run(consume())  # expected condition: must NOT raise

    payloads = _sse(chunks)
    errors = [p["error"] for p in payloads if "error" in p]
    assert len(errors) == 1
    assert errors[0]["code"] == 503 and errors[0]["kind"] == "oom"
    assert errors[0]["error"] == "generation_aborted"
    assert _AGENT_RETRY_RE.search(errors[0]["message"])
    assert "".join(chunks).rstrip().endswith("data: [DONE]")
    # never a clean finish: no chunk may carry a finish_reason
    finishes = [
        c.get("finish_reason")
        for p in payloads
        for c in p.get("choices", [])
        if c.get("finish_reason")
    ]
    assert finishes == []
    # counted as an error (feeds stream_aborts_total), phase from the tokens
    assert tracker.calls[0]["result"] == "error"
    assert tracker.calls[0]["completion_tokens"] == emit
    assert "aborted by the engine" in caplog.text and "Traceback" not in caplog.text


def test_104_completion_stream_abort_is_a_503_shaped_frame():
    import vllm_mlx.server as srv

    request = srv.CompletionRequest(model="test-model", prompt="hi", stream=True)
    tracker = _Tracker()
    chunks = []

    async def consume():
        async for chunk in srv.stream_completion(
            _AbortingChatEngine(),
            "hi",
            request,
            max_tokens=16,
            metrics_tracker=tracker,
        ):
            chunks.append(chunk)

    asyncio.run(consume())
    errors = [p["error"] for p in _sse(chunks) if "error" in p]
    assert len(errors) == 1 and errors[0]["code"] == 503
    assert "[DONE]" in "".join(chunks)
    assert tracker.calls[0]["result"] == "error"


def test_104_anthropic_dialect_uses_its_retryable_error_type():
    import vllm_mlx.server as srv
    from vllm_mlx.engine.base import GenerationAborted

    event = srv._anthropic_stream_error_event(GenerationAborted("oom"))
    payload = json.loads(event.split("data: ", 1)[1])
    assert payload["error"]["type"] == "overloaded_error"
    assert _AGENT_RETRY_RE.search(payload["error"]["message"])
    # the generic (#91) shapes are untouched
    assert (
        json.loads(srv._stream_error_chunk().split("data: ", 1)[1])["error"]["code"]
        == "stream_failed"
    )
    assert "api_error" in srv._anthropic_stream_error_event()


# ------------------------------ #100 the hybrid bag's finish store vs upstream #683


def _finish_one(scheduler, rid="fin-a", uid=51, base=1000):
    """Drive one finished hybrid row through the REAL response path."""
    request = _running_request(scheduler, rid, uid, base)
    request.first_token_time = 0.0
    request.append_output_token(base + 900)
    scheduler._decode_tokens = lambda ids: ""
    response = SimpleNamespace(
        uid=uid,
        token=base + 901,
        finish_reason="stop",
        prompt_cache=_donor_at(len(request.prompt_token_ids) + 2),
    )
    scheduler._process_batch_responses([response])
    return request


def test_100_hybrid_bag_keeps_the_extraction_upstream_calls_useless(monkeypatch):
    """The condition itself, not its downstream effect: upstream #683 drops
    the finish-time cache whenever it cannot be trimmed, and ArraysCache never
    can — so on every hybrid model the bag's only concurrent store path went
    dark for a month. The bag restores by slicing + checkpoints and never
    trims; with it active the verdict of ``_prompt_output_entry_is_useless``
    must not matter."""
    from vllm_mlx.scheduler import Scheduler

    monkeypatch.setattr(
        Scheduler, "_prompt_output_entry_is_useless", staticmethod(lambda cache: True)
    )
    scheduler = _make_scheduler(monkeypatch)
    assert scheduler.hybrid_kv is not None

    request = _finish_one(scheduler)

    assert getattr(request, "_extracted_cache", None) is not None


def test_100_upstream_gate_still_governs_every_other_cache(monkeypatch):
    """The carve-out is for the hybrid bag only. Without it, #683's protection
    (45 dead full-length entries -> Metal resource limit 499000) must hold."""
    from vllm_mlx.scheduler import Scheduler

    scheduler = _make_scheduler(monkeypatch)
    scheduler.hybrid_kv = None

    monkeypatch.setattr(
        Scheduler, "_prompt_output_entry_is_useless", staticmethod(lambda cache: True)
    )
    dropped = _finish_one(scheduler, "fin-useless", 52, 1000)
    assert getattr(dropped, "_extracted_cache", None) is None

    monkeypatch.setattr(
        Scheduler, "_prompt_output_entry_is_useless", staticmethod(lambda cache: False)
    )
    kept = _finish_one(scheduler, "fin-useful", 53, 5000)
    assert getattr(kept, "_extracted_cache", None) is not None


def test_100_a_real_hybrid_cache_is_what_upstream_calls_useless():
    """Pins the premise: if mlx-lm ever makes ArraysCache trimmable, the
    carve-out stops mattering and this goes red to say so."""
    from vllm_mlx.scheduler import Scheduler

    assert Scheduler._prompt_output_entry_is_useless(_donor_at(64)) is True


# ------------------------------------- #34/#37 the bag's LRU and donor linkage


def test_034_a_hit_protects_its_entry_from_the_next_eviction(monkeypatch):
    """Eviction is LRU with hit-touch, not FIFO: the chain an agent just
    extended must outlive an idle one. (The baseline any smarter policy —
    plan P1-1 — has to keep.)"""
    monkeypatch.setenv("VLLM_MLX_SYSTEM_KV_SLOTS", "2")
    kv = BatchedSystemKV(_FakeModel())
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))

    assert kv.fetch(TOKENS + [1, 2, 3]) is not None  # touches r1's entry

    third = list(range(20000, 20800))
    kv.store("r3", third, _donor_at(len(third)))

    kept = sorted(e["tokens"][0] for e in kv._entries.values())
    assert kept == [TOKENS[0], third[0]]  # the untouched DISJOINT entry went


def test_037_a_store_whose_donor_was_evicted_still_lands_as_a_full_copy(monkeypatch):
    """fetch links the request to its donor entry for the O(delta) grow path.
    If that donor is evicted before the request finishes — routine with more
    live chains than slots — the store must fall back to a full copy, not
    fail or alias a dropped entry."""
    monkeypatch.setenv("VLLM_MLX_SYSTEM_KV_SLOTS", "1")
    kv = BatchedSystemKV(_FakeModel())
    kv.store("donor", TOKENS, _donor_at(len(TOKENS)))

    grown = TOKENS + list(range(30000, 30400))
    assert kv.fetch(grown, request_id="grower") is not None
    assert "grower" in kv._restore_source

    kv.store("other", DISJOINT, _donor_at(len(DISJOINT)))  # evicts the donor
    assert [e["tokens"][0] for e in kv._entries.values()] == [DISJOINT[0]]

    assert kv.store("grower", grown, _donor_at(len(grown))) is True

    entries = list(kv._entries.values())
    assert len(entries) == 1 and entries[0]["tokens"] == grown
    assert kv.grown_stores == 0  # a full copy, not a grow from a dead donor
    assert "grower" not in kv._restore_source and "grower" not in kv._pending
    # and it is a usable entry: an extension restores from it
    assert kv.fetch(grown + [7, 8, 9]) is not None


# ---------------------------------- #105 a request that runs alone is examined too

_ENTRY_MB = 20  # what each resident entry "costs" in the mocked allocator


def _solo_kv(monkeypatch, base_mb, ceiling_mb=100, transient_mb=10, floor_kb=64):
    """Guard armed; mocked allocator where active = base + 20 MB per entry,
    so evicting the bag visibly makes room. Limit = 95% of the ceiling."""
    import mlx.core as mx

    monkeypatch.setenv("VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB", str(transient_mb))
    monkeypatch.setenv("VLLM_MLX_BATCHED_BPT_FLOOR_KB", str(floor_kb))
    kv = BatchedSystemKV(_FakeModel())
    monkeypatch.setattr(
        mx, "get_active_memory", lambda: _mb(base_mb + _ENTRY_MB * len(kv._entries))
    )
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": _mb(ceiling_mb)}
    )
    monkeypatch.setattr(mx, "clear_cache", lambda: None)
    return kv


def test_105_guard_is_inert_unless_armed(monkeypatch):
    import mlx.core as mx

    monkeypatch.delenv("VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB", raising=False)
    kv = BatchedSystemKV(_FakeModel())
    monkeypatch.setattr(mx, "get_active_memory", lambda: _mb(10_000))
    assert kv.solo_prefill_verdict(1_000_000) is None
    assert kv.stats()["solo_rejections"] == 0


def test_105_a_request_that_fits_is_admitted_untouched(monkeypatch):
    kv = _solo_kv(monkeypatch, base_mb=20)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    # active 40 (20 + one entry) + 400 tok x 64 KB (25) + 10 transient = 75 <= 95
    assert kv.solo_prefill_verdict(400) is None
    assert kv.stats()["entry_count"] == 1
    assert kv.solo_relief_passes == 0 and kv.solo_rejections == 0


def test_105_makes_room_before_it_rejects(monkeypatch):
    """The bag and the spill backlog are pure cache: give them back, then
    re-check. Rejecting while holding droppable memory would be a false 503."""
    kv = _solo_kv(monkeypatch, base_mb=20)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))
    ssd = MagicMock()
    ssd.drop_backlog.return_value = _mb(5)
    kv._ssd = ssd
    # active 60 (20 + 2 entries); need 60 -> 120 > 95. One eviction -> 100,
    # still over; two -> 80 <= 95.
    assert kv.solo_prefill_verdict(800) is None
    ssd.drop_backlog.assert_called_once()  # backlog first
    assert kv.stats()["entry_count"] == 0
    assert kv.solo_relief_passes == 1 and kv.solo_rejections == 0
    assert kv.pressure_backlog_drops == 1


def test_105_rejects_only_what_cannot_fit_with_the_cache_emptied(monkeypatch):
    kv = _solo_kv(monkeypatch, base_mb=50)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    # need 60 on a 50 MB floor of weights -> 110 > 95 even with an empty bag
    assert kv.solo_prefill_verdict(800) == "insufficient_memory"
    assert kv.stats()["entry_count"] == 0  # it did try
    assert kv.stats()["solo_rejections"] == 1


def test_105_prices_only_the_tokens_still_to_prefill(monkeypatch):
    """A restored prefix is already resident (it is inside ``active``)."""
    kv = _solo_kv(monkeypatch, base_mb=50)
    scheduler = SimpleNamespace(hybrid_kv=kv, running={})
    deep_but_cached = SimpleNamespace(
        remaining_tokens=[0] * 100, num_prompt_tokens=50_000
    )
    assert bkv.solo_prefill_verdict(scheduler, deep_but_cached) is None
    cold = SimpleNamespace(remaining_tokens=None, num_prompt_tokens=50_000)
    assert bkv.solo_prefill_verdict(scheduler, cold) == "insufficient_memory"


def test_105_is_not_consulted_when_something_is_running(monkeypatch):
    """Co-batching is the #39/#40/#102 gates' job; this one is for the hole
    they leave (``if not scheduler.running: return False``)."""
    kv = _solo_kv(monkeypatch, base_mb=50)
    scheduler = SimpleNamespace(hybrid_kv=kv, running={"busy": object()})
    cold = SimpleNamespace(remaining_tokens=None, num_prompt_tokens=50_000)
    assert bkv.solo_prefill_verdict(scheduler, cold) is None
    assert kv.solo_rejections == 0


def test_105_a_rejection_reaches_the_client_and_does_not_block_the_queue(monkeypatch):
    import mlx.core as mx
    from vllm_mlx.request import Request, SamplingParams

    monkeypatch.setenv("VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB", "10")
    monkeypatch.setenv("VLLM_MLX_BATCHED_BPT_FLOOR_KB", "64")
    scheduler = _make_scheduler(monkeypatch)
    kv = scheduler.hybrid_kv
    monkeypatch.setattr(mx, "get_active_memory", lambda: _mb(50))
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": _mb(100)}
    )
    # never reach the real generator: the request that passes the guard is
    # put back by the "no batch generator yet" branch
    monkeypatch.setattr(scheduler, "_ensure_batch_generator", lambda params: None)

    def _waiting(rid, n):
        request = Request(
            request_id=rid,
            prompt="x",
            sampling_params=SamplingParams(max_tokens=8),
            prompt_token_ids=list(range(n)),
            num_prompt_tokens=n,
        )
        scheduler.requests[rid] = request
        scheduler.waiting.append(request)
        return request

    too_big = _waiting("too-big", 800)  # 50 + 50 + 10 = 110 > 95
    fits = _waiting("fits", 100)  # 50 + 6.25 + 10 <= 95
    kv.note_scheduled("too-big", 0)
    kv.capture_segment("too-big", 64, _donor_at(64))
    assert "too-big" in kv._pending

    output = scheduler.step()

    assert [(o.request_id, o.finish_reason, o.error_kind) for o in output.outputs] == [
        ("too-big", "error", "insufficient_memory")
    ]
    assert output.finished_request_ids == {"too-big"}
    assert too_big.prompt_cache is None and "too-big" not in kv._pending
    assert "too-big" not in scheduler.running
    # the queue behind it was still examined — and passed the guard
    assert list(scheduler.waiting) == [fits]
    assert kv.stats()["solo_rejections"] == 1

    # ...and #104 turns that output into a retryable, named error
    from vllm_mlx.engine.base import GenerationAborted, raise_if_generation_aborted

    with pytest.raises(GenerationAborted) as caught:
        raise_if_generation_aborted(output.outputs[0])
    assert caught.value.kind == "insufficient_memory"


# ------------------- #106 queued restores and co-batch admission see real memory

GROWN = TOKENS + list(range(40000, 40300))  # a follow-up turn on TOKENS


def _lazy_kv(monkeypatch, **env):
    monkeypatch.setenv("VLLM_MLX_BATCHED_LAZY_RESTORE", "1")
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    kv = BatchedSystemKV(_FakeModel())
    kv.store("seed", TOKENS, _donor_at(len(TOKENS)))
    return kv


def _queued(rid, tokens):
    return SimpleNamespace(
        request_id=rid,
        prompt_token_ids=list(tokens),
        num_prompt_tokens=len(tokens),
        output_token_ids=[],
        prompt_cache=None,
        cached_tokens=0,
        remaining_tokens=None,
        cache_hit_type=None,
    )


def test_106_peek_matches_fetch_but_builds_and_counts_nothing(monkeypatch):
    kv = _lazy_kv(monkeypatch)
    kv.store("other", DISJOINT, _donor_at(len(DISJOINT)))  # now the MRU entry
    before = (kv.hits, kv.misses, kv.tokens_saved, dict(kv._pending))

    pos = kv.peek(GROWN)

    assert pos > 0
    assert (kv.hits, kv.misses, kv.tokens_saved, dict(kv._pending)) == before
    # ...but it LRU-touched the matched chain, so it outlives the idle one
    assert list(kv._entries.values())[-1]["tokens"] == TOKENS
    eager = kv.fetch(GROWN, request_id="eager")
    assert eager is not None and eager[2] == pos  # same position fetch uses
    assert kv.peek(list(range(70000, 70400))) == 0


def test_106_lazy_add_request_pins_no_memory_until_admission(monkeypatch):
    kv = _lazy_kv(monkeypatch)
    request = _queued("lazy", GROWN)

    bkv.fetch_for_request(kv, request)

    assert request.cache_hit_type == "system_kv_pending"
    assert request.prompt_cache is None  # the multi-GB copy does not exist yet
    assert request.cached_tokens > 0
    assert request.remaining_tokens == GROWN[request.cached_tokens :]
    assert kv.hits == 0 and "lazy" not in kv._pending

    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), request)

    assert request.cache_hit_type == "system_kv"
    assert request.prompt_cache is not None
    assert kv.hits == 1 and kv.lazy_restores == 1
    assert "lazy" in kv._restore_source  # grow-on-HIT linkage intact


def test_106_a_lazy_restore_is_byte_identical_to_an_eager_one(monkeypatch):
    import mlx.core as mx

    lazy_kv = _lazy_kv(monkeypatch)
    lazy = _queued("lazy", GROWN)
    bkv.fetch_for_request(lazy_kv, lazy)
    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=lazy_kv), lazy)

    monkeypatch.setenv("VLLM_MLX_BATCHED_LAZY_RESTORE", "0")
    eager_kv = BatchedSystemKV(_FakeModel())
    eager_kv.store("seed", TOKENS, _donor_at(len(TOKENS)))
    eager = _queued("eager", GROWN)
    bkv.fetch_for_request(eager_kv, eager)

    assert eager.cache_hit_type == "system_kv"  # inert by default = old path
    assert lazy.cached_tokens == eager.cached_tokens
    assert lazy.remaining_tokens == eager.remaining_tokens
    def same(a, b):
        # mlx-lm f4f3b57+ ArraysCache.state is (cache_list, left_padding,
        # lengths) — a nested list — where 9acef5f returned the list itself.
        if a is None or b is None:
            return a is b
        if isinstance(a, (list, tuple)):
            return (
                isinstance(b, (list, tuple))
                and len(a) == len(b)
                and all(same(x, y) for x, y in zip(a, b))
            )
        return a.shape == b.shape and bool(mx.array_equal(a, b))

    for lazy_layer, eager_layer in zip(lazy.prompt_cache, eager.prompt_cache):
        assert same(legacy_state(lazy_layer), legacy_state(eager_layer))


def test_106_an_entry_evicted_during_the_wait_degrades_to_a_miss(monkeypatch):
    kv = _lazy_kv(monkeypatch, VLLM_MLX_SYSTEM_KV_SLOTS=1)
    request = _queued("waited", GROWN)
    bkv.fetch_for_request(kv, request)
    assert request.cache_hit_type == "system_kv_pending"

    kv.store("other", DISJOINT, _donor_at(len(DISJOINT)))  # evicts the match

    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), request)

    assert request.cache_hit_type == "miss" and request.prompt_cache is None
    assert request.cached_tokens == 0 and request.remaining_tokens == GROWN
    assert kv.lazy_restore_misses == 1


def _projected_kv(monkeypatch, base_mb, ram_floor_mb=0, armed=True):
    """Mocked allocator: active = base + 20 MB per resident entry; limit is
    95% of a 100 MB ceiling; bytes/token floor 16 KB; chunk transient 8 MB."""
    import mlx.core as mx

    monkeypatch.setenv("VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB", "8")
    monkeypatch.setenv("VLLM_MLX_BATCHED_BPT_FLOOR_KB", "16")
    monkeypatch.setenv("VLLM_MLX_SYSTEM_KV_RAM_MB", str(ram_floor_mb))
    if armed:
        monkeypatch.setenv("VLLM_MLX_BATCHED_PROJECTED_ADMISSION", "1")
    kv = BatchedSystemKV(_FakeModel())
    monkeypatch.setattr(
        mx, "get_active_memory", lambda: _mb(base_mb + _ENTRY_MB * len(kv._entries))
    )
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": _mb(100)}
    )
    monkeypatch.setattr(mx, "clear_cache", lambda: None)
    return kv


def _charge_entries(kv):
    """Tell the bag its entries cost what the mocked allocator charges."""
    for entry in kv._entries.values():
        entry["bytes"] = _mb(_ENTRY_MB)


def _replay_0917(kv):
    """One deep row decoding + a deep candidate whose restore is still only
    matched: 2 x 700 tok merged (21.9 MB) + 50 tok growth + 650 tok restore
    (10.2 MB) + 8 MB transient ~= 41 MB on top of active."""
    running = {"deep": _queued("deep", range(700))}
    candidate = _queued("second", range(700))
    candidate.cache_hit_type = "system_kv_pending"
    candidate.cached_tokens = 650
    candidate.remaining_tokens = list(range(50))
    return SimpleNamespace(hybrid_kv=kv, running=running), candidate


def test_106_projection_is_inert_unless_armed(monkeypatch):
    kv = _projected_kv(monkeypatch, base_mb=90, armed=False)
    scheduler, candidate = _replay_0917(kv)
    assert bkv.should_defer_cobatch(scheduler, candidate) is False
    assert kv.projected_defers == 0


def test_106_the_0917_signature_makes_room_instead_of_running_out(monkeypatch):
    """Three OOMs at 63.0-63.6 GB: a ~65-70K row decoding, the bag grown into
    idle headroom, a second deep row co-batched, a 67-72K restore realised for
    a request still waiting. Every gate passed - none looks at what the
    process already holds. Projected: 60 active + 41 = 101 > 95; shedding one
    cache entry (-20) fits, so the row is admitted WITH room made."""
    kv = _projected_kv(monkeypatch, base_mb=20)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))
    _charge_entries(kv)
    scheduler, candidate = _replay_0917(kv)

    assert bkv.should_defer_cobatch(scheduler, candidate) is False

    assert kv.stats()["entry_count"] == 1  # one shed, not the whole bag
    assert kv.projected_relief_passes == 1 and kv.projected_defers == 0


def test_106_what_cannot_fit_waits_and_is_never_rejected(monkeypatch, caplog):
    kv = _projected_kv(monkeypatch, base_mb=60)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    scheduler, candidate = _replay_0917(kv)

    with caplog.at_level("INFO"):
        assert bkv.should_defer_cobatch(scheduler, candidate) is True

    assert kv.projected_defers == 1 and kv.admission_deferrals == 1
    assert kv.solo_rejections == 0
    # shedding could not have closed the gap, so NOTHING was shed: the cache
    # (incl. the entry this request will restore from) is intact
    assert kv.stats()["entry_count"] == 1 and kv.projected_relief_passes == 0
    assert "projected peak" in caplog.text and "restore" in caplog.text


def test_106_room_is_made_only_down_to_the_ram_floor(monkeypatch):
    """A second seat is not worth an empty cache: shedding stops at the RAM
    floor, and the row waits instead."""
    kv = _projected_kv(monkeypatch, base_mb=20, ram_floor_mb=25)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))
    third = list(range(50000, 50800))
    kv.store("r3", third, _donor_at(len(third)))
    _charge_entries(kv)
    scheduler, candidate = _replay_0917(kv)

    # 80 active + 41 = 121 > 95. Bag 60 -> 40 -> 20 MB; 20 <= the 25 MB floor
    # stops it with one entry left: 40 + 41 = 81 fits.
    assert bkv.should_defer_cobatch(scheduler, candidate) is False
    assert kv.stats()["entry_count"] == 1


def test_106_a_deferred_request_is_not_materialised_an_admitted_one_is(monkeypatch):
    """The scheduler hook sits past every gate: deferral must not build the
    copy (that was the unbudgeted memory), admission must."""
    import mlx.core as mx
    from vllm_mlx.request import Request, SamplingParams

    monkeypatch.setenv("VLLM_MLX_BATCHED_LAZY_RESTORE", "1")
    monkeypatch.setenv("VLLM_MLX_BATCHED_PROJECTED_ADMISSION", "1")
    monkeypatch.setenv("VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB", "8")
    monkeypatch.setenv("VLLM_MLX_BATCHED_BPT_FLOOR_KB", "16")
    scheduler = _make_scheduler(monkeypatch)
    kv = scheduler.hybrid_kv
    kv.store("seed", TOKENS, _donor_at(len(TOKENS)))
    active = {"mb": 90}
    monkeypatch.setattr(mx, "get_active_memory", lambda: _mb(active["mb"]))
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": _mb(100)}
    )
    monkeypatch.setattr(scheduler, "_ensure_batch_generator", lambda params: None)

    request = Request(
        request_id="queued",
        prompt="x",
        sampling_params=SamplingParams(max_tokens=8),
        prompt_token_ids=list(GROWN),
        num_prompt_tokens=len(GROWN),
    )
    bkv.fetch_for_request(kv, request)
    scheduler.requests["queued"] = request
    scheduler.waiting.append(request)
    _running_request(scheduler, "busy", 61, 1000)

    scheduler._schedule_waiting()  # 90 MB active: the projection defers it
    assert request.cache_hit_type == "system_kv_pending"
    assert request.prompt_cache is None and kv.lazy_restores == 0

    active["mb"] = 10
    scheduler._schedule_waiting()  # fits now: past the gates -> materialised
    assert request.cache_hit_type == "system_kv"
    assert request.prompt_cache is not None and kv.lazy_restores == 1


# ------------------- #107 a queued request keeps its entry, or gets it from SSD


def test_107_a_lazy_miss_falls_back_to_the_ssd_tier(monkeypatch, tmp_path):
    """2026-09-21 stress test: a deep follow-up matched its chain at enqueue,
    waited ~10 min behind the KV budget, lost the RAM entry - and re-prefilled
    60K tokens cold (18 min) although the entry sat on SSD, 0.5 s away. The
    eager miss path probes SSD; the lazy one did not."""
    from tests.test_batched_system_kv import _make_ssd_cache

    monkeypatch.setenv("VLLM_MLX_BATCHED_LAZY_RESTORE", "1")
    writer = _make_ssd_cache(monkeypatch, tmp_path)
    writer.store("seed", TOKENS, _donor_at(len(TOKENS)))
    writer.close()  # drain the spill to disk

    kv = _make_ssd_cache(monkeypatch, tmp_path)
    kv.store("seed", TOKENS, _donor_at(len(TOKENS)))  # resident copy
    request = _queued("waited", GROWN)
    bkv.fetch_for_request(kv, request)
    assert request.cache_hit_type == "system_kv_pending"
    peeked = request.cached_tokens

    with kv._lock:  # the wait: RAM loses the entry (relief takes pins too)
        kv._entries.clear()
    assert kv.peek(GROWN) == 0

    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), request)

    assert request.cache_hit_type == "system_kv"
    assert request.cached_tokens == peeked and request.prompt_cache is not None
    assert kv.lazy_ssd_fallbacks == 1 and kv.lazy_restore_misses == 0
    assert kv.stats()["ssd_promotes"] == 1
    kv.close()


def test_107_no_ssd_probe_when_the_entry_is_still_resident(monkeypatch, tmp_path):
    from tests.test_batched_system_kv import _make_ssd_cache

    monkeypatch.setenv("VLLM_MLX_BATCHED_LAZY_RESTORE", "1")
    kv = _make_ssd_cache(monkeypatch, tmp_path)
    kv.store("seed", TOKENS, _donor_at(len(TOKENS)))
    request = _queued("prompt", GROWN)
    bkv.fetch_for_request(kv, request)
    kv.check_ssd = MagicMock(side_effect=AssertionError("disk probe on a RAM hit"))

    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), request)

    assert request.cache_hit_type == "system_kv" and kv.lazy_ssd_fallbacks == 0
    kv.close()


def test_107_a_queued_requests_entry_is_pinned_until_it_is_admitted(monkeypatch):
    kv = _lazy_kv(monkeypatch)
    request = _queued("waiting", GROWN)
    bkv.fetch_for_request(kv, request)
    assert kv.stats()["pinned_entries"] == 1

    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), request)
    assert kv.stats()["pinned_entries"] == 0  # released at admission

    aborted = _queued("aborted", GROWN)
    bkv.fetch_for_request(kv, aborted)
    assert kv.stats()["pinned_entries"] == 1
    kv.discard_pending("aborted")  # every abort path goes through this
    assert kv.stats()["pinned_entries"] == 0 and kv._peeked == {}


def test_107_budget_eviction_prefers_entries_nobody_is_waiting_for(monkeypatch):
    """The 09-21 mechanism: an SSD promote for one chain pushed out the LRU
    entry - which a queued request had matched minutes earlier."""
    monkeypatch.setenv("VLLM_MLX_SYSTEM_KV_SLOTS", "2")
    kv = _lazy_kv(monkeypatch)  # holds TOKENS
    kv.store("other", DISJOINT, _donor_at(len(DISJOINT)))
    bkv.fetch_for_request(kv, _queued("waiting", GROWN))  # pins TOKENS...
    assert kv.fetch(DISJOINT + [1, 2, 3]) is not None  # ...then DISJOINT is MRU

    third = list(range(50000, 50800))
    kv.store("third", third, _donor_at(len(third)))

    kept = sorted(e["tokens"][0] for e in kv._entries.values())
    assert kept == [TOKENS[0], third[0]]  # the pinned LRU entry survived

    # with every older entry pinned the budget still holds - and the entry
    # just inserted is never its own victim
    bkv.fetch_for_request(kv, _queued("waiting-2", third + [9, 9, 9]))
    fourth = list(range(60000, 60800))
    kv.store("fourth", fourth, _donor_at(len(fourth)))
    assert kv.stats()["entry_count"] == 2
    assert fourth[0] in [e["tokens"][0] for e in kv._entries.values()]


def test_107_making_room_spares_pinned_entries_but_relief_does_not(monkeypatch):
    kv = _projected_kv(monkeypatch, base_mb=20)
    monkeypatch.setenv("VLLM_MLX_BATCHED_LAZY_RESTORE", "1")
    kv.lazy_restore = True
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))
    _charge_entries(kv)
    bkv.fetch_for_request(kv, _queued("queued", GROWN))  # pins r1 (the LRU)
    assert kv.fetch(DISJOINT + [1]) is not None  # r2 becomes MRU, r1 LRU
    scheduler, candidate = _replay_0917(kv)

    # 60 active + 41 > 95: one entry must go. LRU is r1 - but it is pinned.
    assert bkv.should_defer_cobatch(scheduler, candidate) is False
    assert [e["tokens"][0] for e in kv._entries.values()] == [TOKENS[0]]

    # only a pinned entry left, still over -> wait, do not take it
    kv2 = _projected_kv(monkeypatch, base_mb=45)
    kv2.lazy_restore = True
    kv2.store("r1", TOKENS, _donor_at(len(TOKENS)))
    _charge_entries(kv2)
    bkv.fetch_for_request(kv2, _queued("queued", GROWN))
    scheduler2, candidate2 = _replay_0917(kv2)
    assert bkv.should_defer_cobatch(scheduler2, candidate2) is True  # 65+41 > 95
    assert kv2.stats()["entry_count"] == 1 and kv2.projected_relief_passes == 0

    # ...but against a real OOM everything is fair game
    assert kv2._drop_lru_entry() is True and kv2.stats()["entry_count"] == 0


def test_107_solo_guard_takes_pinned_entries_rather_than_reject(monkeypatch):
    """A false 503 is worse than a queued request's cold prefill."""
    kv = _solo_kv(monkeypatch, base_mb=20)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.peek(GROWN, request_id="queued")  # pinned
    # active 40; need 60 -> 100 > 95. Sparing the pin would reject; it must not.
    assert kv.solo_prefill_verdict(800) is None
    assert kv.stats()["entry_count"] == 0 and kv.solo_rejections == 0


# ---------- #108 an entry whose spill is still queued is not worth evicting


def _busy_ssd_kv(monkeypatch, tmp_path, **env):
    """A bag whose SSD writer never gets an idle window and may not write
    while busy: every spill stays queued until the test says otherwise."""
    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_BUSY_WRITE_S", "0")
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    busy = {"flag": True}
    kv = BatchedSystemKV(
        _FakeModel(),
        tokenizer=SimpleNamespace(name_or_path="unit/test-model"),
        idle_check=lambda: not busy["flag"],
    )
    return kv, busy


def _entry_for(kv, first_token):
    return next(e for e in kv._entries.values() if e["tokens"][0] == first_token)


def test_108_spill_pending_tracks_the_queue_written_or_dropped(monkeypatch, tmp_path):
    kv, busy = _busy_ssd_kv(monkeypatch, tmp_path)
    try:
        kv.store("a", TOKENS, _donor_at(len(TOKENS)))
        entry = _entry_for(kv, TOKENS[0])
        assert entry["spill_pending"] is True
        assert kv.stats()["spill_pending_entries"] == 1

        busy["flag"] = False  # an idle window: the write lands
        assert _wait_for(lambda: entry["spill_pending"] is False, 10.0)
        assert kv._ssd.lookup_prefix(tuple(TOKENS)) is not None

        busy["flag"] = True
        kv.store("b", DISJOINT, _donor_at(len(DISJOINT)))
        other = _entry_for(kv, DISJOINT[0])
        assert other["spill_pending"] is True
        assert kv._ssd.drop_backlog() > 0  # relief takes the backlog
        assert _wait_for(lambda: other["spill_pending"] is False, 5.0)
        assert kv.stats()["spill_pending_entries"] == 0
    finally:
        kv.close()


def test_108_a_spill_the_queue_refused_is_not_marked_pending(monkeypatch, tmp_path):
    kv, _busy = _busy_ssd_kv(
        monkeypatch, tmp_path, VLLM_MLX_SSD_SYSTEM_KV_MAX_QUEUED_GB="0.0000001"
    )
    try:
        kv.store("a", TOKENS, _donor_at(len(TOKENS)))  # empty queue admits one
        kv.store("b", DISJOINT, _donor_at(len(DISJOINT)))  # over the cap: dropped
        assert _entry_for(kv, TOKENS[0])["spill_pending"] is True
        assert _entry_for(kv, DISJOINT[0])["spill_pending"] is False
        assert kv.stats()["ssd"]["spill_drops"] == 1
    finally:
        kv.close()


def test_108_eviction_spares_the_entry_whose_spill_is_still_queued(
    monkeypatch, tmp_path
):
    """2026-09-21 stress re-run: the last chain's follow-up arrived ~10 s after
    its turn finished. The dynamic budget had just evicted that chain's RAM
    entry while its spill was still queued - so it was in neither RAM nor the
    SSD index, and 60K tokens were re-prefilled cold. The eviction had freed
    nothing: the write queue holds the same arrays."""
    kv, _busy = _busy_ssd_kv(monkeypatch, tmp_path, VLLM_MLX_SYSTEM_KV_SLOTS="2")
    try:
        kv.store("a", TOKENS, _donor_at(len(TOKENS)))  # LRU, spill queued
        kv.store("b", DISJOINT, _donor_at(len(DISJOINT)))
        _entry_for(kv, DISJOINT[0])["spill_pending"] = False  # b's write landed

        third = list(range(50000, 50800))
        kv.store("c", third, _donor_at(len(third)))

        kept = sorted(e["tokens"][0] for e in kv._entries.values())
        assert kept == [TOKENS[0], third[0]]  # b went, the queued LRU survived
        assert kv.peek(GROWN) > 0  # ...so its follow-up restores instead of 18 min
    finally:
        kv.close()


def test_108_a_pinned_entry_goes_before_a_spill_pending_one(monkeypatch, tmp_path):
    """With everything spoken for the budget still has to hold: a pinned entry
    at least frees memory, a spill-pending one frees nothing."""
    kv, _busy = _busy_ssd_kv(monkeypatch, tmp_path, VLLM_MLX_SYSTEM_KV_SLOTS="2")
    try:
        kv.store("a", TOKENS, _donor_at(len(TOKENS)))  # LRU, spill queued
        kv.store("b", DISJOINT, _donor_at(len(DISJOINT)))
        _entry_for(kv, DISJOINT[0])["spill_pending"] = False
        kv.peek(DISJOINT + [1, 2, 3], request_id="queued")  # b is pinned (and MRU)
        assert kv.fetch(GROWN) is not None  # a becomes MRU, b LRU

        third = list(range(50000, 50800))
        kv.store("c", third, _donor_at(len(third)))

        kept = sorted(e["tokens"][0] for e in kv._entries.values())
        assert kept == [TOKENS[0], third[0]]  # the pinned one went, not the queued
    finally:
        kv.close()


def test_108_make_room_does_not_count_spill_pending_bytes_as_sheddable(monkeypatch):
    kv = _projected_kv(monkeypatch, base_mb=20)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))
    _charge_entries(kv)
    for entry in kv._entries.values():
        entry["spill_pending"] = True  # evicting them would free nothing
    scheduler, candidate = _replay_0917(kv)

    # 60 active + 41 > 95 and nothing sheddable -> wait, cache untouched
    assert bkv.should_defer_cobatch(scheduler, candidate) is True
    assert kv.stats()["entry_count"] == 2 and kv.projected_relief_passes == 0

    # relief is a different matter: against a real OOM it still takes them
    assert kv._drop_lru_entry() is True


# ------------------------- #83/#109 _normalize_messages vs upstream #774 guard
def test_83_109_normalize_merges_assistant_pairs_never_tool_results():
    """Upstream #774 refuses any merge where either side has tool_calls; the
    fork keeps #83's assistant text-turn + tool-call-turn merge (templates
    need alternating roles) and shares only the role allowlist (#109). A
    rebase that takes #774's condition wholesale goes red on the first half."""
    from vllm_mlx.server import _normalize_messages

    tc = [
        {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}}
    ]
    merged = _normalize_messages(
        [
            {"role": "assistant", "content": "Let me check."},
            {"role": "assistant", "content": "", "tool_calls": tc},
        ]
    )
    assert len(merged) == 1 and merged[0]["tool_calls"] == tc

    results = [
        {"role": "tool", "tool_call_id": "c1", "content": "AAA"},
        {"role": "tool", "tool_call_id": "c2", "content": "BBB"},
    ]
    assert _normalize_messages(results) == results


# ---------------------- #110 streaming tool calls are emitted once, by position
def test_110_routed_parsers_emit_each_streamed_call_once():
    """Upstream owns these parsers and fixed the re-emit only in qwen (#774).
    A rebase that takes an upstream rewrite of any routed parser's streaming
    block — or reverts gemma4 to first-block-only parsing, or harmony to its
    (name, arguments) dedupe — goes red here."""
    from tests.test_tool_parser_stream_call_identity import FORMATS, _stream

    for name in ("glm47", "gemma4", "nemotron", "harmony", "auto"):
        first, second = FORMATS[name]
        calls, _ = _stream(name, [first, "\n", second, "\n", ""])
        assert [c["index"] for c in calls] == [0, 1], name
    # Two identical calls are two invocations, not one.
    first, _ = FORMATS["harmony"]
    calls, _ = _stream("harmony", [first, "<|start|>assistant" + first])
    assert [c["index"] for c in calls] == [0, 1]


# ------------------- #111 a closing marker split across deltas still fires
def test_111_routed_parsers_see_split_closing_markers():
    """Upstream's parsers trigger on `END in delta_text`; a rebase that takes
    an upstream rewrite of a routed parser's trigger goes red here."""
    from tests.test_tool_parser_stream_call_identity import A, B, FORMATS, _stream

    for name in ("glm47", "gemma4", "nemotron", "harmony", "auto"):
        first, second = FORMATS[name]
        text = first + "\n" + second
        calls, _ = _stream(name, [text[i : i + 1] for i in range(len(text))])
        assert [c["index"] for c in calls] == [0, 1], name
        assert [json.loads(c["function"]["arguments"]) for c in calls] == [A, B]


# ------------------------ #112 harmony streams read the raw control tokens
def test_112_harmony_parsers_consume_the_raw_stream():
    """Upstream owns both harmony parsers and the three streaming loops. The
    flags route the raw delta to them (the Anthropic loop strips special
    tokens first); the replay pins the split-channel-name handling. Either
    lost in a rebase and gpt-oss streamed answers go empty again."""
    from tests.test_harmony_stream_tool_calls import (
        ANALYSIS,
        FINAL_ANSWER_DELTAS,
        TOOL_CALL_DELTAS,
        _parse,
    )
    from vllm_mlx.reasoning.harmony_parser import HarmonyReasoningParser
    from vllm_mlx.tool_parsers.harmony_tool_parser import HarmonyToolParser

    assert HarmonyReasoningParser.CONSUMES_RAW_STREAM is True
    assert HarmonyToolParser.CONSUMES_RAW_STREAM is True
    assert _parse(TOOL_CALL_DELTAS) == (ANALYSIS, "")
    assert _parse(FINAL_ANSWER_DELTAS) == ("User wants a fact.", "The sky is blue.")


# --------- #113 the vendored qwen4_exp cache speaks mlx-vlm >= 0.7's cache API
def test_113_vendored_qwen4_exp_cache_has_the_07_state_methods():
    """The vendored qwen4_exp builds its own caches but runs the INSTALLED
    mlx-vlm's qwen3_5 GatedDeltaNet, which from 0.7.0 stores state through
    update_window / update_recurrent. A re-vendor from an older mlx-vlm build
    (or a rebase that takes one) drops them and REAP-288 503s on every batch."""
    from vllm_mlx.vendored.qwen4_exp import apply_qwen4_exp_compat_patch

    apply_qwen4_exp_compat_patch()
    import mlx_vlm.models.qwen4_exp.cache as cache

    assert callable(getattr(cache.ArraysCache, "update_window", None))
    assert callable(getattr(cache.ArraysCache, "update_recurrent", None))


def test_64_no_duplicate_literal_keys_after_auto_merge():
    """A rebase auto-merged upstream #749's ``"steps_executed"`` next to the
    fork's (#64) with no conflict marker: the MLLM ``get_stats()`` dict and the
    engine promote tuple each carried the key twice, and the later entry
    silently won. Pin the whole bug class: no dict literal (or string
    tuple/list/set of >3 items) in the package repeats a constant key.
    """
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent / "vllm_mlx"
    dupes = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Dict):
                keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            elif (
                isinstance(node, (ast.Tuple, ast.List, ast.Set))
                and len(node.elts) > 3
                and all(
                    isinstance(e, ast.Constant) and isinstance(e.value, str)
                    for e in node.elts
                )
            ):
                keys = [e.value for e in node.elts]
            else:
                continue
            repeated = sorted({k for k in keys if keys.count(k) > 1}, key=str)
            if repeated:
                dupes.append(f"{path.relative_to(root)}:{node.lineno} {repeated}")
    assert not dupes, "duplicate literal keys (silent auto-merge?): " + "; ".join(dupes)


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Plain answer", "Plain answer"),  # markerless: parser never engaged
        ("<think>x</think>Answer", "Answer"),  # thoughts dropped, answer kept
        ("<think>All of it, never closed", ""),  # cut off inside reasoning
    ],
)
def test_124_thinking_off_never_surfaces_thoughts(output, expected):
    """#27 retired onto upstream #610/#815's marker latch (2026-10-04); #124
    then removed its last fold (an empty parse returned the reasoning AS
    content — the non-stream path disagreed with streaming, which drops it).
    With thinking disabled, thoughts never reach the client in any field.
    """
    import vllm_mlx.server as srv
    from vllm_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    saved = srv._reasoning_parser
    srv._reasoning_parser = Qwen3ReasoningParser()
    try:
        reasoning, content, _ = srv._extract_reasoning_and_tool_calls(
            output, None, allow_reasoning=False
        )
    finally:
        srv._reasoning_parser = saved
    assert reasoning is None
    assert (content or "") == expected


def test_124_harmony_tool_call_survives_thinking_off(monkeypatch):
    """The unclosed-marker drop must not treat harmony's <|channel|> (#118,
    no closing token) as an unclosed think block: it cut the commentary
    block and gpt-oss non-stream tool calls came back as content 'assistant'.
    """
    import vllm_mlx.server as srv
    from vllm_mlx.reasoning.harmony_parser import HarmonyReasoningParser

    monkeypatch.setattr(srv, "_reasoning_parser", HarmonyReasoningParser())
    monkeypatch.setattr(srv, "_enable_auto_tool_choice", True, raising=False)
    monkeypatch.setattr(srv, "_tool_call_parser", "harmony", raising=False)
    monkeypatch.setattr(srv, "_tool_parser_instance", None, raising=False)
    request = srv.ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "Read a.txt"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }
        ],
    )
    output = (
        "<|channel|>analysis<|message|>Need to read.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.read "
        '<|constrain|>json<|message|>{"path": "a.txt"}<|call|>'
    )
    reasoning, _, tool_calls = srv._extract_reasoning_and_tool_calls(
        output, request, allow_reasoning=False
    )
    assert reasoning is None
    assert [c.function.name for c in tool_calls or []] == ["read"]


def test_rebase_no_shadowed_definitions_after_auto_merge():
    """2026-10-04 rebase: upstream merged PRs the fork had cherry-picked
    (#610 -> #47, #776 -> #116) and both copies of their tests auto-merged
    side by side. A second ``class``/``def`` with the same name in one scope
    silently replaces the first, so upstream's (stricter) tests never ran.
    Pin the bug class across the package and the test suite.
    """
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent
    # Pre-existing inside upstream itself (056c97d + cd61a35), not a merge
    # artifact of ours; the later definition is the live one.
    allowed = {("vllm_mlx/server.py", "", "_get_engine_tokenizer")}

    def legit(node):
        for dec in getattr(node, "decorator_list", []):
            src = ast.unparse(dec)
            if src.endswith((".setter", ".deleter", ".register")) or "overload" in src:
                return True
        return False

    shadowed = []

    def walk(rel, body, scope):
        seen = {}
        for node in body:
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            # The implementation after ``@overload`` stubs is not a shadow
            # (upstream #865's ToolParserManager.register_module).
            after_overload = seen.get(node.name) == "overload"
            if node.name in seen and not legit(node) and not after_overload:
                if (rel, scope, node.name) not in allowed:
                    shadowed.append(f"{rel}:{node.lineno} {scope}{node.name}")
            is_overload = any(
                "overload" in ast.unparse(d)
                for d in getattr(node, "decorator_list", [])
            )
            seen[node.name] = "overload" if is_overload else node.lineno
            if isinstance(node, ast.ClassDef):
                walk(rel, node.body, f"{scope}{node.name}.")

    for top in ("vllm_mlx", "tests"):
        for path in sorted((root / top).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            walk(rel, ast.parse(path.read_text()).body, "")
    assert not shadowed, "shadowed definitions (silent auto-merge?): " + "; ".join(
        shadowed
    )


def _duplicate_class_fields(source, rel):
    import ast

    dupes = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef):
            continue
        seen = set()
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                if name in seen:
                    dupes.append(f"{rel}:{stmt.lineno} {node.name}.{name}")
                seen.add(name)
    return dupes


def test_115_no_duplicate_class_fields_after_auto_merge():
    """2026-10-21 rebase: upstream #761 added ``MLLMBatchResponse.prompt_tokens``
    a few lines above #115's own and the two auto-merged without a marker; a
    dataclass keeps one field (first position, last default), so nothing
    failed. Pin the bug class: no class body in the package annotates the
    same field twice.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent
    # Pre-existing inside upstream itself (identical defaults), not a merge
    # artifact of ours.
    allowed = {"GenerationOutput.mtp_drafts", "GenerationOutput.mtp_accepted"}
    dupes = []
    for path in sorted((root / "vllm_mlx").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        dupes += [
            d
            for d in _duplicate_class_fields(path.read_text(), rel)
            if d.split(" ", 1)[1] not in allowed
        ]
    assert not dupes, "duplicate class fields (silent auto-merge?): " + "; ".join(
        dupes
    )


def test_114_thinking_budget_skips_template_level_thinking_off():
    """#114: thinking switched off only in chat_template_kwargs (#76's
    reasoning_effort="none" mapping) must not arm the default thinking
    budget. The processor would start in THINKING and force </think> into
    content. A rebase of _prepare_chat_completion_invocation can silently
    revert the gate to the top-level enable_thinking.
    """
    from tests.test_thinking_off_budget import _built

    assert not _built(reasoning_effort="none").called
    assert not _built(chat_template_kwargs={"enable_thinking": False}).called


def test_115_mllm_usage_counts_expanded_prompt():
    """#115: MLLM usage reports the processor-expanded prompt (vision tokens
    included). The fork stamps it in MLLMBatchGenerator.next(); a rebase that
    takes upstream #796's per-site stamping instead must keep this green.
    """
    from tests.test_mllm_prompt_tokens_usage import (
        test_expanded_prompt_length_replaces_text_estimate_once,
        test_next_stamps_rows_from_before_and_after_the_step,
    )

    test_expanded_prompt_length_replaces_text_estimate_once()
    test_next_stamps_rows_from_before_and_after_the_step()


def test_116_anthropic_image_on_text_route_is_rejected_not_dropped():
    """#116: /v1/messages image blocks must reach the media guard. A rebase
    that loses the adapter's image branch brings back the silent 200 on text
    routes (the image vanishes before the guard can see it).
    """
    from tests.test_media_not_supported import TestAnthropicImageBlocksReachTheGuard

    TestAnthropicImageBlocksReachTheGuard().test_text_route_rejects_anthropic_image()


# ------------- #117 an exact SSD snapshot beats a weak, checkpoint-snapped RAM partial

_SHARED = list(range(1000, 2500))  # tools + Assist context, common to both agents
_TAIL_A = list(range(50000, 50800))  # language-A system prompt + history
_TAIL_B = list(range(60000, 60800))  # language-B ...
_A = _SHARED + _TAIL_A
_B = _SHARED + _TAIL_B
_B_NEXT = _B + list(range(70000, 70100))  # the next tool-loop request of B


def _store_chain(kv, rid, tokens, ckpts=(448,)):
    kv.note_scheduled(rid, 0)
    for pos in ckpts:
        kv.capture_segment(rid, pos, _donor_at(pos))
    kv.store(rid, tokens, _donor_at(len(tokens)))


def _ssd_split_kv(monkeypatch, tmp_path, **env):
    """RAM holds only chain A (shares 1500 tokens with B, restores at its 448
    checkpoint); chain B's exact snapshot sits on SSD only."""
    from tests.test_batched_system_kv import _make_ssd_cache

    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    writer = _make_ssd_cache(monkeypatch, tmp_path)
    _store_chain(writer, "b", _B)
    writer.close()  # drain the spill to disk
    kv = _make_ssd_cache(monkeypatch, tmp_path)
    _store_chain(kv, "a", _A)
    assert [e["tokens"] for e in kv._entries.values()] == [_A]
    return kv


def test_117_ssd_snapshot_beats_a_weak_ram_partial(monkeypatch, tmp_path):
    kv = _ssd_split_kv(monkeypatch, tmp_path)
    request = _queued("b-next", _B_NEXT)
    assert kv.peek(_B_NEXT, touch=False) == 448  # what the old path restored

    bkv.fetch_for_request(kv, request)

    assert request.cache_hit_type == "ssd_pending"
    assert request._ssd_candidate["usable"] == len(_B)
    assert kv.ssd_preferred == 1

    scheduler = SimpleNamespace(hybrid_kv=kv, waiting=[request])
    bkv.promote_ssd_pending(scheduler)  # executor side

    assert request.cache_hit_type == "system_kv"
    assert request.cached_tokens == len(_B)  # >= 95% of the prompt cached
    assert request.cached_tokens / len(_B_NEXT) > 0.95
    assert request.remaining_tokens == _B_NEXT[len(_B) :]
    kv.close()


def test_117_prefer_gain_zero_restores_the_old_behaviour(monkeypatch, tmp_path):
    kv = _ssd_split_kv(monkeypatch, tmp_path, VLLM_MLX_SYSTEM_KV_SSD_PREFER_GAIN=0)
    request = _queued("b-next", _B_NEXT)

    bkv.fetch_for_request(kv, request)

    assert request.cache_hit_type == "system_kv" and request.cached_tokens == 448
    assert kv.ssd_preferred == 0
    kv.close()


def test_117_a_gain_below_the_threshold_keeps_the_ram_hit(monkeypatch, tmp_path):
    kv = _ssd_split_kv(
        monkeypatch, tmp_path, VLLM_MLX_SYSTEM_KV_SSD_PREFER_GAIN=len(_B)
    )
    request = _queued("b-next", _B_NEXT)

    bkv.fetch_for_request(kv, request)

    assert request.cache_hit_type == "system_kv" and request.cached_tokens == 448
    kv.close()


def test_117_a_resident_exact_entry_never_probes_the_disk(monkeypatch, tmp_path):
    kv = _ssd_split_kv(monkeypatch, tmp_path)
    _store_chain(kv, "b", _B)  # B is in RAM too now
    kv.check_ssd = MagicMock(side_effect=AssertionError("disk probe on an exact hit"))
    request = _queued("b-next", _B_NEXT)

    bkv.fetch_for_request(kv, request)

    assert request.cache_hit_type == "system_kv"
    assert request.cached_tokens == len(_B)
    kv.close()


def test_117_lazy_route_defers_the_promote_to_admission(monkeypatch, tmp_path):
    kv = _ssd_split_kv(monkeypatch, tmp_path, VLLM_MLX_BATCHED_LAZY_RESTORE=1)
    request = _queued("b-next", _B_NEXT)

    bkv.fetch_for_request(kv, request)

    # priced at the SSD length, but nothing loaded and no copy built yet
    assert request.cache_hit_type == "system_kv_pending"
    assert request.cached_tokens == len(_B) and request.prompt_cache is None
    assert request.remaining_tokens == _B_NEXT[len(_B) :]
    assert kv.stats()["ssd_promotes"] == 0 and kv._peeked == {}

    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), request)

    assert request.cache_hit_type == "system_kv"
    assert request.cached_tokens == len(_B) and request.prompt_cache is not None
    assert kv.lazy_ssd_fallbacks == 1 and kv.stats()["ssd_promotes"] == 1
    kv.close()


def test_117_a_failed_promote_falls_back_to_the_ram_partial(monkeypatch, tmp_path):
    kv = _ssd_split_kv(monkeypatch, tmp_path)
    request = _queued("b-next", _B_NEXT)
    bkv.fetch_for_request(kv, request)
    assert request.cache_hit_type == "ssd_pending"
    kv.promote_ssd = lambda candidate: False  # blob gone / corrupt

    bkv.promote_ssd_pending(SimpleNamespace(hybrid_kv=kv, waiting=[request]))

    assert request.cache_hit_type == "system_kv" and request.cached_tokens == 448
    kv.close()


def test_117_ram_entries_rank_by_restore_position_not_raw_lcp():
    """X shares 1500 tokens with the request but only has a 448 checkpoint;
    Y shares 1000 and has a 900 one. The old LCP-first pick restored at 448."""
    kv = BatchedSystemKV(_FakeModel())
    request = _SHARED + list(range(80000, 80700))
    _store_chain(kv, "x", _SHARED + list(range(81000, 81500)), ckpts=(448,))
    _store_chain(kv, "y", _SHARED[:1000] + list(range(82000, 82500)), ckpts=(448, 900))

    assert kv.peek(request, touch=False) == 900
    cache, _remaining, pos = kv.fetch(request)
    assert pos == 900 and cache[0].offset == 900


def test_117_a_divergent_restore_cuts_the_prefill_at_the_divergence():
    """The tools -> system-prompt boundary is inside ONE system message: no
    template marker sees it. Restoring across it must checkpoint it."""
    kv = BatchedSystemKV(_FakeModel())
    _store_chain(kv, "a", _A)
    request = _queued("b", _B_NEXT)

    _cache, remaining, pos = kv.fetch(_B_NEXT, request_id="b")
    assert pos == 448 and kv._divergence["b"] == len(_SHARED)

    generator = MagicMock()
    request.cached_tokens = pos
    request.prompt = None  # no template family -> no message boundaries
    bkv.insert_segmented(kv, generator, request, remaining, {})

    ([segments],), _kw = generator.insert_segments.call_args
    assert sum(len(seg) for seg in segments) == len(remaining)
    ends = [pos + sum(len(s) for s in segments[: i + 1]) for i in range(len(segments))]
    assert len(_SHARED) in ends  # a segment ends exactly at the divergence
    assert kv.stats()["divergence_cuts"] == 1
    assert len(_SHARED) in kv._boundary_pos["b"]  # survives ladder thinning

    kv.discard_pending("b")
    assert "b" not in kv._divergence


def test_117_no_cut_when_the_divergence_is_next_to_the_restore_point():
    kv = BatchedSystemKV(_FakeModel())
    _store_chain(kv, "a", _A)
    near = _A[:600] + [1, 2, 3, 4]  # lcp 600 -> restores at 448, 152 apart

    kv.fetch(near, request_id="near")

    assert "near" not in kv._divergence


# ------------- #125 a RAM-miss SSD hit is not materialised while the request waits


def _ssd_only_kv(monkeypatch, tmp_path, **env):
    """A cache whose only copy of TOKENS is on disk (restart / RAM evicted)."""
    from tests.test_batched_system_kv import _make_ssd_cache

    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    writer = _make_ssd_cache(monkeypatch, tmp_path)
    writer.store("seed", TOKENS, _donor_at(len(TOKENS)))
    writer.close()  # drain the spill to disk
    return _make_ssd_cache(monkeypatch, tmp_path)


def test_125_lazy_ram_miss_ssd_hit_builds_nothing_until_admission(
    monkeypatch, tmp_path
):
    """Audit 2026-10-05 (#56): on a lazy route, a RAM miss + SSD hit took
    ``ssd_pending`` and promote_ssd_pending then loaded AND materialised the
    multi-GB restore for a request still in the queue - the copy #106 defers,
    on the path the 09-21 stress runs saw every deep hit take."""
    kv = _ssd_only_kv(monkeypatch, tmp_path, VLLM_MLX_BATCHED_LAZY_RESTORE=1)
    request = _queued("cold-ram", GROWN)

    bkv.fetch_for_request(kv, request)

    assert request.cache_hit_type == "system_kv_pending"
    assert request.cached_tokens > 0 and request.prompt_cache is None
    assert request.remaining_tokens == GROWN[request.cached_tokens :]
    assert kv.lazy_ssd_deferred == 1

    scheduler = SimpleNamespace(hybrid_kv=kv, waiting=[request])
    bkv.promote_ssd_pending(scheduler)  # the pre-admission hook: must not touch it
    assert request.prompt_cache is None and kv.stats()["ssd_promotes"] == 0

    priced = request.cached_tokens
    bkv.materialize_pending_restore(scheduler, request)

    assert request.cache_hit_type == "system_kv"
    assert request.cached_tokens == priced and request.prompt_cache is not None
    assert kv.lazy_ssd_fallbacks == 1 and kv.stats()["ssd_promotes"] == 1
    kv.close()


def test_125_eager_route_keeps_the_ssd_pending_promote(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_MLX_BATCHED_LAZY_RESTORE", raising=False)
    kv = _ssd_only_kv(monkeypatch, tmp_path)
    request = _queued("cold-ram", GROWN)

    bkv.fetch_for_request(kv, request)
    assert request.cache_hit_type == "ssd_pending" and kv.lazy_ssd_deferred == 0

    bkv.promote_ssd_pending(SimpleNamespace(hybrid_kv=kv, waiting=[request]))
    assert request.cache_hit_type == "system_kv" and request.prompt_cache is not None
    kv.close()


# ----------- #126 a short shared system prompt keeps its end-of-system checkpoint

_MARK = (7, 8, 9)  # a turn-start marker (the template's <|im_start|>)
_SYS = list(_MARK) + list(range(3000, 3997))  # ~1K system prompt, 1000 tokens


def _conversation(user_tokens):
    return _SYS + list(_MARK) + user_tokens + list(_MARK) + [1, 2]


def _cold_insert(kv, rid, tokens):
    """Insert a cold prompt the way _schedule_waiting does, then capture a
    checkpoint at every segment end and store the finished chain."""
    request = SimpleNamespace(request_id=rid, cached_tokens=0, prompt="<rendered>")
    generator = MagicMock()
    bkv.insert_segmented(kv, generator, request, tokens, {})
    ([segments],), _kw = generator.insert_segments.call_args
    end = 0
    for seg in segments[:-1]:
        end += len(seg)
        kv.capture_segment(rid, end, _donor_at(end))
    kv.store(rid, tokens, _donor_at(len(tokens)))
    return segments


def test_126_short_system_prompt_is_checkpointed_and_shared(monkeypatch):
    """Fork issue #49: #88's min_step (2048) measured the first boundary from
    token 0, so the end of a ~1K system prompt was thinned away; only the
    newest turn start survived, and a second conversation with the same
    system prompt restored NOTHING (the uniform interval sits past it too)."""
    kv = BatchedSystemKV(_FakeModel())
    assert kv.boundary_min_step == 2048 and kv.ckpt_interval == 2048
    monkeypatch.setattr(kv, "boundary_marker_ids", lambda *_a: (_MARK,))

    first = _conversation(list(range(5000, 5600)))
    segments = _cold_insert(kv, "chat-1", first)

    ends = [sum(len(s) for s in segments[: i + 1]) for i in range(len(segments))]
    assert len(_SYS) in ends  # end-of-system is a segment boundary

    second = _conversation(list(range(6000, 6400)))
    _cache, remaining, pos = kv.fetch(second, request_id="chat-2")
    assert pos == len(_SYS)
    assert remaining == second[len(_SYS) :]


def test_126_restored_prompt_keeps_the_min_step_rule():
    """Only a COLD prompt keeps its first boundary: past a restore, the first
    boundary is just another turn, and a burst of short turns must still not
    shred the ladder."""
    from vllm_mlx.batched_system_kv import find_message_boundaries

    toks = [0] * 100 + list(_MARK) + [0] * 50 + list(_MARK) + [0] * 300
    toks += list(_MARK) + [0] * 20
    # hits at 100, 153, 456
    assert find_message_boundaries(toks, [_MARK], 10_000) == (456,)
    assert find_message_boundaries(toks, [_MARK], 10_000, first_min=0) == (100, 456)
    # the first boundary must clear first_min (a restore below PARTIAL_MIN
    # is unusable) - then the next one qualifies instead
    assert find_message_boundaries(toks, [_MARK], 10_000, first_min=120) == (153, 456)
    # min_step then measures from the kept first boundary
    assert find_message_boundaries(toks, [_MARK], 120, first_min=0) == (100, 456)


# ------------- #127 recurrent cache states are evaluated every decode step


def test_127_only_recurrent_states_are_selected():
    """mlx-lm #1911's fix evaluates EVERY cache state per step and costs
    15-25 % decode (forcing the batch KV defeats its in-place update). Only the
    recurrent states leak - so only they may be selected, CacheList included."""
    import mlx.core as mx
    from mlx_lm.models.cache import (
        ArraysCache,
        BatchKVCache,
        BatchRotatingKVCache,
        CacheList,
        KVCache,
    )

    from vllm_mlx import recurrent_state_eval as rse

    gdn = ArraysCache(size=2)
    gdn[0] = mx.zeros((1, 3, 4))
    gdn[1] = mx.ones((1, 2, 2))
    nested = ArraysCache(size=1)
    nested[0] = mx.full((1, 2), 7.0)
    caches = [
        gdn,
        BatchKVCache([0]),
        BatchRotatingKVCache(max_size=8, left_padding=[0]),
        CacheList(nested, KVCache()),
    ]

    states = rse.recurrent_states(caches)

    assert len(states) == 2
    assert states[0][0] is gdn.state[0] and states[1][0] is nested.state[0]


def test_127_hook_reaches_the_pinned_generation_batch(monkeypatch):
    """The hook reads mlx-lm private attributes; a pin bump that renames them
    must fail here, not silently bring the 10.5K-token crash back."""
    import inspect

    from mlx_lm.generate import BatchGenerator, GenerationBatch

    assert "self._generation_batch" in inspect.getsource(BatchGenerator.__init__)
    assert "self.prompt_cache" in inspect.getsource(GenerationBatch)

    from vllm_mlx import recurrent_state_eval as rse

    seen = []
    monkeypatch.setattr(rse.mx, "async_eval", lambda *a: seen.append(a))
    rse.eval_recurrent_cache_states(SimpleNamespace(_generation_batch=None))
    rse.eval_recurrent_cache_states(
        SimpleNamespace(_generation_batch=SimpleNamespace(prompt_cache=[]))
    )
    assert seen == []  # nothing to evaluate -> no call


def test_127_step_evaluates_after_every_next(monkeypatch):
    from vllm_mlx import recurrent_state_eval as rse

    calls = []
    monkeypatch.setattr(rse, "eval_recurrent_cache_states", calls.append)
    scheduler = _make_scheduler(monkeypatch)
    _running_request(scheduler, "decode", 41, 3000)
    generator = MagicMock()
    generator.next.return_value = ([], [])
    generator.prompt_cache_nbytes = 0
    scheduler.batch_generator = generator

    scheduler.step()
    assert calls == [generator]

    monkeypatch.setenv("VLLM_MLX_EVAL_RECURRENT_STATES", "0")
    scheduler.step()
    assert calls == [generator]  # the kill switch works


# ------------- #128 divergence-point log (fork issue #43)

_THINK = 7777  # stands in for the <think> token of a past assistant turn


class _DecodeTok:
    name_or_path = "unit/test-model"

    def decode(self, ids):
        return "".join("<think>" if i == _THINK else "." for i in ids)


def _divergence_kv(monkeypatch, on=True):
    if on:
        monkeypatch.setenv("VLLM_MLX_DIVERGENCE_LOG", "1")
    else:
        monkeypatch.delenv("VLLM_MLX_DIVERGENCE_LOG", raising=False)
    return BatchedSystemKV(_FakeModel(), tokenizer=_DecodeTok())


def test_128_think_stripped_rerender_is_a_deep_divergence(monkeypatch):
    """Qwen templates drop <think> from assistant turns before the last user
    message: the next request re-renders the previous tool loop without it,
    so the prompt parts ways with the cached chain deep in the history."""
    kv = _divergence_kv(monkeypatch)
    head = list(range(1000, 1600))  # system + first user turn
    loop = list(range(20000, 25000))  # assistant tool loop (5K tokens)
    kv.store("turn1", head + [_THINK] + loop, _donor_at(len(head) + 1 + len(loop)))

    request = _queued("turn2", head + loop + list(range(30000, 30050)))
    bkv.fetch_for_request(kv, request)

    st = kv.stats()
    assert st["divergence_events"] == 1 and st["divergence_at_think"] == 1
    assert st["divergence_depth_hist"]["<16K"] == 1  # 5,050 tokens after the split
    assert sum(st["divergence_reprefill_hist"].values()) == 1


def test_128_next_turn_extending_the_chain_is_not_a_divergence(monkeypatch):
    kv = _divergence_kv(monkeypatch)
    kv.store("seed", TOKENS, _donor_at(len(TOKENS)))

    bkv.fetch_for_request(kv, _queued("next", GROWN))

    assert kv.stats()["divergence_events"] == 0


def test_128_off_by_default_and_never_scans(monkeypatch):
    kv = _divergence_kv(monkeypatch, on=False)
    kv.store("seed", TOKENS, _donor_at(len(TOKENS)))
    kv.note_divergence = MagicMock(side_effect=AssertionError("scanned while off"))

    bkv.fetch_for_request(
        kv, _queued("other", TOKENS[:500] + list(range(50000, 50400)))
    )

    assert kv.stats()["divergence_events"] == 0


# ------------- #139 a re-rendered turn gets the model's own tokens back

_RV = {
    1: "\n",
    2: "\n\n",
    3: "</tool_call>",
    4: "<tool_call>",
    5: "<function=read>",
    6: "README.md",
    7: "USAGE.md",
    8: "<|im_end|>",
    9: "<|im_start|>",
    10: "user",
    11: "EDITED.md",
    12: "<think>",
}


class _VocabTok:
    name_or_path = "unit/test-model"

    def decode(self, ids):
        return "".join(_RV.get(i, "x") for i in ids)


_HEAD = list(range(1000, 1600))  # system + user turn
_MODEL = [4, 5, 6, 3, 1, 4, 5, 7, 3]  # two calls joined by "\n" (generated)
_TEMPLATE = [4, 5, 6, 3, 2, 4, 5, 7, 3]  # the same calls joined by "\n\n"
_NEXT = [8, 1, 9, 10, 1] + list(range(30000, 30050))  # tool results onwards


def _reconcile_kv(monkeypatch, on=True, generated=_MODEL):
    if on:
        monkeypatch.setenv("VLLM_MLX_BATCHED_RECONCILE_GENERATED", "1")
    else:
        monkeypatch.delenv("VLLM_MLX_BATCHED_RECONCILE_GENERATED", raising=False)
    kv = BatchedSystemKV(_FakeModel(), tokenizer=_VocabTok())
    chain = _HEAD + generated
    kv.store("turn1", chain, _donor_at(len(chain)), gen_start=len(_HEAD))
    return kv


def test_139_separator_rerender_restores_the_whole_chain(monkeypatch):
    """Fork issue #75: the 27B-8bit template joins parallel tool calls with
    "\\n\\n" where the model wrote "\\n"; the next prompt split from the cached
    chain after the first call and re-prefilled from the last checkpoint."""
    kv = _reconcile_kv(monkeypatch)
    request = _queued("turn2", _HEAD + _TEMPLATE + _NEXT)

    bkv.fetch_for_request(kv, request)

    assert request.prompt_token_ids == _HEAD + _MODEL + _NEXT
    assert request.num_prompt_tokens == len(_HEAD + _MODEL + _NEXT)
    assert request.cached_tokens == len(_HEAD + _MODEL)  # nothing re-prefilled
    st = kv.stats()
    assert st["reconcile_splices"] == 1
    assert st["reconcile_tokens_kept"] == len(_MODEL) - 4


@pytest.mark.parametrize(
    "case",
    [
        "edited_argument",
        "think_stripped",
        "split_before_output",
        "whitespace_in_prompt",
        "seam",
    ],
)
def test_139_only_a_whitespace_rerender_of_the_output_is_rewritten(monkeypatch, case):
    generated, prompt = _MODEL, None
    if case == "edited_argument":  # client changed what the model wrote
        prompt = _HEAD + [4, 5, 6, 3, 2, 4, 5, 11, 3] + _NEXT
    elif case == "think_stripped":  # the #128 case: text, not whitespace
        generated = [12, 1001, 1002] + _MODEL
        prompt = _HEAD + _MODEL + _NEXT
    elif case == "split_before_output":  # a different user turn
        prompt = _HEAD[:500] + list(range(50000, 50400))
    elif case == "whitespace_in_prompt":  # not model output: never rewritten
        prompt = _HEAD[:550] + [1] + _HEAD[550:] + _MODEL + _NEXT
    else:  # model ended on "\n", template on "\n\n": the seam would drift
        generated = _MODEL + [1]
        prompt = _HEAD + _TEMPLATE + [2] + _NEXT
    kv = _reconcile_kv(monkeypatch, generated=generated)
    request = _queued("turn2", prompt)

    bkv.fetch_for_request(kv, request)

    assert request.prompt_token_ids == prompt
    assert kv.stats()["reconcile_splices"] == 0


def test_139_off_by_default(monkeypatch):
    kv = _reconcile_kv(monkeypatch, on=False)
    prompt = _HEAD + _TEMPLATE + _NEXT
    request = _queued("turn2", prompt)

    bkv.fetch_for_request(kv, request)

    assert request.prompt_token_ids == prompt
    assert kv.stats()["reconcile_splices"] == 0


def test_139_every_earlier_generated_span_is_reconciled(monkeypatch):
    """Field 2026-11-01: turn N spliced at 8243, then turn N+1 (253 new tokens)
    re-prefilled 3895 from the same split. The client re-renders EVERY earlier
    parallel-call turn, and an entry only knew its newest span."""
    kv = _reconcile_kv(monkeypatch)
    turn2 = _HEAD + _MODEL + _NEXT
    kv.store_prompt_boundary("turn2", turn2, _donor_at(len(turn2)))
    chain = turn2 + _MODEL
    kv.store("turn2", chain, _donor_at(len(chain)), gen_start=len(turn2))

    request = _queued("turn3", _HEAD + _TEMPLATE + _NEXT + _TEMPLATE + _NEXT)
    bkv.fetch_for_request(kv, request)

    assert request.prompt_token_ids == chain + _NEXT
    assert request.cached_tokens == len(chain)
    assert kv.stats()["reconcile_splices"] == 2


def test_139_donor_ties_prefer_the_longest_chain(monkeypatch):
    kv = _reconcile_kv(monkeypatch)
    other = _HEAD + [4, 5, 6, 3] + [31000, 31001]
    kv.store("sibling", other, _donor_at(len(other)), gen_start=len(_HEAD))
    longer = _HEAD + _MODEL + _NEXT
    kv.store("turn2", longer, _donor_at(len(longer)), gen_start=len(_HEAD))
    request = _queued("turn3", _HEAD + _TEMPLATE + _NEXT + [32000, 32001])

    bkv.fetch_for_request(kv, request)

    assert request.cached_tokens == len(longer)


def test_139_finish_store_records_where_the_output_begins(monkeypatch):
    kv = BatchedSystemKV(_FakeModel(), tokenizer=_VocabTok())
    n = len(_HEAD + _MODEL)
    request = SimpleNamespace(
        prompt_token_ids=list(_HEAD),
        output_token_ids=list(_MODEL),
        _extracted_cache=_donor_at(n),
    )

    bkv.store_finished(kv, "turn1", request)

    (entry,) = kv._entries.values()
    assert entry["tokens"] == _HEAD + _MODEL
    assert entry["gen_start"] == len(_HEAD)
    assert entry["gen_spans"] == [(len(_HEAD), n)]


# ------------- #129 the thinking-budget processor syncs incrementally


def _thinking_proc(cls=None, budget=5, inner=None):
    from vllm_mlx.constrained.thinking_processor import ThinkingAwareLogitsProcessor

    return (cls or ThinkingAwareLogitsProcessor)(
        start_token_ids=[100],
        end_token_ids=[101, 102],
        thinking_token_budget=budget,
        vocab_size=128,
        inner=inner,
    )


@pytest.mark.parametrize("seed", range(12))
def test_129_fast_sync_is_equivalent_to_the_full_walk(seed):
    """Fork issue #54: the processor ran tokens.tolist() + a Python prefix
    compare over prompt + generated every step (5.9 ms/step at 60K tokens).
    The fast path must leave the phase machine and the logits it returns
    exactly as the full walk would - through think spans, budget exhaustion,
    the forced transition and random rollbacks (including CONTENT -> THINKING).
    """
    import random

    import mlx.core as mx

    from vllm_mlx.constrained.thinking_processor import (
        ThinkingAwareLogitsProcessor,
    )

    class _FullWalk(ThinkingAwareLogitsProcessor):
        def _try_fast_sync(self, tokens, target_len):
            return False

    rng = random.Random(seed)
    alphabet = [1, 2, 3, 4, 100, 101, 102]
    seq = [7, 8, 100, 9, 101, 102, 10, 11]  # prompt replaying an old span
    fast = _thinking_proc(budget=rng.choice([0, 2, 5, 40]))
    ref = _thinking_proc(_FullWalk, budget=fast._thinking_token_budget)
    for _ in range(160):
        if len(seq) > 12 and rng.random() < 0.12:
            del seq[-rng.randint(1, min(6, len(seq) - 9)) :]  # rollback
        seq.append(rng.choice(alphabet))
        logits = mx.arange(128, dtype=mx.float32)
        out_fast = fast(mx.array(seq), logits)
        out_ref = ref(mx.array(seq), logits)
        assert fast.state == ref.state
        assert fast.thinking_tokens == ref.thinking_tokens
        assert mx.array_equal(out_fast, out_ref).item()


def test_129_content_phase_reads_no_token_values():
    """Once the reasoning closed (and no inner constraint), nothing the
    processor does depends on token values: no tolist(), so no GPU sync."""
    import mlx.core as mx

    from vllm_mlx.constrained.thinking_processor import Phase

    class _NoRead:
        def __init__(self, ids):
            self._ids = ids
            self.size = len(ids)

        def tolist(self):
            raise AssertionError("token values read in CONTENT")

        def __getitem__(self, key):
            raise AssertionError("token values read in CONTENT")

    proc = _thinking_proc()
    seq = [7, 8]
    proc(mx.array(seq), mx.zeros((128,)))  # first call = the prompt
    for tok in (100, 3, 101, 102):  # open, think, close
        seq.append(tok)
        proc(mx.array(seq), mx.zeros((128,)))
    assert proc.state == Phase.CONTENT
    for tok in range(20, 40):
        seq.append(tok)
        out = proc(_NoRead(list(seq)), mx.zeros((128,)))
        assert out[100].item() == float("-inf")  # think tags still masked


def test_129_rollback_inside_content_stays_in_content():
    """Found while building #129: the token that closed the reasoning got no
    snapshot, so a rollback to any CONTENT position restored the pre-close
    state - and then forced the end sequence again into the answer."""
    import mlx.core as mx

    from vllm_mlx.constrained.thinking_processor import Phase

    proc = _thinking_proc(budget=50)
    seq = [7, 8]
    proc(mx.array(seq), mx.zeros((128,)))
    for tok in (100, 3, 4, 101, 102, 20, 21, 22):  # think, close, answer
        seq.append(tok)
        proc(mx.array(seq), mx.zeros((128,)))
    assert proc.state == Phase.CONTENT

    seq[-2:] = [30]  # rewind two answer tokens, continue differently
    out = proc(mx.array(seq), mx.arange(128, dtype=mx.float32))

    assert proc.state == Phase.CONTENT
    assert out[30].item() == 30.0  # answer logits untouched, nothing forced


# ------------- #130 request-path hygiene: no dead template work, C-speed LCPs


@pytest.mark.parametrize("seed", range(6))
def test_130_common_prefix_len_matches_the_token_walk(seed):
    """The bisecting LCP must equal the plain walk for every divergence
    point, and stay right across list/tuple/array mixes (list == tuple is
    always False - a slice compare between them would silently say 0)."""
    import random

    import numpy as np

    from vllm_mlx.system_kv import common_prefix_len

    def walk(a, b):
        i = 0
        while i < min(len(a), len(b)) and a[i] == b[i]:
            i += 1
        return i

    rng = random.Random(seed)
    base = [rng.randrange(150_000) for _ in range(rng.choice([5, 300, 5000]))]
    points = {0, 1, 31, 32, 33, len(base) // 2, len(base) - 1, len(base)}
    for div in sorted(d for d in points if 0 <= d <= len(base)):
        other = base[:div] + [999_999] + base[div + 1 :] if div < len(base) else base[:]
        other = other[: rng.randint(div, len(other))] if rng.random() < 0.3 else other
        want = walk(base, other)
        for a, b in (
            (base, other),
            (tuple(base), tuple(other)),
            (base, tuple(other)),
            (np.array(base), other),
        ):
            assert common_prefix_len(a, b) == want


def test_130_ssd_shared_lookup_matches_upstream(tmp_path):
    """The fork index's numpy divergence point must return exactly what
    upstream's os.path.commonprefix version returns."""
    from vllm_mlx.ssd_cache import SSDIndex
    from vllm_mlx.system_kv_ssd import _SystemKVIndex

    shared = list(range(1000, 1400))
    chains = {
        "a": shared + list(range(5000, 5300)),
        "b": shared[:250] + list(range(6000, 6600)),
        "c": shared + list(range(7000, 7010)),
        "full": shared[:200],  # a full prefix of the query: excluded
    }
    query = tuple(shared + list(range(9000, 9100)))
    got = []
    for cls in (_SystemKVIndex, SSDIndex):
        d = tmp_path / cls.__name__
        d.mkdir()
        idx = cls(str(d))
        for name, toks in chains.items():
            idx.insert_entry(tuple(toks), f"{name}.dir", 1024, len(toks))
        got.append(idx.lookup_shared_prefix(query, limit=2))
    assert got[0] == got[1]
    assert [r["common_len"] for r in got[0]] == [400, 400]


def test_130_prefix_boundary_only_for_the_legacy_chunked_path():
    """Fork routes never set --chunked-prefill-tokens, so the boundary
    (two extra template renders + encodes on the event loop) is dead work."""
    import inspect

    from vllm_mlx.engine.batched import BatchedEngine

    src = inspect.getsource(BatchedEngine.stream_chat)
    call = src.index("self._compute_prefix_boundary(")
    guard = src.rfind("chunked_prefill_tokens", 0, call)
    assert guard != -1 and call - guard < 400
# ------------- #131 admission order: shortest-prefill-first with aging + re-match


def _sjf_queue(monkeypatch, order="sjf", **env):
    """A scheduler stand-in: real BatchedSystemKV, a waiting deque, and a
    co-batch gate that defers anything deeper than 10K uncached tokens."""
    import time

    monkeypatch.setenv("VLLM_MLX_BATCHED_ADMISSION_ORDER", order)
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    kv = BatchedSystemKV(_FakeModel())
    monkeypatch.setattr(
        bkv,
        "should_defer_cobatch",
        lambda sched, req: bkv._uncached_tokens(req) > 10_000,
    )
    sched = SimpleNamespace(hybrid_kv=kv, waiting=deque(), running={})

    def add(rid, n, age=0.0):
        req = _queued(rid, list(range(n)))
        req.arrival_time = time.time() - age
        sched.waiting.append(req)
        return req

    return sched, kv, add


def test_131_fcfs_default_still_blocks_behind_a_deferred_head(monkeypatch):
    sched, kv, add = _sjf_queue(monkeypatch, order="fcfs")
    sched.running["busy"] = object()
    deep, short = add("deep", 60_000, age=5), add("short", 800)

    assert bkv.next_admission(sched) is None
    assert list(sched.waiting) == [deep, short]  # head kept, nothing reordered


def test_131_sjf_admits_past_a_deferred_deep_head(monkeypatch):
    """Fork issue #44: one deep cold request behind the KV budget held every
    short / cache-hit request behind it (2026-09-17: median TTFT 137 s for a
    ~15 s median prefill)."""
    sched, kv, add = _sjf_queue(monkeypatch)
    sched.running["busy"] = object()
    deep, short = add("deep", 60_000, age=5), add("short", 800)

    assert bkv.next_admission(sched) is short
    assert list(sched.waiting) == [deep] and kv.sjf_reorders == 1
    assert bkv.next_admission(sched) is None  # deep still deferred, still queued


def test_131_sjf_runs_the_shortest_first_when_idle(monkeypatch):
    sched, kv, add = _sjf_queue(monkeypatch)
    add("deep", 60_000, age=2)
    mid = add("mid", 5_000, age=1)
    add("tiny-but-cached", 9_000).remaining_tokens = list(range(40))

    first = bkv.next_admission(sched)

    assert first.request_id == "tiny-but-cached"  # ranks by UNCACHED tokens
    assert bkv.next_admission(sched) is mid


def test_131_aging_lets_a_long_waiter_overtake(monkeypatch):
    sched, kv, add = _sjf_queue(monkeypatch, VLLM_MLX_BATCHED_SJF_AGING_TOK_PER_S=100)
    old = add("old", 6_000, age=60)  # 6,000 - 100 x 60 = 0
    add("new", 1_000)

    assert bkv.next_admission(sched) is old


def test_131_the_oldest_past_max_wait_holds_the_line(monkeypatch):
    """No starvation: once the oldest has waited SJF_MAX_WAIT_S nobody else
    is admitted, so the running set drains and it gets its seat."""
    sched, kv, add = _sjf_queue(monkeypatch, VLLM_MLX_BATCHED_SJF_MAX_WAIT_S=120)
    sched.running["busy"] = object()
    starving = add("starving", 60_000, age=130)
    add("short", 800)

    assert bkv.next_admission(sched) is None  # short waits too
    assert kv.sjf_holds == 1 and sched.waiting[0] is starving
    sched.running.clear()
    assert bkv.next_admission(sched) is starving  # alone -> never deferred


def test_131_a_miss_is_matched_again_at_admission(monkeypatch):
    """Fork issue #46(a): a follower that missed at enqueue (its leader was
    still prefilling) and waited behind the budget prefilled cold although
    the leader's entry had landed meanwhile."""
    kv = BatchedSystemKV(_FakeModel())
    follower = _queued("follower", GROWN)
    bkv.fetch_for_request(kv, follower)
    assert follower.cache_hit_type == "miss"
    before = (kv.hits, kv.misses)

    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), follower)
    assert follower.cache_hit_type == "miss"  # still nothing: no counters moved
    assert (kv.hits, kv.misses) == before and kv.admission_rematches == 0

    kv.store("leader", TOKENS, _donor_at(len(TOKENS)))  # the leader finishes
    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), follower)

    assert follower.cache_hit_type == "system_kv"
    assert follower.cached_tokens > 0 and follower.prompt_cache is not None
    assert follower.remaining_tokens == GROWN[follower.cached_tokens :]
    assert kv.admission_rematches == 1


def test_131_schedule_waiting_uses_the_admission_hook(monkeypatch):
    """The real _schedule_waiting must go through next_admission (a rebase
    that restores the inline popleft/appendleft silently drops #131)."""
    import inspect

    from vllm_mlx.scheduler import Scheduler

    src = inspect.getsource(Scheduler._schedule_waiting)
    assert "_batched_kv.next_admission(self)" in src
    assert "self.waiting.popleft()" not in src


# ------------- #132 the end-of-system checkpoint is pinned (port of fork PR #37)

_SYS600 = list(_MARK) + list(range(1000, 1597))  # 600-token system message


def _deep_chain(turns=12, turn_len=2100):
    toks = list(_SYS600)
    for t in range(turns):
        start = 10_000 * (t + 1)
        toks += list(_MARK) + list(range(start, start + turn_len - 3))
    return toks


def _prefill_cold(kv, rid, tokens):
    kv.boundary_marker_ids = lambda *_a: (_MARK,)
    request = SimpleNamespace(request_id=rid, cached_tokens=0, prompt="<rendered>")
    generator = MagicMock()
    bkv.insert_segmented(kv, generator, request, tokens, {})
    ([segments],), _kw = generator.insert_segments.call_args
    end = 0
    for seg in segments[:-1]:
        end += len(seg)
        kv.capture_segment(rid, end, _donor_at(end))
    kv.store(rid, tokens, _donor_at(len(tokens)))


def test_132_short_system_prompt_survives_a_deep_chain_thinning():
    """#126 placed the end-of-system checkpoint, but as the ladder's lowest
    boundary it has the smallest gap, so thinning dropped it FIRST once a
    deep chain filled the 8 slots - and a new session sharing only the
    system prompt restored nothing again."""
    kv = BatchedSystemKV(_FakeModel())
    _prefill_cold(kv, "deep", _deep_chain())

    [entry] = kv._entries.values()
    assert len(entry["checkpoints"]) == kv.ckpt_capacity  # the ladder was thinned
    assert [cp["pos"] for cp in entry["checkpoints"] if cp.get("anchor")] == [600]
    assert kv.stats()["anchor_cuts"] == 1
    new_session = _SYS600 + list(_MARK) + list(range(90_000, 90_500))
    assert kv.peek(new_session, touch=False) == 600
    # (#132) per-request bookkeeping is released at store - it leaked before
    assert "deep" not in kv._boundary_pos and "deep" not in kv._anchor_pos


def test_132_the_anchor_survives_an_ssd_round_trip(monkeypatch, tmp_path):
    from tests.test_batched_system_kv import _make_ssd_cache

    writer = _make_ssd_cache(monkeypatch, tmp_path)
    _prefill_cold(writer, "deep", _deep_chain())
    writer.close()

    store = _make_ssd_cache(monkeypatch, tmp_path)._ssd
    [row] = store._index.all_entries()
    loaded = store.read_entry(tuple(_deep_chain()), row["file_path"])
    assert [cp["pos"] for cp in loaded["checkpoints"] if cp.get("anchor")] == [600]
    assert any(cp.get("boundary") for cp in loaded["checkpoints"])
    store.close()


def test_132_thinning_never_evicts_the_anchor():
    from vllm_mlx.system_kv import append_checkpoint, thin_checkpoints

    cps = [{"pos": 600, "states": {}, "metas": {}, "boundary": True, "anchor": True}]
    cps += [
        {"pos": p, "states": {}, "metas": {}, "boundary": True}
        for p in (2700, 4800, 6900, 9000)
    ]
    assert [c["pos"] for c in thin_checkpoints(cps, 4)] == [600, 4800, 6900, 9000]
    out = append_checkpoint([], 600, {}, {}, capacity=8, boundary=True, anchor=True)
    out = append_checkpoint(out, 900, {}, {}, capacity=8)
    assert out[0]["anchor"] is True and "anchor" not in out[1]


# ------------- #133 the thinking processor is fed host-side tokens (no per-step sync)


def _counting_processor(**kw):
    from vllm_mlx.constrained.thinking_processor import ThinkingAwareLogitsProcessor

    class _Counting(ThinkingAwareLogitsProcessor):
        syncs = 0

        def _sync_to_tokens(self, tokens):
            type(self).syncs += 1
            return super()._sync_to_tokens(tokens)

    return _Counting(
        start_token_ids=[100], end_token_ids=[101, 102], vocab_size=128, **kw
    )


def _simulate_mlx_lm(proc, budget_seed, steps=150):
    """Drive a processor the way mlx-lm's GenerationBatch does: each step it
    sees the full sequence whose newest token is still lazy; the scheduler
    feeds that token (note_generated) after the step. Returns the per-step
    outputs and the reference processor's (synchronous, never fed)."""
    import random

    import mlx.core as mx

    from vllm_mlx.constrained.thinking_processor import (
        ThinkingAwareLogitsProcessor,
    )

    rng = random.Random(budget_seed)
    ref = ThinkingAwareLogitsProcessor(
        start_token_ids=[100],
        end_token_ids=[101, 102],
        thinking_token_budget=proc._thinking_token_budget,
        vocab_size=128,
    )
    seq = [7, 8, 9]
    pending = None
    for _ in range(steps):
        # separate objects: the processors mask logits IN PLACE, so a shared
        # array would make the reference's mask show up in the fast output
        base = [float(i % 7) for i in range(128)]
        out_fast = proc(mx.array(seq), mx.array(base))
        out_ref = ref(mx.array(seq), mx.array(base))
        assert mx.array_equal(out_fast, out_ref).item(), (len(seq), ref.state)
        assert proc.state == ref.state or pending is not None
        if pending is not None:
            proc.note_generated(pending)
        allowed = [
            i for i in (1, 2, 3, 100, 101, 102) if out_ref[i].item() > float("-inf")
        ]
        allowed = allowed or [int(mx.argmax(out_ref).item())]
        nxt = rng.choice(allowed + [101, 102] if 101 in allowed else allowed)
        seq.append(nxt)
        pending = nxt
    return proc, ref, type(proc).syncs


@pytest.mark.parametrize(
    "seed,budget", [(s, b) for s in range(4) for b in (0, 3, 8, 60)]
)
def test_133_fed_processor_is_identical_to_the_synchronous_one(seed, budget):
    """Fork issue #54 remainder: reading ``tokens`` every step forced the CPU
    to wait for the previous sample before queueing the next step (~3.4 %
    decode). The fed processor must return byte-identical logits and reach
    identical states - through think open/close, budget exhaustion and the
    forced end sequence."""
    proc = _counting_processor(thinking_token_budget=budget)
    proc, ref, syncs = _simulate_mlx_lm(proc, seed)
    assert proc.thinking_tokens == ref.thinking_tokens


def test_133_a_long_think_reads_the_gpu_only_near_the_budget():
    """With a budget far away the fed processor never reads ``tokens``."""
    import mlx.core as mx

    from vllm_mlx.constrained.thinking_processor import Phase

    proc = _counting_processor(thinking_token_budget=10_000, prompt_has_think_tag=True)
    seq = [7, 8, 9]
    pending = None
    for i in range(200):
        proc(mx.array(seq), mx.zeros((128,)))
        if pending is not None:
            proc.note_generated(pending)
        seq.append(3)
        pending = 3
    assert proc.state == Phase.THINKING and proc.thinking_tokens == 199
    assert type(proc).syncs <= 2  # the prompt call and the first unfed step


def test_133_a_rescheduled_request_gets_the_lagged_path_back():
    """Cache-corruption recovery restarts a request from its prompt with the
    SAME processor. The sync rollback must re-anchor the feed count, or every
    later fed token lands at the wrong position and each step syncs."""
    import mlx.core as mx

    proc = _counting_processor(thinking_token_budget=10_000, prompt_has_think_tag=True)
    for _run in range(2):  # first run, then the restart
        seq, pending = [7, 8, 9], None
        for _ in range(50):
            proc(mx.array(seq), mx.zeros((128,)))
            if pending is not None:
                proc.note_generated(pending)
            seq.append(3)
            pending = 3
        if _run == 0:
            syncs_before_restart = type(proc).syncs
    assert type(proc).syncs - syncs_before_restart <= 2


_HARMONY_DELTAS = (
    "<|channel|>analysis<|message|>",
    "We need to answer.",
    "<|end|><|start|>assistant<|channel|>final<|message|>",
    "Red",
    "<|return|>",
)


@pytest.mark.anyio
@pytest.mark.parametrize("parser_name", ["harmony", "gpt_oss"])
async def test_118_harmony_thinking_off_stream_keeps_analysis_out(parser_name):
    """#118: upstream #610's thinking-off latch engages only on a parser's
    explicit ``start_token``/``end_token``. The channel-format parsers had
    none, so with thinking off gpt-oss streamed its analysis channel into
    ``content`` ("analysisWe need to answer...assistantfinalRed", seen live
    after the 2026-10-04 rebase retired #27's always-run parser).
    """
    import json as _json
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import vllm_mlx.server as srv
    from vllm_mlx.reasoning import get_parser

    async def fake_stream_chat(messages, **kwargs):
        last = len(_HARMONY_DELTAS) - 1
        for i, piece in enumerate(_HARMONY_DELTAS):
            yield SimpleNamespace(
                new_text=piece,
                prompt_tokens=4,
                completion_tokens=i + 1,
                finished=i == last,
                finish_reason="stop" if i == last else None,
            )

    request = srv.ChatCompletionRequest(
        model="test-model",
        messages=[srv.Message(role="user", content="Name a colour.")],
        max_tokens=16,
    )
    saved = (srv._reasoning_parser, srv._model_name)
    srv._reasoning_parser, srv._model_name = get_parser(parser_name)(), "test-model"
    try:
        body = "".join(
            [
                c
                async for c in srv.stream_chat_completion(
                    MagicMock(stream_chat=fake_stream_chat),
                    request.messages,
                    request,
                    chat_template_kwargs={"enable_thinking": False},
                )
            ]
        )
    finally:
        srv._reasoning_parser, srv._model_name = saved

    content = reasoning = ""
    for line in body.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        for choice in _json.loads(line[len("data: ") :]).get("choices", []):
            delta = choice.get("delta", {})
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning") or ""
    assert content == "Red"
    assert reasoning == ""


@pytest.mark.parametrize("parser_name", ["harmony", "gpt_oss"])
@pytest.mark.parametrize(
    "tail", ["<|return|>", "", "<|end|>"], ids=["return", "eos-stripped", "end"]
)
def test_118_harmony_final_channel_survives_stripped_eos(parser_name, tail):
    """#118: the engines stop ON <|return|> and drop it from the text, so the
    final channel must close at end of text too — the harmony parser required
    the token and returned content=None for every non-stream gpt-oss reply.
    """
    from vllm_mlx.reasoning import get_parser

    text = (
        "<|channel|>analysis<|message|>Think.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>42" + tail
    )
    reasoning, content = get_parser(parser_name)().extract_reasoning(text)
    assert reasoning == "Think."
    assert content == "42"


def test_136_images_hash_is_order_sensitive():
    """#136: both image-set hashes are order-sensitive. Upstream #726 fixes
    only ``mllm_cache``; the production pixel cache (batched MLLM path) uses
    ``vision_embedding_cache``'s own copy — a rebase that takes upstream's
    file brings ``sorted`` back and reordered images hit each other's pixels.
    """
    from vllm_mlx.mllm_cache import compute_images_hash as simple_hash
    from vllm_mlx.vision_embedding_cache import compute_images_hash as batched_hash

    for h in (simple_hash, batched_hash):
        assert h(["img-a", "img-b"]) != h(["img-b", "img-a"])


# ------------- #140 the SSD ladder leaves out dead and clustered checkpoints


def test_140_spill_drops_the_tip_and_the_end_of_prompt_cluster(monkeypatch, tmp_path):
    """#140: 31 of the Studio's 167 GB of spills were checkpoints no restore
    needs - one AT the entry's length (``select_restore_pos`` restores a
    fully shared chain from the snapshot) and the 1-7-token end-of-prompt
    cluster. The disk ladder keeps the earliest of the cluster; every restore
    still lands, at most ``min_gap - 1`` tokens earlier."""
    from tests.test_batched_system_kv import _make_ssd_cache

    n = len(TOKENS)
    kv1 = _make_ssd_cache(monkeypatch, tmp_path)
    kv1.note_scheduled("r1", 0)
    for pos in (448, n - 7, n - 1, n):
        kv1.capture_segment("r1", pos, _donor_at(pos))
    kv1.store("r1", TOKENS, _donor_at(n))
    kv1.close()
    [resident] = kv1._entries.values()
    assert [cp["pos"] for cp in resident["checkpoints"]][-2:] == [n - 1, n]

    kv2 = _make_ssd_cache(monkeypatch, tmp_path)
    [row] = kv2._ssd._index.all_entries()
    on_disk = kv2._ssd.read_meta(row["file_path"])["checkpoints"]
    assert [cp["pos"] for cp in on_disk] == [448, n - 7]

    resend = kv2.check_ssd(TOKENS)
    assert kv2.promote_ssd(resend) is True
    assert kv2.fetch(TOKENS)[2] == n - 7  # was n - 1: 6 more tokens prefilled
    assert kv2.fetch(TOKENS + [7, 8])[2] == n  # the snapshot, as before
    assert kv2.fetch(TOKENS[:600] + [1, 2, 3])[2] == 448
    kv2.close()


def test_140_prune_keeps_the_earliest_and_carries_its_neighbours_flags():
    from vllm_mlx.system_kv_ssd import prune_spill_ladder

    late = {"pos": 905, "states": {}, "metas": {}, "boundary": True, "anchor": True}
    ladder = [
        {"pos": 100, "states": {}, "metas": {}},
        {"pos": 900, "states": {}, "metas": {}},
        late,
        {"pos": 1000, "states": {}, "metas": {}},  # == num_tokens: dead
    ]
    kept, pruned = prune_spill_ladder(ladder, 1000, 16)
    assert [cp["pos"] for cp in kept] == [100, 900]
    assert kept[1].get("boundary") and kept[1].get("anchor")
    assert "boundary" not in ladder[1]  # the resident ladder is not mutated
    assert [cp["pos"] for cp in pruned] == [905, 1000]
    # min_gap 0 keeps the cluster; the tip is dead either way
    kept, _ = prune_spill_ladder(ladder, 1000, 0)
    assert [cp["pos"] for cp in kept] == [100, 900, 905]


def test_140_min_gap_env_kill_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_CKPT_MIN_GAP", "0")
    assert SystemKVSSDConfig(cache_dir=str(tmp_path)).ckpt_min_gap == 0
    monkeypatch.delenv("VLLM_MLX_SSD_SYSTEM_KV_CKPT_MIN_GAP")
    assert SystemKVSSDConfig(cache_dir=str(tmp_path)).ckpt_min_gap == 16


# ------------- #141 XML tool-call parameters keep their whitespace

_XML_EDIT = (
    "<tool_call>\n<function=edit>\n<parameter=filePath>\n/a.py\n</parameter>\n"
    "<parameter=oldString>\n    return x\n\n</parameter>\n"
    "<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>"
)


@pytest.mark.parametrize("name", ["hermes", "auto", "nemotron"])
def test_141_xml_parameter_keeps_indentation_and_trailing_newline(name):
    """#141: hermes/auto/nemotron matched ``\\s*(.*?)\\s*`` and stripped, so an
    ``edit`` oldString lost the indentation and trailing newline it must match
    (found via upstream #808, which fixed only ``qwen_tool_parser``)."""
    from vllm_mlx.tool_parsers import ToolParserManager

    parser = ToolParserManager.get_tool_parser(name)(None)
    result = parser.extract_tool_calls(_XML_EDIT, None)
    args = json.loads(result.tool_calls[0]["arguments"])
    assert args["oldString"] == "    return x\n"
    assert args["filePath"] == "/a.py"  # only the framing newlines go


def test_141_hermes_streaming_keeps_the_whitespace_too():
    from vllm_mlx.tool_parsers import ToolParserManager

    parser = ToolParserManager.get_tool_parser("hermes")(None)
    text, calls = "", []
    for i in range(0, len(_XML_EDIT), 7):
        prev, text = text, _XML_EDIT[: i + 7]
        r = parser.extract_tool_calls_streaming(prev, text, text[len(prev) :])
        if r and r.get("tool_calls"):
            calls += r["tool_calls"]
    args = json.loads(calls[-1]["function"]["arguments"])
    assert args["oldString"] == "    return x\n"


def test_141_strip_param_framing_edges():
    from vllm_mlx.tool_parsers.param_framing import strip_param_framing as f

    assert f("\nx\n") == "x"
    assert f("x") == "x"  # unframed short values untouched
    assert f("\n\n  a\n\n") == "\n  a\n"  # one per side, the rest is data
    assert f("\n") == "\n" and f("\n\n") == ""
    assert f("\n  b") == "  b"  # framing on one side only


# ------------- #30 vs upstream #780: --text-only wins over config.json routing


def test_30_text_only_wins_over_config_json_vlm_route(tmp_path, monkeypatch):
    """Upstream #780 routes from the resolved snapshot's config.json, so a
    checkpoint with ``vision_config`` (Qwen3.8, gemma-4, ...) now arrives with
    ``force_mllm=True``. The whole text fleet runs ``--text-only``: if the
    rebase loses #30's override, every text route silently moves onto the
    MLLM path. Pins both halves: the CLI decision and the engine gate."""
    from vllm_mlx import cli, server
    from vllm_mlx.engine.batched import BatchedEngine
    from vllm_mlx.utils import download

    from tests.test_cli import _serve_args

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "vision_config": {"depth": 27}})
    )
    loaded = {}
    monkeypatch.setattr(download, "ensure_model_downloaded", lambda *a, **k: snap)
    monkeypatch.setattr(server, "load_model", lambda *a, **k: loaded.update(k))
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)

    args = _serve_args(model="mlx-community/Qwen3.8-27B-4bit")
    args.text_only = True
    cli.serve_command(args)
    assert loaded["force_text_only"] is True
    assert loaded["force_mllm"] is False

    engine = BatchedEngine(
        "mlx-community/Qwen3.8-27B-4bit",
        model_path=str(snap),
        force_mllm=True,
        force_text_only=True,
    )
    assert engine._is_mllm is False


# ------------- #142 vision phase B: image requests are keyed on content


def test_142_image_requests_never_alias_and_same_image_hits(tmp_path):
    """#142: with the media prefix cache ON, a different image behind
    byte-identical token ids must miss, the same image must hit, and the
    continuation runs on REAL ids. A rebase that takes upstream's token-only
    ``_prefix_cache_lookup`` (or drops the key mapping) brings back the
    cross-image aliasing #56 fixed by turning caching off."""
    from tests.test_fork_142_media_prefix_cache import (
        IDS,
        _finish,
        _generator,
        _PrefixDict,
        _req,
    )

    cat, dog = tmp_path / "cat.png", tmp_path / "dog.png"
    cat.write_bytes(b"cat")
    dog.write_bytes(b"dog")
    gen = _generator(_PrefixDict())
    _finish(gen, _req(1, IDS, images=[str(cat)]))
    assert gen._prefix_cache_lookup(_req(2, IDS, images=[str(dog)]))[:2] == (None, None)
    kv, remaining, _ = gen._prefix_cache_lookup(_req(3, IDS + [9], images=[str(cat)]))
    assert kv == "kv1" and remaining == [9]


# ------------- #143 persisted prefix-cache dirs are garbage-collected on save


def test_143_save_to_disk_runs_the_disk_gc(tmp_path):
    """#143: upstream's save_to_disk never deletes; a rebase that takes its
    version drops the GC call and stale provenance subdirs (one per mlx
    bump) accumulate again."""
    import inspect

    from vllm_mlx.memory_cache import MemoryAwarePrefixCache

    assert "gc_prefix_cache_dir(cache_dir, self._provenance_hash)" in inspect.getsource(
        MemoryAwarePrefixCache.save_to_disk
    )
    assert "gc_prefix_cache_dir(" in inspect.getsource(
        MemoryAwarePrefixCache.load_from_disk
    )

def test_138_commit_prepared_exempts_hybrid_prefixes():
    """#138 (upstream #770): the hybrid exemption lives in commit_prepared,
    so the MLLM publish path keeps strict prefixes even with the DEFAULT
    evict_prefixes=True. Upstream's version guards a store() that predates
    the prepare/commit split; a rebase taking it verbatim drops this."""
    from tests.test_fork_138_mllm_prefix_eviction import _cache, _hybrid

    cache = _cache()
    assert cache.commit_prepared(cache.prepare_store([1, 2, 3], _hybrid()))
    assert cache.commit_prepared(cache.prepare_store([1, 2, 3, 4], _hybrid()))
    assert [1, 2, 3] in cache


def test_138_refreshed_hybrid_prefix_is_not_a_superseded_victim():
    """#138: upstream #766 as proposed evicts ANY strictly-extended prefix
    first; for a hybrid cache the extension cannot be rewound, so a prefix
    used after its extension (a shared system prefix) must fall back to
    plain LRU. A rebase onto a merged #766 must keep the recency guard."""
    from tests.test_fork_138_mllm_prefix_eviction import _cache, _hybrid

    cache = _cache(max_entries=3)
    assert cache.store([9, 9], _hybrid())
    assert cache.store([1, 2, 3], _hybrid())
    assert cache.store([1, 2, 3, 4], _hybrid())
    assert cache.store([1, 2, 3], _hybrid())  # refresh S after S+A
    cache._evict_lru()
    assert [1, 2, 3] in cache
    assert [9, 9] not in cache


# ------------- #144 a truncated model-opened <think> is reasoning, non-stream too


def test_144_truncated_model_opened_think_is_reasoning_not_content():
    """#144: Qwen3-14B opens <think> itself; cut off by max_tokens before
    </think>, the non-stream parser returned the raw '<think>...' as content
    (accounting-sro's classifier is non-stream). Streaming already said
    reasoning; #121 covered only the template-opened (implicit) case."""
    from vllm_mlx.reasoning.qwen3_parser import Qwen3ReasoningParser

    p = Qwen3ReasoningParser()
    assert p.extract_reasoning("<think>\nOkay, so I need to figure out if 91") == (
        "Okay, so I need to figure out if 91",
        None,
    )
    assert p.extract_reasoning("  \n<think>partial") == ("partial", None)
    # a <think> mentioned mid-answer, never closed, is still content
    text = "Wrap your notes in a <think> tag like this."
    assert p.extract_reasoning(text) == (None, text)
    # complete and tag-free outputs unchanged
    assert p.extract_reasoning("<think>r</think>answer") == ("r", "answer")
    assert p.extract_reasoning("plain answer") == (None, "plain answer")


def test_137_system_kv_restores_never_share_a_writable_buffer():
    """#137: a system-KV snapshot restored into two caches must leave each
    with its OWN buffer. Post-mlx-lm#1778 ``KVCache.state`` is the live,
    over-allocated buffer; a snapshot taken from it natively makes both
    restored caches write their next token into the same array. The stack
    reads/writes through ``cache_state_compat`` (sliced legacy view), on
    either mlx-lm.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    from vllm_mlx.system_kv import apply_snapshot_states, capture_snapshot_meta

    donor = KVCache()
    ones = mx.ones((1, 1, 3, 4))
    donor.update_and_fetch(ones, ones)
    snap = [legacy_state(donor)]
    meta = capture_snapshot_meta([donor])
    a, b = [KVCache()], [KVCache()]
    apply_snapshot_states(a, snap, meta)
    apply_snapshot_states(b, snap, meta)
    a[0].update_and_fetch(mx.full((1, 1, 1, 4), 7.0), mx.full((1, 1, 1, 4), 7.0))
    b[0].update_and_fetch(mx.full((1, 1, 1, 4), 9.0), mx.full((1, 1, 1, 4), 9.0))
    assert float(legacy_state(a[0])[0][0, 0, 3, 0].item()) == 7.0
    assert float(legacy_state(b[0])[0][0, 0, 3, 0].item()) == 9.0


# ------------- #145 harmony keeps its own system block under a caller system


def test_145_caller_system_message_does_not_replace_harmony_system_block():
    """#145: upstream #581's render_messages REPLACED harmony's SystemContent
    with the caller's system text, dropping the channel rules + reasoning
    effort; gpt-oss then wrote ``<|channel|>functions.X`` headers (~1/3 of
    forced tool calls failed). A rebase onto upstream's version undoes it."""
    pytest.importorskip("openai_harmony")
    from vllm_mlx.utils.harmony_render import render_messages

    tools = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    prompt = render_messages(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "u"}],
        tools=tools,
        reasoning_effort="high",
    )
    system = prompt.split("<|start|>developer", 1)[0]
    assert "Reasoning: high" in system and "commentary channel" in system
    # the caller text is the identity, not an extra "You are ChatGPT" rival
    assert system.startswith("<|start|>system<|message|>SYS\n")


# ------------- #146 harmony header variants gpt-oss writes for real calls


def test_146_harmony_header_variants_are_tool_calls():
    """#146: harmony_tool_parser.py was byte-identical to upstream; a rebase
    taking upstream's pattern drops these two live gpt-oss-20b header forms
    (bare ``code`` content type, repeated commentary channel) back to text."""
    from vllm_mlx.tool_parsers.harmony_tool_parser import HarmonyToolParser

    p = HarmonyToolParser(None)
    for text in (
        '<|channel|>commentary to=functions.f code<|message|>{"a": 1}',
        "<|channel|>commentary to=functions.f<|channel|>commentary "
        '<|constrain|>json<|message|>{"a": 1}',
    ):
        r = p.extract_tool_calls(text)
        assert r.tools_called and r.tool_calls[0]["name"] == "f", text


# ------- #150 the solo guard prices the lazy restore and the chunk's scores


def _solo_scheduler(kv, step=2048):
    return SimpleNamespace(
        hybrid_kv=kv, running={}, config=SimpleNamespace(prefill_step_size=step)
    )


def test_150_solo_guard_prices_the_lazy_restore_it_admits(monkeypatch):
    """Since LAZY_RESTORE (#106) the restored prefix is NOT inside ``active``
    when the guard runs: materialize_pending_restore builds it right after.
    2026-10-23 (infra #847): 51.7 GB active, a 1,356-token chunk at 68.8K,
    its 4.6 GB restore unpriced -> projected 60.4 < 61.2, admitted untouched,
    Metal OOM. Here: 40 active + 6 KV + 10 transient = 56 would pass; with
    the 50 MB restore priced it is 106 > 95 -> one entry shed -> 86 fits."""
    kv = _solo_kv(monkeypatch, base_mb=20)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    pending = _queued("p", range(900))
    pending.cache_hit_type = "system_kv_pending"
    pending.cached_tokens = 800  # 800 x 64 KiB still to be materialised
    pending.remaining_tokens = list(range(100))

    assert bkv.solo_prefill_verdict(_solo_scheduler(kv), pending) is None

    assert kv.solo_relief_passes == 1 and kv.solo_rejections == 0
    assert kv.stats()["entry_count"] == 0


def test_150_chunk_transient_scales_with_chunk_and_context(monkeypatch):
    kv = _solo_kv(monkeypatch, base_mb=20)
    kv.attn_geometry = (24, 4, 256)
    kv.score_bytes_per_pair = 2.0
    # the 2026-10-23 step: measured 4.48 GB on mlx 0.32.3 and 0.32.4
    assert kv.chunk_transient_bytes(1356, 68846, 2048) == 24 * 1356 * 68846 * 2
    # a cold deep prompt is chunked: the step caps the query side
    assert kv.chunk_transient_bytes(76088, 91512, 2048) == 24 * 2048 * 91512 * 2
    # a prompt shorter than the chunk attends over the chunk
    assert kv.chunk_transient_bytes(300, 0, 2048) == 24 * 300 * 300 * 2
    # fused path (probe said 0), unknown geometry, nothing to prefill -> 0
    kv.score_bytes_per_pair = 0.0
    assert kv.chunk_transient_bytes(1356, 68846, 2048) == 0.0
    kv.score_bytes_per_pair = 2.0
    kv.attn_geometry = None
    assert kv.chunk_transient_bytes(1356, 68846, 2048) == 0.0
    kv.attn_geometry = (24, 4, 256)
    assert kv.chunk_transient_bytes(0, 68846, 2048) == 0.0


def test_150_solo_guard_prices_the_chunks_attention_scores(monkeypatch):
    """The transient was a constant calibrated at shallow context (+6.7 GB);
    at head_dim 256 it is heads x chunk x context x 2 B. The same 100-token
    chunk is harmless on a short prompt and worth shedding for at the end of
    a 10,000-token chain (24 x 100 x 10,000 x 2 = 48 MB in the mocked scale);
    a smaller prefill step bounds it (24 x 50 x 10,000 x 2 = 24 MB fits)."""
    kv = _solo_kv(monkeypatch, base_mb=20)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.attn_geometry = (24, 4, 256)
    kv.score_bytes_per_pair = 2.0
    warm = _queued("w", range(10_000))
    warm.cache_hit_type = "system_kv"  # eager restore: already inside active
    warm.remaining_tokens = list(range(100))

    short = _queued("s", range(100))
    short.remaining_tokens = list(range(100))
    assert bkv.solo_prefill_verdict(_solo_scheduler(kv), short) is None
    assert kv.solo_relief_passes == 0 and kv.stats()["entry_count"] == 1

    assert bkv.solo_prefill_verdict(_solo_scheduler(kv, step=50), warm) is None
    assert kv.solo_relief_passes == 0 and kv.stats()["entry_count"] == 1

    # 40 + 6 KV + 10 transient + 48 scores = 104 > 95 -> shed one -> 84 fits
    assert bkv.solo_prefill_verdict(_solo_scheduler(kv), warm) is None
    assert kv.solo_relief_passes == 1 and kv.solo_rejections == 0
    assert kv.stats()["entry_count"] == 0


def test_150_gate4_prices_the_new_rows_attention_scores(monkeypatch):
    """Co-batch admission (#106 gate 4) gets the same term: the 09-17 replay
    needed one shed; with 16.8 MB of scores on top it needs two."""
    kv = _projected_kv(monkeypatch, base_mb=20)
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT)))
    _charge_entries(kv)
    kv.attn_geometry = (24, 4, 256)
    kv.score_bytes_per_pair = 20.0  # 24 x 50 x 700 x 20 = 16.8 MB
    scheduler, candidate = _replay_0917(kv)
    scheduler.config = SimpleNamespace(prefill_step_size=2048)

    assert bkv.should_defer_cobatch(scheduler, candidate) is False

    assert kv.stats()["entry_count"] == 0  # both shed, admitted with room made
    assert kv.projected_relief_passes == 1 and kv.projected_defers == 0


def test_150_attention_geometry_is_read_from_model_args(monkeypatch):
    monkeypatch.delenv("VLLM_MLX_BATCHED_ATTN_GEOMETRY", raising=False)
    vlm_shaped = SimpleNamespace(
        args=SimpleNamespace(
            text_config={
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "hidden_size": 5120,
            }
        )
    )
    assert bkv._attention_geometry(vlm_shaped) == (24, 4, 256)
    flat = SimpleNamespace(
        args=SimpleNamespace(
            num_attention_heads=64, num_key_value_heads=8, hidden_size=4096
        )
    )
    assert bkv._attention_geometry(flat) == (64, 8, 64)
    assert bkv._attention_geometry(_FakeModel()) is None
    # unknown geometry -> no probe, no term, nothing priced
    monkeypatch.setenv("VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB", "8")
    kv = BatchedSystemKV(_FakeModel())
    assert kv.score_bytes_per_pair == 0.0
    assert kv.chunk_transient_bytes(1356, 68846, 2048) == 0.0
    monkeypatch.setenv("VLLM_MLX_BATCHED_ATTN_GEOMETRY", "24,4,256")
    assert bkv._attention_geometry(_FakeModel()) == (24, 4, 256)
    monkeypatch.setenv("VLLM_MLX_BATCHED_SCORE_BYTES_PER_PAIR", "0")
    kv = BatchedSystemKV(_FakeModel())
    assert kv.attn_geometry == (24, 4, 256) and kv.score_bytes_per_pair == 0.0


def test_150_probe_predicts_the_measured_transient():
    """The coefficient is measured on this mlx build, not assumed: at
    head_dim 256 the probe's number predicts a differently shaped call
    within 25%; at head_dim 128 the fused kernel serves it and it reads 0."""
    import mlx.core as mx

    if not mx.metal.is_available():
        pytest.skip("probe needs Metal")
    assert bkv._probe_score_bytes_per_pair((24, 4, 128)) == 0.0
    per = bkv._probe_score_bytes_per_pair((24, 4, 256))
    assert per > 0.5

    heads, kv_heads, head_dim, q_len, kv_len = 24, 4, 256, 1356, 16384
    q = mx.random.normal((1, heads, q_len, head_dim)).astype(mx.bfloat16)
    k = mx.random.normal((1, kv_heads, kv_len, head_dim)).astype(mx.bfloat16)
    v = mx.random.normal((1, kv_heads, kv_len, head_dim)).astype(mx.bfloat16)
    rows = mx.arange(kv_len - q_len, kv_len)[:, None]
    mask = (mx.arange(kv_len)[None] <= rows)[None, None]
    mx.eval(q, k, v, mask)
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask=mask)
    mx.eval(out)
    measured = mx.get_peak_memory() - base
    predicted = heads * q_len * kv_len * per
    assert abs(measured - predicted) / predicted < 0.25, (measured, predicted)


def test_149_a_grown_store_does_not_pin_the_finished_row():
    """#37 stored the grown delta as ``k[..., prefix:, :]`` — an mx VIEW,
    which keeps the finished row's whole buffer alive however small its own
    nbytes. On the 27B at 66K every turn pinned 4-5 GB (two stores per
    turn) that no counter saw; the process sat at 45-52 GB between turns
    with one 5 GB entry resident (Studio, 2026-10-25), and the 10-23 deep
    turn started from 51.7 GB. The delta must own its buffer: dropping the
    row frees the row (here a 100-token delta of a 900-token row: at most
    ~1/9 of it may stay, plus allocator noise)."""
    import gc

    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    from tests.test_batched_system_kv import _fill_recurrent

    kv = BatchedSystemKV(_FakeModel())
    kv.store("donor", TOKENS, _donor_at(len(TOKENS)))
    grown = TOKENS + list(range(30000, 30100))
    assert kv.fetch(grown, request_id="grower") is not None  # donor recorded

    def big_row(n):
        layers = []
        for seed in (0.0, 100.0):
            c = KVCache()
            k = mx.random.normal((1, 16, n, 1024)).astype(mx.bfloat16) + seed
            c.update_and_fetch(k, k + 0.5)
            mx.eval(c.keys, c.values)
            layers.append(c)
        rec = ArraysCache(size=2)
        _fill_recurrent(rec, n)
        mx.eval(rec[0], rec[1])
        return [layers[0], rec, layers[1]]

    gc.collect()
    mx.clear_cache()
    base = mx.get_active_memory()
    row = big_row(len(grown))  # 4 arrays x 16 x 900 x 1024 x 2 B ~ 118 MB
    row_bytes = mx.get_active_memory() - base
    assert row_bytes > 100_000_000

    assert kv.store("grower", grown, row) is True
    assert kv.grown_stores >= 1
    del row
    gc.collect()
    mx.clear_cache()
    retained = mx.get_active_memory() - base
    assert retained < row_bytes * 0.4, (retained, row_bytes)


_151_MODEL = MagicMock()  # one model: the disk fingerprint must match


def _151_kv(tokens: int, fill: float):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    layer = KVCache()
    keys = mx.full((1, 2, tokens, 4), fill, dtype=mx.float32)
    layer.update_and_fetch(keys, keys + 1)
    mx.eval(layer.keys, layer.values)
    return layer


def _151_cache():
    from vllm_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig

    config = MemoryCacheConfig(max_memory_mb=100, min_prefix_tokens=1)
    return MemoryAwarePrefixCache(_151_MODEL, config)


def _151_first_key(cache, tokens):
    import mlx.core as mx

    keys = cache._entries[tuple(tokens)].cache[0].state[0]
    mx.eval(keys)
    return keys[0, 0, 0, 0].item()


def test_151_save_never_overwrites_a_lazily_loaded_source(tmp_path):
    """#151: a loaded entry is a lazy view of entry_N.safetensors. LRU order
    moves it to another slot, so an in-place save overwrites its source before
    reading it: a smaller file raised "[read] Unable to read from file" on the
    live Qwen3-VL route, a same-size or larger one returned the OTHER entry's
    bytes with no error."""
    pytest.importorskip("mlx.core")
    a, b, c = list(range(1, 9)), list(range(101, 109)), list(range(201, 205))
    first = _151_cache()
    first.store(a, [_151_kv(8, 1.0)])
    first.store(b, [_151_kv(8, 2.0)])
    first.store(c, [_151_kv(4, 3.0)])
    assert first.save_to_disk(str(tmp_path))

    second = _151_cache()
    assert second.load_from_disk(str(tmp_path)) == 3
    second._entries.move_to_end(tuple(a))
    assert second.save_to_disk(str(tmp_path))
    assert not [p.name for p in tmp_path.rglob("*.tmp.*")]

    # The live process keeps serving these arrays after a save.
    assert _151_first_key(second, a) == 1.0
    assert _151_first_key(second, b) == 2.0
    assert _151_first_key(second, c) == 3.0

    third = _151_cache()
    assert third.load_from_disk(str(tmp_path)) == 3
    assert _151_first_key(third, a) == 1.0
    assert _151_first_key(third, b) == 2.0
    assert _151_first_key(third, c) == 3.0


def test_151_interrupted_save_leaves_nothing_loadable_half_written(
    tmp_path, monkeypatch
):
    """#151: the swap phase drops index.json first, so a crash between two
    os.replace calls can never pair one entry's KV with another's tokens."""
    pytest.importorskip("mlx.core")
    tokens = list(range(1, 9))
    first = _151_cache()
    first.store(tokens, [_151_kv(8, 1.0)])
    assert first.save_to_disk(str(tmp_path))

    import os

    calls = []
    real_replace = os.replace

    def crash_after_first(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("simulated crash mid-swap")
        real_replace(src, dst)

    second = _151_cache()
    second.store(tokens, [_151_kv(8, 2.0)])
    monkeypatch.setattr(os, "replace", crash_after_first)
    assert not second.save_to_disk(str(tmp_path))
    monkeypatch.undo()

    assert _151_cache().load_from_disk(str(tmp_path)) == 0
    # The next save starts clean.
    assert second.save_to_disk(str(tmp_path))
    assert not [p.name for p in tmp_path.rglob("*.tmp.*")]
    third = _151_cache()
    assert third.load_from_disk(str(tmp_path)) == 1
    assert _151_first_key(third, tokens) == 2.0


@pytest.mark.parametrize("length", [300, 1500, 4095, 4096])
def test_154_inline_image_digest_survives_the_path_probe(length):
    """#154: a base64 image under 4096 chars went through Path.is_file(), which
    raises ENAMETOOLONG past the filename limit, so a small image had no digest
    and silently skipped the media prefix cache."""
    from vllm_mlx.mllm_media_key import image_digest

    first = image_digest("A" * length)
    assert first is not None
    assert first != image_digest("B" * length)


def test_154_a_real_file_is_digested_by_content(tmp_path):
    from vllm_mlx.mllm_media_key import image_digest

    one, two = tmp_path / "1.png", tmp_path / "2.png"
    one.write_bytes(b"same")
    two.write_bytes(b"same")
    assert image_digest(str(one)) == image_digest(str(two)) is not None


# ------- #155 non-stream /v1/responses parses the pre-clean harmony text

_HARMONY_CALL_RAW = (
    "<|channel|>analysis<|message|>Need the file.<|end|>"
    "<|start|>assistant<|channel|>commentary to=functions.read_file "
    '<|constrain|>json<|message|>{"path": "/etc/hosts"}<|call|>'
)


def test_155_responses_non_stream_keeps_gpt_oss_tool_calls(monkeypatch):
    """#155: _run_responses_request parsed ``output.text``, which the engine
    has already cleaned (the commentary header is gone), so every non-stream
    gpt-oss call came back as text ``Need the file.{"path": ...}`` (upstream
    issue #859's symptom). The chat paths read ``_parse_source_text`` (#72);
    a rebase taking upstream's hunk brings ``output.text`` back."""
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    import vllm_mlx.server as srv
    from vllm_mlx.engine.base import GenerationOutput
    from vllm_mlx.reasoning.harmony_parser import HarmonyReasoningParser

    engine = MagicMock()
    engine.model_name = "m"
    engine.preserve_native_tool_format = False
    engine.chat = AsyncMock(
        return_value=GenerationOutput(
            text=srv.clean_output_text(_HARMONY_CALL_RAW),
            raw_text=_HARMONY_CALL_RAW,
            prompt_tokens=7,
            completion_tokens=3,
            finish_reason="tool_calls",
        )
    )
    monkeypatch.setattr(srv, "_engine", engine)
    monkeypatch.setattr(srv, "_model_name", "m")
    monkeypatch.setattr(srv, "_api_key", None)
    monkeypatch.setattr(srv, "_enable_auto_tool_choice", True, raising=False)
    monkeypatch.setattr(srv, "_tool_call_parser", "harmony", raising=False)
    monkeypatch.setattr(srv, "_tool_parser_instance", None, raising=False)
    monkeypatch.setattr(srv, "_reasoning_parser", HarmonyReasoningParser())

    resp = TestClient(srv.app).post(
        "/v1/responses",
        json={
            "model": "m",
            "input": "Read /etc/hosts",
            "store": False,
            "tools": [
                {
                    "type": "function",
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
        },
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    calls = [o for o in body["output"] if o["type"] == "function_call"]
    assert [c["name"] for c in calls] == ["read_file"]
    assert json.loads(calls[0]["arguments"]) == {"path": "/etc/hosts"}
    assert "/etc/hosts" not in (body.get("output_text") or "")


# ------- #156 harmony recipient-before-channel header (how harmony renders)


@pytest.mark.parametrize(
    "text",
    [
        # openai-harmony's own rendering of an assistant call
        "<|start|>assistant to=functions.f<|channel|>commentary json"
        '<|message|>{"a": 1}<|call|>',
        # same, constrain form
        "<|start|>assistant to=functions.f<|channel|>commentary "
        '<|constrain|>json<|message|>{"a": 1}<|call|>',
        # the call is the first generated message (<|start|>assistant is in
        # the prompt)
        ' to=functions.f<|channel|>commentary json<|message|>{"a": 1}<|call|>',
    ],
)
def test_156_harmony_recipient_before_channel_is_a_tool_call(text):
    """#156: openai-harmony renders earlier assistant calls with the
    recipient in the role position, so a multi-turn gpt-oss prompt teaches
    that form; the #146 pattern only accepted it after the channel and the
    call came back as text ``assistant {"a": 1}``. Upstream #867 (open)
    takes the first form only."""
    from vllm_mlx.tool_parsers.harmony_tool_parser import HarmonyToolParser

    r = HarmonyToolParser(None).extract_tool_calls(text)
    assert r.tools_called, text
    assert [(c["name"], json.loads(c["arguments"])) for c in r.tool_calls] == [
        ("f", {"a": 1})
    ]


def test_156_recipient_first_call_after_analysis_via_server(monkeypatch):
    import vllm_mlx.server as srv
    from vllm_mlx.reasoning.harmony_parser import HarmonyReasoningParser

    monkeypatch.setattr(srv, "_reasoning_parser", HarmonyReasoningParser())
    monkeypatch.setattr(srv, "_enable_auto_tool_choice", True, raising=False)
    monkeypatch.setattr(srv, "_tool_call_parser", "harmony", raising=False)
    monkeypatch.setattr(srv, "_tool_parser_instance", None, raising=False)
    request = srv.ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "Weather?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ],
    )
    output = (
        "<|channel|>analysis<|message|>Need weather.<|end|>"
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        '<|constrain|>json<|message|>{"city":"Paris"}<|call|>'
    )
    reasoning, content, tool_calls = srv._extract_reasoning_and_tool_calls(
        output, request
    )
    assert [c.function.name for c in tool_calls or []] == ["get_weather"]
    assert "Paris" not in (content or "")
    assert reasoning == "Need weather."


# ------- #157 audio is media at every text-only selection site


def test_157_no_text_only_filter_ignores_audio():
    """#55 moved two text-only filters onto ``has_media``; the chunked-prefill
    inline short-request loop kept ``if r.images or r.videos: continue``, so
    an audio row could be inlined through the text-only prefill and lose its
    audio (upstream #728 fixed the same site). Pin the bug class: a skip on
    images/videos that never looks at audio."""
    import pathlib
    import re

    src = (
        pathlib.Path(__file__).resolve().parent.parent
        / "vllm_mlx"
        / "mllm_batch_generator.py"
    ).read_text()
    offenders = [
        m.group(0)
        for m in re.finditer(
            r"if (?:not )?(\w+)\.images (?:and|or) (?:not )?\1\.videos\s*:", src
        )
    ]
    assert offenders == []


# ------- #159 the MLLM assistant drafter on Qwen targets


def test_159_mllm_drafter_guards_survive_a_rebase():
    """Upstream owns ``install_mtp_mllm`` and rewrites it often. Three fork
    guarantees live inside it (behaviour: tests/test_mllm_drafter_159.py):
    a target without ``layer_type`` drafts with an empty shared-KV payload,
    repeated draft/verify failures switch the drafter off, and a processor
    that declares ``speculation_mask_ids`` does not bypass speculation."""
    import inspect

    from vllm_mlx import mllm_batch_generator as gen
    from vllm_mlx.constrained.thinking_processor import (
        ThinkingAwareLogitsProcessor,
    )

    src = inspect.getsource(gen.install_mtp_mllm)
    assert "_target_has_shared_kv" in src
    assert "_MTP_DISABLE_AFTER_ERRORS" in src
    assert "speculation_mask_ids" in src
    assert "pending_token" in src
    assert callable(ThinkingAwareLogitsProcessor.speculation_mask_ids)


# ------- #160 external MTP drafter on the text path


def test_160_text_mtp_is_hooked_and_guards_the_cache():
    """The drafter lives in the fork-owned ``text_mtp`` module behind one
    scheduler line. A rebase can drop that line, and an mlx-lm bump can rename
    what the module wraps (behaviour: tests/test_text_mtp_160.py, including
    ``test_160_recording_forward_matches_mlx_lm`` for the copied layer body)."""
    import inspect

    from mlx_lm.generate import BatchGenerator, GenerationBatch

    from vllm_mlx import scheduler, text_mtp

    assert "text_mtp.maybe_install(self, bg)" in inspect.getsource(
        scheduler.Scheduler._create_batch_generator
    )
    # Every way mlx-lm reads or reshapes the batch cache must be wrapped.
    for name in ("_step", "extract_cache", "filter", "extend"):
        assert callable(getattr(GenerationBatch, name))
    assert "_generation_batch" in inspect.getsource(BatchGenerator.__init__)
    src = inspect.getsource(text_mtp._install_class_patches)
    for name in ("_step", "extract_cache", "filter", "extend"):
        assert f"GenerationBatch.{name} = " in src


# ------- #162 solo admission prices the text-path drafter


def test_162_solo_admission_hands_the_drafter_bytes_to_the_guard(monkeypatch, tmp_path):
    """The drafter's weights load on the first drafted round, AFTER the solo
    admission verdict, and every round keeps per-position recurrent states
    (451 MB + 453 MB on the 27B-8bit). The hook must add both to what it
    asks the guard to fit."""
    from vllm_mlx import text_mtp

    (tmp_path / "model.safetensors").write_bytes(b"x" * 5000)
    text_mtp._weight_bytes_cache.clear()
    seen = {}

    class SpyKV:
        def restore_bytes(self, n):
            return 0.0

        def peek(self, tokens, touch=False):
            return 0

        def chunk_transient_bytes(self, tokens, prompt_tokens, step):
            return 0.0

        def solo_prefill_verdict(self, tokens, extra_bytes=0.0, detail=""):
            seen["extra"], seen["detail"] = extra_bytes, detail
            return None

    layer = SimpleNamespace(
        linear_attn=SimpleNamespace(num_v_heads=4, head_v_dim=8, head_k_dim=8)
    )
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    )
    scheduler = SimpleNamespace(hybrid_kv=SpyKV(), running={}, model=model, config=None)
    request = SimpleNamespace(
        remaining_tokens=None,
        num_prompt_tokens=100,
        cache_hit_type=None,
        prompt_token_ids=[1, 2, 3],
    )

    monkeypatch.delenv(text_mtp.ENV_DRAFTER, raising=False)
    assert bkv.solo_prefill_verdict(scheduler, request) is None
    assert seen["extra"] == 0.0

    monkeypatch.setenv(text_mtp.ENV_DRAFTER, str(tmp_path))
    monkeypatch.delenv(text_mtp.ENV_BLOCK, raising=False)
    assert bkv.solo_prefill_verdict(scheduler, request) is None
    assert seen["extra"] == 5000 + (4 * 8 * 8 * 4) * 3
    assert "drafter" in seen["detail"]


# ------- #163 generated spans outlive the entries that recorded them


def test_163_reconcile_survives_the_donor_being_evicted_before_the_store(monkeypatch):
    """Live 2026-11-17, opencode on the 27B-8bit: turn 2 matched turn 1's
    chain and #139 spliced it, but two small background jobs stored in
    between and the RAM budget evicted turn 1's entry before turn 2's own
    stores. Those stores could not absorb it, so turn 1's span was forgotten
    and turn 3 re-prefilled 15,490 tokens from the last checkpoint."""
    kv = _reconcile_kv(monkeypatch)
    turn2 = _HEAD + _TEMPLATE + _NEXT
    request = _queued("turn2", turn2)
    bkv.fetch_for_request(kv, request)
    assert request.prompt_token_ids == _HEAD + _MODEL + _NEXT

    kv._entries.clear()  # the RAM budget took turn 1's entry
    kv.store_prompt_boundary(
        "turn2", request.prompt_token_ids, _donor_at(len(request.prompt_token_ids))
    )
    chain = request.prompt_token_ids + _MODEL
    kv.store(
        "turn2", chain, _donor_at(len(chain)), gen_start=len(_HEAD + _MODEL + _NEXT)
    )
    assert [e.get("gen_spans") for e in kv._entries.values()] == [
        [(len(_HEAD + _MODEL + _NEXT), len(chain))]
    ]  # the entry itself only knows its newest span: that was the bug

    turn3 = _queued("turn3", _HEAD + _TEMPLATE + _NEXT + _TEMPLATE + _NEXT)
    bkv.fetch_for_request(kv, turn3)

    assert turn3.prompt_token_ids == chain + _NEXT
    assert turn3.cached_tokens == len(chain)
    st = kv.stats()
    assert st["reconcile_registry_spans"] == 1
    assert st["reconcile_splices"] == 3  # turn 2: 1, turn 3: 2


def test_163_registry_only_applies_to_the_chain_it_was_recorded_on(monkeypatch):
    """A span is keyed by a digest of everything before its end: the same
    generated tokens after a different history are not the model's output
    there, and must not be spliced."""
    kv = _reconcile_kv(monkeypatch)
    kv._entries.clear()
    other_head = list(range(2000, 2600))
    chain = other_head + _MODEL + _NEXT
    kv.store("other", chain, _donor_at(len(chain)))  # no gen_start: no spans
    prompt = other_head + _TEMPLATE + _NEXT
    request = _queued("x", prompt)

    bkv.fetch_for_request(kv, request)

    assert request.prompt_token_ids == prompt
    assert kv.stats()["reconcile_splices"] == 0


def test_163_reconcile_after_a_restart_uses_the_ssd_chain(monkeypatch, tmp_path):
    """llama-swap reloads the 27B-8bit route many times a day. After a
    reload RAM is empty: the chain is on the SSD tier and the spans in the
    registry file next to it, so the first follow-up turn is still spliced
    and restores the whole chain from disk."""
    monkeypatch.setenv("VLLM_MLX_BATCHED_RECONCILE_GENERATED", "1")
    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_DIR", str(tmp_path))
    kv1 = BatchedSystemKV(_FakeModel(), tokenizer=_VocabTok())
    chain = _HEAD + _MODEL
    kv1.store("turn1", chain, _donor_at(len(chain)), gen_start=len(_HEAD))
    kv1.close()  # drain the writer: process exit

    kv2 = BatchedSystemKV(_FakeModel(), tokenizer=_VocabTok())
    try:
        assert kv2.stats()["entry_count"] == 0
        assert kv2.stats()["gen_span_registry_size"] == 1
        request = _queued("turn2", _HEAD + _TEMPLATE + _NEXT)

        bkv.fetch_for_request(kv2, request)

        assert request.prompt_token_ids == _HEAD + _MODEL + _NEXT
        st = kv2.stats()
        assert st["reconcile_ssd_donors"] == 1 and st["reconcile_splices"] == 1
        assert request.cache_hit_type == "ssd_pending"
    finally:
        kv2.close()


# ------- #165 turn hold: an agent's next turn goes before background work


def _hold_queue(monkeypatch, hold_s="5"):
    sched, kv, add = _sjf_queue(monkeypatch, VLLM_MLX_BATCHED_TURN_HOLD_S=hold_s,
                                VLLM_MLX_BATCHED_TURN_HOLD_MIN_TOKENS=1000)  # fmt: skip
    chain = list(range(20_000))
    finished = SimpleNamespace(
        prompt_token_ids=chain[:19_000],
        output_token_ids=chain[19_000:],
        finish_reason="stop",
    )
    return sched, kv, add, chain, finished


def test_165_background_work_waits_for_the_agents_next_turn(monkeypatch):
    """2026-11-17: the feed job queued during an opencode turn was admitted in
    the 1-5 s gap before opencode's next turn, which then waited 17-73 s."""
    import time

    sched, kv, add, chain, finished = _hold_queue(monkeypatch)
    background = add("feed", 800, age=30)  # queued while the turn ran
    bkv.note_turn_finished(kv, finished)

    assert bkv.next_admission(sched) is None  # held: nothing admitted yet
    nxt = _queued("turn", chain + [7] * 300)
    nxt.arrival_time = time.time()
    sched.waiting.append(nxt)

    assert bkv.next_admission(sched) is nxt
    assert kv.stats()["turn_hold_hits"] == 1
    assert bkv.next_admission(sched) is background  # hold released


def test_165_hold_expires_and_ignores_unrelated_or_aborted_turns(monkeypatch):
    import time

    sched, kv, add, chain, finished = _hold_queue(monkeypatch, hold_s="0.05")
    background = add("feed", 800, age=30)
    bkv.note_turn_finished(kv, finished)
    other = _queued("other-client", list(range(50_000, 50_900)))
    other.arrival_time = time.time()
    sched.waiting.append(other)
    assert bkv.next_admission(sched) is None  # not a continuation: held

    time.sleep(0.06)
    assert bkv.next_admission(sched) in (background, other)
    assert kv.stats()["turn_hold_expired"] == 1

    sched2, kv2, add2, chain2, finished2 = _hold_queue(monkeypatch)
    finished2.finish_reason = "abort"
    bkv.note_turn_finished(kv2, finished2)
    queued = add2("feed", 800)
    assert bkv.next_admission(sched2) is queued and kv2.stats()["turn_holds"] == 0


def test_165_off_by_default_and_only_when_idle(monkeypatch):
    sched, kv, add, chain, finished = _hold_queue(monkeypatch, hold_s="0")
    background = add("feed", 800)
    bkv.note_turn_finished(kv, finished)
    assert bkv.next_admission(sched) is background

    sched2, kv2, add2, chain2, finished2 = _hold_queue(monkeypatch)
    bkv.note_turn_finished(kv2, finished2)
    sched2.running["co-batched"] = object()  # something already runs
    queued = add2("feed", 800)
    assert bkv.next_admission(sched2) is queued


# ------------- #166 a tool call re-rendered with its arguments reordered

_TV = {
    1: "\n",
    2: "\n\n",
    3: "</tool_call>",
    4: "<tool_call>",
    20: "<function=read>",
    21: "<parameter=path>",
    22: "a.json",
    23: "</parameter>",
    24: "</function>",
    25: "<function=web_search>",
    26: "<parameter=limit>",
    27: "5",
    28: "<parameter=query>",
    29: "seagate ironwolf",
    30: "other query",
    40: '{"name": "web_search", "arguments": {',
    41: '"limit": 5',
    42: ", ",
    43: '"query": "seagate ironwolf"',
    44: "}}",
    8: "<|im_end|>",
    9: "<|im_start|>",
    10: "user",
}


class _ToolTok:
    name_or_path = "unit/test-model"

    def decode(self, ids):
        return "".join(_TV.get(i, "x") for i in ids)


_READ = [4, 1, 20, 1, 21, 1, 22, 1, 23, 1, 24, 1, 3]
_LIMIT = [26, 1, 27, 1, 23]
_QUERY = [28, 1, 29, 1, 23]
_SEARCH = [4, 1, 25, 1]
_CLOSE = [1, 24, 1, 3]
# Field 2026-11-18 07:42 (Hermes): the model wrote limit first and joined the
# calls with "\n\n"; the client sent query first, joined by "\n".
_GEN = _READ + [2] + _SEARCH + _LIMIT + [1] + _QUERY + _CLOSE
_SENT = _READ + [1] + _SEARCH + _QUERY + [1] + _LIMIT + _CLOSE


def _reorder_kv(monkeypatch, generated=_GEN, tool_order=True):
    monkeypatch.setenv("VLLM_MLX_BATCHED_RECONCILE_GENERATED", "1")
    if tool_order:
        monkeypatch.setenv("VLLM_MLX_BATCHED_RECONCILE_TOOL_ORDER", "1")
    else:
        monkeypatch.delenv("VLLM_MLX_BATCHED_RECONCILE_TOOL_ORDER", raising=False)
    kv = BatchedSystemKV(_FakeModel(), tokenizer=_ToolTok())
    chain = _HEAD + generated
    kv.store("turn1", chain, _donor_at(len(chain)), gen_start=len(_HEAD))
    return kv


def test_166_reordered_arguments_restore_the_whole_chain(monkeypatch):
    kv = _reorder_kv(monkeypatch)
    request = _queued("turn2", _HEAD + _SENT + _NEXT)

    bkv.fetch_for_request(kv, request)

    assert request.prompt_token_ids == _HEAD + _GEN + _NEXT
    assert request.cached_tokens == len(_HEAD + _GEN)
    st = kv.stats()
    assert st["reconcile_splices"] == 1 and st["reconcile_reorders"] == 1


def test_166_json_tool_calls_reordered_too(monkeypatch):
    gen = [4, 1, 40, 41, 42, 43, 44, 1, 3]
    sent = [4, 1, 40, 43, 42, 41, 44, 1, 3]
    kv = _reorder_kv(monkeypatch, generated=gen)
    request = _queued("turn2", _HEAD + sent + _NEXT)

    bkv.fetch_for_request(kv, request)

    assert request.prompt_token_ids == _HEAD + gen + _NEXT
    assert kv.stats()["reconcile_reorders"] == 1


@pytest.mark.parametrize("case", ["changed_value", "dropped_argument", "off"])
def test_166_only_the_same_calls_in_another_order_are_rewritten(monkeypatch, case):
    sent = _SENT
    if case == "changed_value":
        other = [28, 1, 30, 1, 23]
        sent = _READ + [1] + _SEARCH + other + [1] + _LIMIT + _CLOSE
    elif case == "dropped_argument":
        sent = _READ + [1] + _SEARCH + _QUERY + _CLOSE
    kv = _reorder_kv(monkeypatch, tool_order=case != "off")
    prompt = _HEAD + sent + _NEXT
    request = _queued("turn2", prompt)

    bkv.fetch_for_request(kv, request)

    assert request.prompt_token_ids == prompt
    st = kv.stats()
    assert st["reconcile_splices"] == 0 and st["reconcile_reorders"] == 0


# ------------- #169 a route's chat template comes from its deploy config


def test_169_chat_template_file_replaces_the_snapshots_template(monkeypatch, tmp_path):
    from vllm_mlx.utils.tokenizer import _install_chat_template_file

    path = tmp_path / "t.jinja"
    path.write_text("{{ messages[0].content }}")
    monkeypatch.setenv("VLLM_MLX_CHAT_TEMPLATE_FILE", str(path))
    plain = SimpleNamespace(chat_template="stock")
    wrapped = SimpleNamespace(_tokenizer=SimpleNamespace(chat_template="stock"))

    assert _install_chat_template_file(plain).chat_template == path.read_text()
    out = _install_chat_template_file(wrapped)
    assert out._tokenizer.chat_template == path.read_text()


def test_169_unset_is_a_no_op_and_a_missing_file_fails_startup(monkeypatch, tmp_path):
    from vllm_mlx.utils.tokenizer import _install_chat_template_file

    monkeypatch.delenv("VLLM_MLX_CHAT_TEMPLATE_FILE", raising=False)
    tok = SimpleNamespace(chat_template="stock")
    assert _install_chat_template_file(tok).chat_template == "stock"

    monkeypatch.setenv("VLLM_MLX_CHAT_TEMPLATE_FILE", str(tmp_path / "missing.jinja"))
    with pytest.raises(FileNotFoundError):
        _install_chat_template_file(tok)


# --------- #172 the DELETE /v1/cache* clears reach the batched system-KV bag


def test_172_scheduler_cache_clears_empty_the_batched_bag(monkeypatch):
    """The bag REPLACES the scheduler's other prefix caches, so a rebase that
    takes upstream's clear_prefix_cache / clear_runtime_caches drops the only
    branch that does anything on a batched route (upstream #874: 'cleared'
    while freeing nothing)."""
    for method in ("clear_prefix_cache", "clear_runtime_caches"):
        scheduler = _make_scheduler(monkeypatch)
        kv = scheduler.hybrid_kv
        assert scheduler.memory_aware_cache is None
        kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
        assert kv.stats()["entry_count"] == 1

        result = getattr(scheduler, method)()

        assert kv.stats()["entry_count"] == 0, method
        assert kv.stats()["memory_mb"] == 0, method
        if method == "clear_runtime_caches":
            assert result["batched_system_kv"] is True


def test_172_clear_under_requests_that_hold_entries(monkeypatch):
    """A clear between a request's match and its use: a lazy queued request
    falls back to a cold prefill, a restored running request still stores
    its finished chain (as a full copy - its donor is gone)."""
    kv = _lazy_kv(monkeypatch)
    queued = _queued("lazy", GROWN)
    bkv.fetch_for_request(kv, queued)
    assert queued.cache_hit_type == "system_kv_pending"
    assert kv.fetch(GROWN, request_id="running") is not None  # restored, in flight

    kv.clear()

    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), queued)
    assert queued.cache_hit_type == "miss" and queued.cached_tokens == 0
    assert queued.remaining_tokens == GROWN
    assert kv.stats()["pinned_entries"] == 0

    assert kv.store("running", GROWN, _donor_at(len(GROWN))) is True
    assert kv.grown_stores == 0  # donor gone: full copy, no dangling segments
    result = kv.fetch(GROWN + [5])
    assert result is not None and result[2] == len(GROWN)


def _real_batched_engine_on_a_bag(monkeypatch):
    """The objects a batched text route really serves the cache endpoints
    through: BatchedEngine -> AsyncEngineCore -> EngineCore -> Scheduler ->
    BatchedSystemKV. Only the model is mocked."""
    import threading

    from vllm_mlx.engine.batched import BatchedEngine
    from vllm_mlx.engine_core import AsyncEngineCore, EngineConfig
    from vllm_mlx.scheduler import SchedulerConfig

    monkeypatch.setenv("VLLM_MLX_BATCHED_SYSTEM_KV", "1")
    tokenizer = MagicMock()
    tokenizer.encode = lambda x: list(range(len(x.split())))
    tokenizer.eos_token_id = 0
    engine = object.__new__(BatchedEngine)
    engine._generation_executor = None
    engine._mllm_scheduler = None
    worker = engine._generation_worker()
    engine._engine = AsyncEngineCore(
        MagicMock(),
        tokenizer,
        EngineConfig(
            scheduler_config=SchedulerConfig(max_num_seqs=4, enable_prefix_cache=True)
        ),
        generation_worker=worker,
    )
    kv = engine._engine.engine.scheduler.hybrid_kv
    assert kv is not None
    kv.store("r1", TOKENS, _donor_at(len(TOKENS)))
    kv.store("r2", DISJOINT, _donor_at(len(DISJOINT), seed=3.0))
    assert kv.stats()["entry_count"] == 2 and kv.stats()["memory_mb"] > 0
    owner = worker.submit(threading.get_ident).result(timeout=5)
    clear_threads = []
    real_clear = kv.clear

    def recording_clear():
        clear_threads.append(threading.get_ident())
        return real_clear()

    kv.clear = recording_clear
    return engine, kv, owner, clear_threads


@pytest.mark.parametrize("path", ["/v1/cache/prefix", "/v1/cache"])
def test_172_http_cache_clears_reach_the_bag_through_the_real_wrappers(
    monkeypatch, path
):
    """The real-server check failed while every scheduler-level test was
    green: AsyncEngineCore had no clear_prefix_cache, so BatchedEngine's
    hasattr skipped the clear and DELETE /v1/cache/prefix still answered
    'cleared'. Go through the HTTP handler and the real engine wrappers, and
    require the clear to run on the generation worker (the MLX owner)."""
    from fastapi.testclient import TestClient

    import vllm_mlx.server as server

    engine, kv, owner, clear_threads = _real_batched_engine_on_a_bag(monkeypatch)
    monkeypatch.setattr(server, "_engine", engine)
    monkeypatch.setattr(server, "_api_key", None)
    monkeypatch.setattr(server, "_warm_prompts_path", None, raising=False)
    try:
        client = TestClient(server.app)
        body = client.delete(path).json()
        assert body["status"] == "cleared"
        assert kv.stats()["entry_count"] == 0, path
        assert kv.stats()["memory_mb"] == 0, path
        assert clear_threads == [owner], path
        report = body["freed"] if path == "/v1/cache/prefix" else body["engine_cache"]
        assert report["batched_system_kv"] is True
        assert report["batched_system_kv_freed"]["entries"] == 2
        assert report["batched_system_kv_freed"]["bytes"] > 0

        if path == "/v1/cache/prefix":
            # Nothing left: the report says 0 freed, not a stale count.
            again = client.delete(path).json()
            assert again["freed"]["batched_system_kv_freed"] == {
                "entries": 0,
                "bytes": 0,
            }
    finally:
        engine._engine.engine.close()
        engine._generation_executor.shutdown(wait=True)
        engine._generation_executor = None


def test_172_prefix_clear_is_not_cleared_when_nothing_is_reachable(monkeypatch):
    """A batched engine whose core cannot clear anything must not answer
    'cleared' (the PR-head bug, minus the missing delegator)."""
    from fastapi.testclient import TestClient

    import vllm_mlx.server as server
    from vllm_mlx.engine.batched import BatchedEngine

    engine = object.__new__(BatchedEngine)
    engine._generation_executor = None
    engine._mllm_scheduler = None
    engine._engine = SimpleNamespace()  # no clear_prefix_cache at all
    monkeypatch.setattr(server, "_engine", engine)
    monkeypatch.setattr(server, "_api_key", None)
    try:
        body = TestClient(server.app).delete("/v1/cache/prefix").json()
    finally:
        if engine._generation_executor is not None:
            engine._generation_executor.shutdown(wait=True)
    assert body["status"] == "not_supported"
    assert body["rewarm_scheduled"] is False


# ------------- #173 the SSD tier never fills the volume it shares


def test_173_ssd_spill_has_a_global_free_space_floor(monkeypatch, tmp_path):
    """Per-route caps sum past the disk; the writer must still refuse a spill
    that would leave the volume under VLLM_MLX_SSD_MIN_FREE_PCT, count it, and
    not raise. A rebase that drops the check from _write_entry fails here."""
    import collections

    from vllm_mlx import system_kv_ssd as m

    DU = collections.namedtuple("DU", "total used free")
    monkeypatch.setattr(m.shutil, "disk_usage", lambda p: DU(1000, 995, 5))
    monkeypatch.setenv("VLLM_MLX_SSD_MIN_FREE_PCT", "10")
    store = m.SystemKVSSDStore(m.SystemKVSSDConfig(cache_dir=str(tmp_path)))
    store._write_entry((1, 2, 3), {}, [], [], None, None, 1)
    st = store.get_stats()
    assert st["spill_refused_low_disk"] == 1 and st["spill_count"] == 0
    # Refused at enqueue too: False is how the RAM tier learns the chain is
    # not on disk (else it records a phantom `disk` lineage key).
    assert store.enqueue_spill((1, 2, 3), []) is False
    assert store.get_stats()["spill_refused_low_disk"] == 2


# -------- #178 the match memo keys on entry keys that are never reused


def test_178_match_memo_preconditions_hold(tmp_path):
    """The memo is correct only because (1) a stored chain always lands under
    a NEW, never-reused key - grow, absorb and re-store included - and its
    token list is never mutated, (2) admission closes it, and (3) the SSD
    index version moves on every row write. A rebase that re-keys the bag by
    content or reuses keys makes the memo serve another chain's LCP."""
    from vllm_mlx.system_kv_ssd import _SystemKVIndex

    kv = BatchedSystemKV(_FakeModel())
    seen = set()
    for chain in (TOKENS, TOKENS + [1, 2], TOKENS, DISJOINT):
        kv.store("r", chain, _donor_at(len(chain)))
        key = next(reversed(kv._entries))
        assert key not in seen and kv._entries[key]["tokens"] == chain
        seen.add(key)

    prompt = TOKENS + [5]
    req = SimpleNamespace(
        request_id="q", prompt_token_ids=prompt, num_prompt_tokens=801
    )
    bkv.fetch_for_request(kv, req)
    assert kv._memo_locked(prompt) is not None
    bkv.materialize_pending_restore(SimpleNamespace(hybrid_kv=kv), req)
    assert kv._match_memo == {}

    idx = _SystemKVIndex(str(tmp_path))
    v = idx.version
    idx.insert_entry((1, 2, 3), "f", 1, 3)
    assert idx.version != v
    v = idx.version
    idx.delete_entry((1, 2, 3))
    assert idx.version != v
    idx.close()


# ------------- #174 first-token logits and MTP recordings are not held


def test_174_mllm_first_token_sites_detach_the_row_and_drop_the_logits():
    """``logits[:, -1, :]`` is a view that pins the whole (B, T, vocab)
    forward output; a rebase restoring upstream's slice brings the hold back."""
    import inspect

    from vllm_mlx.mllm_batch_generator import MLLMBatchGenerator

    src = inspect.getsource(MLLMBatchGenerator._process_prompts)
    assert src.count("last_logits = _detached_last_row(logits)") == 2
    # only the exact-hit rerun (a 1-token forward) still slices directly
    assert src.count("last_logits = logits[:, -1, :]") == 1


def test_174_mtp_filter_and_extend_drop_the_recording():
    import inspect

    from vllm_mlx import text_mtp

    src = inspect.getsource(text_mtp._install_class_patches)
    assert src.count("_drop_recording(self.prompt_cache)") == 2


# ------- #175 mlx-lm models-directory move (#2082): hooks bind or say so


def test_175_moe_fusion_binds_on_installed_mlx_lm(monkeypatch):
    """Patch #96 must find SwitchGLU and its sort helpers on THIS mlx-lm and
    fuse a real module through both forward paths. No importorskip: on a
    layout the resolver does not know, this goes red instead of skipping."""
    import mlx.core as mx
    import mlx.nn as nn

    from vllm_mlx import moe_fusion
    from vllm_mlx.mlx_lm_compat import resolve

    assert moe_fusion._hook_symbols_missing() == []
    switch_glu = resolve("SwitchGLU")

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.switch_mlp = switch_glu(128, 64, 8, bias=False)

    toy = Toy()
    nn.quantize(toy, group_size=64, bits=4)
    mx.eval(toy.parameters())
    stock = toy.switch_mlp
    monkeypatch.setenv("VLLM_MLX_MOE_GATEUP_FUSION", "1")
    assert moe_fusion.maybe_fuse(toy, "toy") == 1
    assert isinstance(toy.switch_mlp, moe_fusion.FusedSwitchGLU)
    st = moe_fusion.status()
    assert st["armed"] and st["fused"] == 1 and st["error"] is None
    for shape in ((1, 1, 2), (1, 40, 2)):  # decode, and the gather-sort path
        x = mx.random.normal(shape[:2] + (128,)).astype(mx.float16)
        idx = mx.random.randint(0, 8, shape)
        assert mx.array_equal(stock(x, idx), toy.switch_mlp(x, idx))


def test_175_text_mtp_hooks_bind_on_installed_mlx_lm():
    """Patch #160 records the state of mlx-lm's qwen3_5 GatedDeltaNet. The
    class it resolves must be the class a real qwen3_5 model instantiates
    (found by walking the model, so either module tree passes), and the
    recurrence helpers must resolve with the signatures the copy calls."""
    from mlx_lm.models import qwen3_5

    from vllm_mlx import text_mtp
    from vllm_mlx.mlx_lm_compat import resolve

    assert text_mtp.hook_symbols_missing() == []
    args = qwen3_5.ModelArgs.from_dict(
        {
            "model_type": "qwen3_5",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 32,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "full_attention_interval": 2,
        }
    )
    model = qwen3_5.Model(args)
    gdn = [m for _, m in model.named_modules() if hasattr(m, "in_proj_qkv")]
    assert gdn, "tiny qwen3_5 has no recurrent layer"
    cls = resolve("qwen3_5.GatedDeltaNet")
    assert all(type(m) is cls for m in gdn)
    assert callable(resolve("gated_delta_update"))
    assert callable(resolve("normalize_qk"))


def test_175_hooks_resolve_through_the_compat_module_only():
    """A rebase must not bring back a hard-coded pre-#2082 path at the three
    live sites (each one swallowed the ImportError), nor at the built-in
    Qwen3-Next MTP patch (#180)."""
    import inspect

    from vllm_mlx import moe_fusion, text_mtp
    from vllm_mlx.patches import qwen3_5_mllm, qwen3_next_mtp

    for mod in (moe_fusion, text_mtp, qwen3_5_mllm, qwen3_next_mtp):
        src = inspect.getsource(mod)
        for old in (
            "mlx_lm.models.switch_layers",
            "mlx_lm.models.gated_delta",
            "mlx_lm.models.base",
            "from mlx_lm.models import qwen3_5",
        ):
            assert old not in src, f"{mod.__name__} hard-codes {old}"


def test_175_armed_fusion_on_a_layout_without_its_classes_is_an_error(
    monkeypatch, caplog
):
    """Fail-open stays (the model runs unfused, nothing crashes), but an
    armed route says so: one ERROR naming the symbol, and the status."""
    import logging

    from vllm_mlx import mlx_lm_compat, moe_fusion

    monkeypatch.setattr(mlx_lm_compat, "_resolved", {})
    monkeypatch.setitem(
        mlx_lm_compat.CANDIDATES,
        "_gather_sort",
        [(mlx_lm_compat.PACKAGED, "_no_such_pkg_175.layers.moe", "_gather_sort")],
    )
    monkeypatch.setattr(moe_fusion, "_status", dict(moe_fusion._status), raising=True)
    monkeypatch.setenv("VLLM_MLX_MOE_GATEUP_FUSION", "1")
    with caplog.at_level(logging.ERROR, logger="vllm_mlx.moe_fusion"):
        assert moe_fusion.maybe_fuse(SimpleNamespace(), "toy") == 0
    assert any(
        r.levelno == logging.ERROR and "_gather_sort" in r.getMessage()
        for r in caplog.records
    )
    assert "_gather_sort" in moe_fusion.status()["error"]


def test_175_armed_drafter_on_a_layout_without_its_classes_disables_loudly(
    monkeypatch, caplog
):
    """#159 semantics: ERROR + ``disabled``/``disabled_reason`` in the stats,
    decoding continues. Before #175 the class patching raised out of the
    batch-generator build on the new layout."""
    import logging

    from mlx_lm.generate import GenerationBatch

    from vllm_mlx import mlx_lm_compat, text_mtp

    monkeypatch.setattr(mlx_lm_compat, "_resolved", {})
    monkeypatch.setitem(
        mlx_lm_compat.CANDIDATES,
        "qwen3_5.GatedDeltaNet",
        [
            (
                mlx_lm_compat.PACKAGED,
                "_no_such_pkg_175.models.qwen3_5.layers",
                "GatedDeltaNet",
            )
        ],
    )
    monkeypatch.setenv(text_mtp.ENV_DRAFTER, "some/drafter")
    step_before = GenerationBatch._step

    class Batch:
        def _step(self):
            pass

    gen = SimpleNamespace(_generation_batch=Batch())
    scheduler = SimpleNamespace()
    with caplog.at_level(logging.ERROR, logger="vllm_mlx.text_mtp"):
        text_mtp.maybe_install(scheduler, gen)
    stats = gen.get_mtp_stats()
    assert stats["disabled"] is True
    assert "qwen3_5.GatedDeltaNet" in stats["disabled_reason"]
    assert any(r.levelno == logging.ERROR for r in caplog.records)
    assert not hasattr(gen._generation_batch, "_text_mtp")
    assert GenerationBatch._step is step_before


# ------- #180 the drafter binds the qwen3_5 model TREE on either mlx-lm layout


def _tiny_qwen3_5(tie=False):
    import mlx.core as mx
    from mlx_lm.models import qwen3_5

    mx.random.seed(180)
    args = qwen3_5.ModelArgs.from_dict(
        {
            "model_type": "qwen3_5",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 32,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "full_attention_interval": 2,
            "tie_word_embeddings": tie,
        }
    )
    model = qwen3_5.Model(args)
    model.train(False)
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("tie", [False, True])
def test_180_text_mtp_binds_the_installed_qwen3_5_tree(tie):
    """Patch #160 walks the target's tree: the inner text model (hidden
    states), its recurrent layers (recording), the head, and what mlx-vlm's
    drafter binds (embed + lm_head). mlx-lm #2082 reshaped that tree; #180
    walks both. No importorskip: on a tree the walk does not know, the
    drafter switches itself off in production, and this goes red. On the
    0.32.2 tree the walk must hand back ``model.language_model`` itself -
    the object #160 always used."""
    import mlx.core as mx
    from mlx_vlm.speculative.drafters.mtp_base import AutoregressiveMTPDraftModel

    from vllm_mlx import mlx_lm_compat, text_mtp

    model = _tiny_qwen3_5(tie)
    lm, how = mlx_lm_compat.text_tree(model)
    assert lm is not None and callable(lm.model), how
    assert how == mlx_lm_compat.layout(), (how, mlx_lm_compat.layout())
    if how == mlx_lm_compat.LEGACY:
        assert lm is model.language_model
    assert text_mtp._supports_recording(lm)
    tokens = mx.array([[1, 5, 9, 2]])
    assert mx.array_equal(text_mtp._head(lm, lm.model(tokens)), model(tokens))

    drafter = AutoregressiveMTPDraftModel(config=None).bind(lm)
    assert drafter._input_embed is lm.model.embed_tokens
    if not tie:
        assert drafter._lm_head_fn is lm.lm_head
        owner = model.language_model if how == mlx_lm_compat.LEGACY else model
        assert lm.lm_head is owner.lm_head
    assert text_mtp._round_state_bytes(model, 2) > 0
    # On 0.32.2 a rebase back to getattr(model, "language_model", model) is
    # invisible; it only breaks on the next mlx-lm. Pin the walk itself.
    import inspect

    for fn in (text_mtp.TextMTP.ensure_loaded, text_mtp._round_state_bytes):
        assert "text_tree(model)" in inspect.getsource(fn), fn.__name__


def test_180_qwen3_next_builtin_mtp_injects_on_installed_mlx_lm(tmp_path):
    """The built-in Qwen3-Next MTP patch (``--enable-mtp``) hard-coded the
    pre-#2082 mask and decoder-layer paths: an ImportError at injection on
    the new layout. Through mlx_lm_compat it injects on either, and the
    patched forward is the stock one (same logits, plus the hidden)."""
    import mlx.core as mx
    from mlx_lm.models import qwen3_next

    from vllm_mlx.patches.qwen3_next_mtp import inject_mtp_support

    mx.random.seed(180)
    args = qwen3_next.ModelArgs.from_dict(
        {
            "model_type": "qwen3_next",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "shared_expert_intermediate_size": 64,
            "mlp_only_layers": [],
            "moe_intermediate_size": 32,
            "rms_norm_eps": 1e-6,
            "vocab_size": 32,
            "num_key_value_heads": 2,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "max_position_embeddings": 256,
            "head_dim": 16,
            "full_attention_interval": 2,
        }
    )
    model = qwen3_next.Model(args)
    model.train(False)
    mx.eval(model.parameters())
    tokens = mx.array([[1, 5, 9, 2]])
    stock = model(tokens)
    mx.save_safetensors(
        str(tmp_path / "model-mtp.safetensors"),
        {"mtp.fc.weight": mx.zeros((64, 128))},
    )
    assert inject_mtp_support(model, tmp_path, {"num_nextn_predict_layers": 1})
    logits, hidden = model(tokens, return_hidden=True)
    assert mx.allclose(logits, stock, atol=1e-5)
    assert hidden.shape == (1, 4, 64)
    out = model.mtp_forward(hidden[:, -1:], mx.array([[3]]), mtp_cache=None)
    assert out.shape == (1, 1, 32)


# ------------- #177 a templated prompt's miss cuts its prefill at the shared prefix
#
# OFF by default, opt-in per route (VLLM_MLX_BATCHED_MISS_CUT=1). Every test
# that exercises the cut arms it; the unarmed ones pin "exactly main".

_FIX = list(range(1000, 1500))  # fixed instructions, before the item


def _templated(seed):
    """Instructions, then the item, then more fixed text (rules, JSON schema)."""
    return _FIX + list(range(seed, seed + 80)) + list(range(5000, 6500))


def _armed(monkeypatch, value="1"):
    monkeypatch.setenv("VLLM_MLX_BATCHED_MISS_CUT", value)
    return BatchedSystemKV(_FakeModel())


def _cold_segments(kv, rid, tokens, cached=0):
    """Run the insert hook for one request; return its segment lengths."""
    generator = MagicMock()
    request = _queued(rid, tokens[cached:])
    request.cached_tokens = cached
    request.prompt = None  # no template family -> no message boundaries
    bkv.insert_segmented(kv, generator, request, tokens[cached:], {})
    ([segments],), _kw = generator.insert_segments.call_args
    return [len(seg) for seg in segments]


def test_177_miss_cut_is_off_by_default(monkeypatch):
    """Armed, the split prefill changed a 9B hybrid's T=0 output: the cut is
    opt-in per route. Unset / 0 / anything not truthy leaves it unarmed."""
    monkeypatch.delenv("VLLM_MLX_BATCHED_MISS_CUT", raising=False)
    assert BatchedSystemKV(_FakeModel()).miss_cut_on is False
    for off in ("0", "", "no", "false", "off", "2"):
        assert _armed(monkeypatch, off).miss_cut_on is False, off
    for on in ("1", "true", "yes", "TRUE", " Yes "):
        assert _armed(monkeypatch, on).miss_cut_on is True, on


def test_177_unarmed_a_shared_prefix_miss_is_exactly_main(monkeypatch):
    """Unarmed, a miss that shares the template prefix records nothing, the
    cold prefill is one segment (no stop at the split), the stored entry has
    no checkpoint, and the next templated call misses again: main's path."""
    monkeypatch.delenv("VLLM_MLX_BATCHED_MISS_CUT", raising=False)
    kv = BatchedSystemKV(_FakeModel())
    _store_chain(kv, "first", _templated(60000), ckpts=())
    second = _templated(61000)
    assert kv.fetch(second, request_id="second") is None
    assert "second" not in kv._divergence
    assert kv.stats()["miss_cuts"] == 0
    interval = kv.ckpt_interval  # the only stop: the uniform interval
    assert _cold_segments(kv, "second", second) == [interval, len(second) - interval]
    assert kv.divergence_cuts == 0
    assert len(_FIX) not in kv._boundary_pos.get("second", ())
    kv.capture_segment("second", interval, _donor_at(interval))
    kv.store("second", second, _donor_at(len(second)))
    ladders = [[cp["pos"] for cp in e["checkpoints"]] for e in kv._entries.values()]
    assert ladders == [[], [interval]]  # no extra checkpoint at the split
    assert kv.fetch(_templated(62000), request_id="third") is None
    assert not kv._divergence


def test_177_unarmed_a_hit_leaves_divergence_to_117(monkeypatch):
    """Armed, a hit pops the request's recorded cut first; unarmed, fetch
    must touch ``_divergence`` only the way #117 does (as on main)."""
    monkeypatch.delenv("VLLM_MLX_BATCHED_MISS_CUT", raising=False)
    kv = BatchedSystemKV(_FakeModel())
    _store_chain(kv, "first", _templated(60000), ckpts=(256,))
    kv._divergence["again"] = 999  # e.g. a cut from an earlier fetch
    exact = _templated(60000)[:300]  # extends nothing past the checkpoint
    _cache, _remaining, pos = kv.fetch(exact, request_id="again")
    assert pos == 256
    assert kv._divergence["again"] == 999  # not divergent: #117 leaves it


def test_177_a_templated_miss_cuts_the_prefill_where_it_parts_ways(monkeypatch):
    """The previous call's entry has no checkpoint at or below the split (a
    single user message: no marker there; the uniform interval is past it).
    Armed, the miss must still checkpoint the split, so the NEXT call
    restores it."""
    kv = _armed(monkeypatch)
    _store_chain(kv, "first", _templated(60000), ckpts=())
    second = _templated(61000)
    assert kv.fetch(second, request_id="second") is None
    assert kv._divergence["second"] == len(_FIX)
    assert kv.stats()["miss_cuts"] == 1

    assert _cold_segments(kv, "second", second)[0] == len(_FIX)  # ends at split
    assert len(_FIX) in kv._boundary_pos["second"]  # survives thinning
    kv.capture_segment("second", len(_FIX), _donor_at(len(_FIX)))
    kv.store("second", second, _donor_at(len(second)))

    _cache, _remaining, pos = kv.fetch(_templated(62000), request_id="third")
    assert pos == len(_FIX)
    assert "third" not in kv._divergence  # a hit at the split: nothing to cut


def test_177_no_miss_cut_under_the_floor_or_when_off(monkeypatch):
    kv = _armed(monkeypatch)
    _store_chain(kv, "first", _FIX[:200] + list(range(60000, 61600)), ckpts=())
    assert kv.fetch(_FIX[:200] + list(range(70000, 71600)), "short") is None
    assert "short" not in kv._divergence  # shares < partial_min: unrelated

    kv = _armed(monkeypatch, "0")
    _store_chain(kv, "first", _templated(60000), ckpts=())
    assert kv.fetch(_templated(61000), request_id="second") is None
    assert "second" not in kv._divergence and kv.stats()["miss_cuts"] == 0


def test_177_a_later_hit_drops_the_cut_a_miss_recorded(monkeypatch):
    """Lazy routes match again at admission: a cut recorded by the enqueue
    miss must not outlive a hit that restores past it."""
    kv = _armed(monkeypatch)
    _store_chain(kv, "first", _templated(60000), ckpts=())
    second = _templated(61000)
    assert kv.fetch(second, request_id="second") is None
    assert "second" in kv._divergence
    landed = len(second) - 100  # an entry that landed while it waited
    _store_chain(kv, "leader", second + [9], ckpts=(landed,))
    _cache, _remaining, pos = kv.fetch(second, request_id="second")
    assert pos == landed and "second" not in kv._divergence


def test_177_armed_miss_scan_reads_the_178_memo(monkeypatch):
    """#178 promises one bag scan per admission sequence: the armed miss
    path's LCP pass must come from the memo _best_match_locked just filled,
    and still see every entry (the cut uses the max over the whole bag)."""
    kv = _armed(monkeypatch)
    _store_chain(kv, "a", _templated(60000), ckpts=())
    _store_chain(kv, "b", _FIX[:300] + list(range(70000, 71000)), ckpts=())
    second = _templated(61000)
    kv.open_match_memo("second", second)
    calls = []
    real = bkv.common_prefix_len
    monkeypatch.setattr(
        bkv, "common_prefix_len", lambda a, b: calls.append(1) or real(a, b)
    )
    assert kv.fetch(second, request_id="second") is None
    assert len(calls) == 2  # one per entry, not two
    assert kv._divergence["second"] == len(_FIX)
    kv.close_match_memo("second")


def _flood(kv, n=40, shared=600):
    """``n`` marker-less prompts under one ``shared``-token prefix, each with
    a 0-40-token coincidental shared head after it, served one at a time:
    fetch -> insert hook -> capture at each segment stop -> store."""
    import random

    rng = random.Random(7)  # fixed: 6 cuts, 33/40 restores >= 600 when armed
    prefix = list(range(1000, 1000 + shared))
    head = list(range(90000, 90040))
    restores = []
    for i in range(n):
        own = list(range(100000 + i * 1000, 100200 + i * 1000))
        tokens = prefix + head[: rng.randint(0, 40)] + own
        rid = f"r{i}"
        hit = kv.fetch(tokens, request_id=rid)
        cached = hit[2] if hit else 0
        restores.append(cached)
        done = cached
        for length in _cold_segments(kv, rid, tokens, cached)[:-1]:
            done += length
            kv.capture_segment(rid, done - cached, _donor_at(done))
        kv.store(rid, tokens, _donor_at(len(tokens)))
    return restores


def test_177_a_shared_system_prompt_flood_does_not_cut_per_request(monkeypatch):
    """Reviewer's scenario: armed, 40 unrelated prompts with no message
    markers share exactly one ~600-token prefix, through a 4-slot bag. The
    cut fires once per new LCP low (re-minted only after its lowest holder
    is evicted), most requests restore at the shared prefix or deeper, and
    hits inherit the cut's checkpoint by reference: not one checkpoint (or
    copy) per request."""
    monkeypatch.setenv("VLLM_MLX_SYSTEM_KV_SLOTS", "4")
    kv = _armed(monkeypatch)
    restores = _flood(kv)
    assert restores[0] == 0
    assert 1 <= kv.miss_cuts <= 8, kv.miss_cuts  # not ~40
    assert sum(pos >= 600 for pos in restores) >= 30, restores
    states = {id(cp["states"]) for e in kv._entries.values() for cp in e["checkpoints"]}
    assert len(states) == 1, len(states)  # one checkpoint copy in the bag
    assert not kv._divergence and not kv._pending

    monkeypatch.delenv("VLLM_MLX_BATCHED_MISS_CUT")
    kv = BatchedSystemKV(_FakeModel())
    assert _flood(kv) == [0] * 40  # unarmed: as on main, nothing restores
    assert kv.miss_cuts == 0


# -------------- #179 the MoE decode kernels arm only behind their own flag


def test_179_decode_kernels_cannot_arm_without_their_flag(monkeypatch):
    """The kernels change T=0 output, so nothing but
    VLLM_MLX_MOE_DECODE_KERNELS may arm them -- not #96's fusion flag, not
    the engines' load hook -- and arming never patches the mlx-lm class."""
    from tests.test_moe_kernels_179 import _blocks, _build_model
    from vllm_mlx import moe_kernels
    from vllm_mlx.mlx_lm_compat import resolve
    from vllm_mlx.moe_fusion import maybe_fuse

    Qwen3NextSparseMoeBlock = resolve("qwen3_next.Qwen3NextSparseMoeBlock")
    assert moe_kernels.ENV == "VLLM_MLX_MOE_DECODE_KERNELS"
    stock_call = Qwen3NextSparseMoeBlock.__call__
    monkeypatch.delenv(moe_kernels.ENV, raising=False)
    monkeypatch.setenv("VLLM_MLX_MOE_GATEUP_FUSION", "1")
    assert not moe_kernels.kernels_enabled()

    model = _build_model()
    assert maybe_fuse(model, "tiny") == 2  # #96 still fuses
    assert all(type(b) is Qwen3NextSparseMoeBlock for b in _blocks(model))
    assert moe_kernels.maybe_install(model) == 0

    if moe_kernels.on_metal():  # the positive control
        monkeypatch.setenv(moe_kernels.ENV, "1")
        assert moe_kernels.maybe_install(model) == 2
        assert all(b._vllm_mlx_moe_kernels for b in _blocks(model))
    assert Qwen3NextSparseMoeBlock.__call__ is stock_call


def test_179_kernels_resolve_through_the_compat_module_and_bind():
    """(#175 reconcile) the kernels' mlx-lm symbols come from mlx_lm_compat,
    never a hard-coded path, and on the installed mlx-lm they bind with no
    error, so an armed route cannot silently run stock after an mlx-lm
    upgrade that only moved the classes."""
    import inspect

    from vllm_mlx import moe_kernels
    from vllm_mlx.mlx_lm_compat import resolve

    Qwen3NextSparseMoeBlock = resolve("qwen3_next.Qwen3NextSparseMoeBlock")
    src = inspect.getsource(moe_kernels)
    for old in ("mlx_lm.models.switch_layers", "mlx_lm.models.qwen3_next"):
        assert old not in src, f"moe_kernels hard-codes {old}"
    targets, errors = moe_kernels._resolve_targets()
    assert errors == []
    assert [stock for stock, _ in targets] == [Qwen3NextSparseMoeBlock]
    assert moe_kernels._swiglu_class() is not None
    assert set(moe_kernels.status()) == {"armed", "blocks", "skipped", "error"}


def test_181_vision_unified_is_inert_until_installed():
    """#181 patches mlx-lm's BatchKVCache class and wraps RoPE modules, so
    nothing may do it at import: a route without ``--vision-unified`` must
    run stock mlx-lm. (The #181 tests restore the class after installing.)"""
    import importlib

    from mlx_lm.models.cache import BatchKVCache

    import vllm_mlx.vision_unified as vu

    importlib.reload(vu)
    assert not getattr(BatchKVCache.merge, "__vllm_mlx_181__", False)
    assert not getattr(BatchKVCache.extract, "__vllm_mlx_181__", False)
    model = _tiny_qwen3_5()
    for layer in model.language_model.layers:
        if not layer.is_linear:
            assert type(layer.self_attn.rope).__name__ == "RoPE"


def test_181_rope_dispatch_without_positions_is_bit_identical():
    """With the #181 dispatch installed and no media positions set, every
    text forward is the stock nn.RoPE call: logits bit-equal."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from vllm_mlx import vision_unified as vu

    model = _tiny_qwen3_5().language_model
    tokens = mx.array([[1, 5, 9, 2, 7, 3]])
    before = model(tokens, cache=make_prompt_cache(model))
    assert vu.install_mrope(model, [2, 1, 1]) > 0
    after = model(tokens, cache=make_prompt_cache(model))
    assert mx.array_equal(before, after)


def test_181_text_requests_take_no_media_branch():
    """Every #181 seam in the scheduler keys on ``media_of(request)``; it
    must be None for anything but the unified engine's MediaInputs, so a
    text request (and every request on a flag-off route) takes the
    unchanged path."""
    from types import SimpleNamespace

    import numpy as np

    from vllm_mlx import vision_unified as vu
    from vllm_mlx.request import Request, SamplingParams

    for images in (None, [], ["data:image/png;base64,AAAA"], [{"url": "x"}]):
        r = Request(
            request_id="r",
            prompt=[1, 2],
            sampling_params=SamplingParams(max_tokens=1),
            images=images,
        )
        assert vu.media_of(r) is None
    m = vu.MediaInputs(
        input_ids=[1], pixel_values=np.zeros(1), image_grid_thw=np.zeros(3)
    )
    assert vu.media_of(SimpleNamespace(images=[m])) is m


def test_181_off_route_server_seams_equal_engine_is_mllm():
    """Flag off, the two server seams are the old ``engine.is_mllm`` reads."""
    from types import SimpleNamespace

    from vllm_mlx.vision_unified_engine import engine_serves_media, request_is_mllm

    img = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
    ]
    for flag in (False, True):
        eng = SimpleNamespace(is_mllm=flag)
        assert request_is_mllm(eng, img) is flag
        assert engine_serves_media(eng) is flag


def test_181_different_images_never_share_a_key_past_the_image():
    """#181 stage 3: media cache keys carry each image's content digest AND
    grid. Different content, or the same content at another grid (other
    MRoPE positions, other delta), must part at the first placeholder; the
    same image and text must give the same key (re-sends hit)."""
    import numpy as np

    from vllm_mlx import vision_unified as vu

    ids = [5, 6, 9, 9, 9, 9, 7, 8]
    g = np.array([[1, 2, 2]])
    k = vu.media_cache_key(ids, 9, (b"a" * 32,), g)
    assert k == vu.media_cache_key(ids, 9, (b"a" * 32,), g)
    for other in (
        vu.media_cache_key(ids, 9, (b"b" * 32,), g),
        vu.media_cache_key(ids, 9, (b"a" * 32,), np.array([[1, 1, 4]])),
    ):
        assert other[:2] == k[:2] == [5, 6] and other[2] != k[2]
    assert vu.media_cache_key(ids, 9, (None,), g) is None


def test_181_snapshots_carry_no_rope_delta():
    """A cached entry never carries a delta of its own (stock
    ``BatchKVCache.extract``): a media restore recomputes the delta from the
    request's own positions, which its key prefix fixes, so an entry can
    never be restored with another delta; a text restore gets none."""
    import mlx.core as mx
    from mlx_lm.models.cache import BatchKVCache, KVCache

    from vllm_mlx import vision_unified as vu

    saved = BatchKVCache.__dict__["merge"]
    flag = vu._BATCH_PATCHED
    vu._BATCH_PATCHED = False
    try:
        vu.install_batch_cache_delta()
        c = KVCache()
        k = mx.zeros((1, 1, 4, 2))
        c.update_and_fetch(k, k)
        c.rope_delta = -3
        merged = BatchKVCache.merge([c])
        assert merged.offset.tolist() == [1]
        assert not hasattr(merged.extract(0), "rope_delta")
        assert not getattr(BatchKVCache.extract, "__vllm_mlx_181__", False)
    finally:
        BatchKVCache.merge = saved
        vu._BATCH_PATCHED = flag


def test_181_image_cap_follows_the_encode_not_the_bytes():
    """#181 image cap: the same image bytes encoded under two caps give two
    grids, and the cache key carries the grid, so they can never cross-hit;
    an image under the cap keeps the uncapped grid (and key)."""
    from types import SimpleNamespace

    import numpy as np
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor
    from PIL import Image

    from vllm_mlx import vision_unified as vu
    from vllm_mlx.vision_unified_engine import apply_image_token_cap

    def grid(cap, size):
        p = SimpleNamespace(
            image_processor=Qwen3VLImageProcessor(
                patch_size=16, merge_size=2, max_pixels=16777216, min_pixels=65536
            )
        )
        apply_image_token_cap(p, cap)
        out = p.image_processor(images=[Image.new("RGB", size)])
        return np.asarray(out["image_grid_thw"]).reshape(-1, 3)

    def key(g):
        n = int(np.prod(g[0])) // 4
        return vu.media_cache_key([1] + [9] * n, 9, (b"z" * 32,), g)

    assert np.array_equal(grid(4096, (640, 480)), grid(0, (640, 480)))
    a, b = grid(4096, (3000, 3000)), grid(1024, (3000, 3000))
    assert key(a)[1] != key(b)[1]


# ------- #158 parallel tool results reach the template in call order


def _158_messages():
    call = lambda i: {  # noqa: E731
        "id": i,
        "type": "function",
        "function": {"name": "read", "arguments": "{}"},
    }
    return [
        {"role": "user", "content": "read both"},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
        {"role": "tool", "tool_call_id": "b", "content": "B-content"},
        {"role": "tool", "tool_call_id": "a", "content": "A-content"},
    ]


def test_158_prepare_orders_tool_results_before_ids_are_lost():
    """A client returns parallel results in completion order; templates that
    render no id pair them with calls by position. The sort must run before
    ``extract_multimodal_content``: on a non-native route that step rewrites
    each result to user text, after which nothing can be ordered."""
    import vllm_mlx.server as srv

    for native in (True, False):
        engine = SimpleNamespace(
            is_mllm=False,
            preserve_native_tool_format=native,
            use_harmony_rendering=False,
        )
        messages, *_ = srv._prepare_chat_messages(engine, _158_messages())
        rendered = "\n".join(str(m.get("content")) for m in messages)
        assert rendered.index("A-content") < rendered.index("B-content"), native

    mllm = SimpleNamespace(
        is_mllm=True, preserve_native_tool_format=True, use_harmony_rendering=False
    )
    messages, *_ = srv._prepare_chat_messages(mllm, _158_messages())
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["a", "b"]


def test_158_responses_path_orders_too():
    """/v1/responses converts through its own extract_multimodal_content call,
    not _prepare_chat_messages."""
    import inspect

    import vllm_mlx.server as srv

    src = inspect.getsource(srv)
    assert src.count("order_tool_results(") >= 2
    assert "order_tool_results(chat_request.messages)" in src


def test_183_mllm_hybrid_prompt_checkpoints_the_system_prefix():
    """A non-rewindable MLLM prompt cache (Inkling 2: short-conv state in
    every layer) must checkpoint the start of the first user turn during
    prefill. Upstream's plan returns ``(None, None)`` for hybrids, and #843 /
    #871 cut only at the conversation boundary near the prompt's end; either
    one taken in a rebase makes every new session pay the full system-prompt
    prefill again."""
    import threading
    from unittest.mock import MagicMock

    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    from vllm_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig
    from vllm_mlx.mllm_batch_generator import MLLMBatchGenerator
    from vllm_mlx.system_kv import TEMPLATE_MARKERS

    assert ("inkling", ("<|message_user|>",), "<|message_model|>") in TEMPLATE_MARKERS

    class Tok:
        all_special_ids = [200000]

        def encode(self, text, add_special_tokens=True):
            return [200000] if text == "<|message_user|>" else []

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen._prefix_checkpoint_lock = threading.Lock()
    gen.processor = MagicMock(tokenizer=Tok())
    gen.prefix_cache = MemoryAwarePrefixCache(
        MagicMock(), MemoryCacheConfig(max_memory_mb=1, min_prefix_tokens=4)
    )
    system = list(range(1, 300))
    prompt = mx.array([system + [200000, 5, 6, 7]])
    hybrid = [ArraysCache(size=1), KVCache()]
    assert gen._prefill_checkpoint_plan(prompt, hybrid) == (len(system), system)


def test_184_persisted_entries_record_class_paths_for_foreign_caches(tmp_path):
    """save_to_disk must not hand a cache mlx-lm cannot rebuild to mlx-lm's
    save_prompt_cache: it drops meta_state and reloads by bare class name, so
    Inkling 2's mlx-vlm CacheList reloaded 0 entries on every route start."""
    import os

    import mlx.core as mx

    from vllm_mlx import memory_cache as mc
    from vllm_mlx.prompt_cache_io import FORK_FORMAT, mlx_lm_round_trips

    vlm_cache = __import__("pytest").importorskip("mlx_vlm.models.cache")
    kv = vlm_cache.KVCache()
    kv.update_and_fetch(mx.zeros((1, 1, 3, 4)), mx.zeros((1, 1, 3, 4)))
    arrays = vlm_cache.ArraysCache(1)
    arrays[0] = mx.zeros((1, 2))
    layer = vlm_cache.CacheList(kv, arrays)
    assert not mlx_lm_round_trips([layer])

    cache = mc.MemoryAwarePrefixCache(
        object(), mc.MemoryCacheConfig(max_memory_mb=10, min_prefix_tokens=1)
    )
    assert cache.store([1, 2, 3], [layer])
    assert cache.save_to_disk(str(tmp_path))
    real_dir = os.path.join(str(tmp_path), cache._provenance_hash)
    _, md = mx.load(os.path.join(real_dir, "entry_0.safetensors"), return_metadata=True)
    assert md.get("vllm_mlx_format") == FORK_FORMAT
    fresh = mc.MemoryAwarePrefixCache(
        object(), mc.MemoryCacheConfig(max_memory_mb=10, min_prefix_tokens=1)
    )
    assert fresh.load_from_disk(str(tmp_path)) == 1


def test_185_dflash_drafter_runs_the_block_driver_and_guards_finishing_rows():
    """The MLLM scheduler must route a dflash drafter to the block driver (the
    MTP driver drafts one token and cannot run it), and a round must never run
    when a row finishes on its pending token: the base path stores that row's
    cache, which must not hold drafts committed after the stop."""
    import inspect

    from vllm_mlx import mllm_dspark, mllm_scheduler

    sched = inspect.getsource(mllm_scheduler)
    assert 'getattr(self, "draft_kind", None) == "dflash"' in sched
    assert "install_dspark_mllm(" in sched
    step = inspect.getsource(mllm_dspark.install_dspark_mllm)
    assert "any(t in batch_gen.stop_tokens for t in pending)" in step
    assert 'reason = "finishing_row"' in step


def test_188_unknown_content_parts_are_rejected_on_every_surface():
    """No API surface may skip a content part it cannot carry: chat parts are
    normalized before either the MLLM branch or extract_multimodal_content
    sees them, Responses and Anthropic conversions raise on unknown types, and
    the app renders the rejection (OpenAI or Anthropic shape) instead of a
    500. A rebase that restores a skipping walker undoes this silently."""
    import inspect

    import pytest

    from vllm_mlx import server
    from vllm_mlx.api import anthropic_adapter, utils
    from vllm_mlx.api.content_parts import ContentPartRejected

    prep = inspect.getsource(server._prepare_chat_messages)
    assert prep.index("normalize_chat_messages(") < prep.index("if is_mllm:")
    assert "normalize_chat_content(" in inspect.getsource(
        utils.extract_multimodal_content
    )
    assert ContentPartRejected in server.app.exception_handlers
    with pytest.raises(ContentPartRejected):
        server._response_content_to_chat_content([{"type": "input_audio"}])
    with pytest.raises(ContentPartRejected):
        utils.extract_multimodal_content(
            [{"role": "user", "content": [{"type": "input_audio"}]}]
        )
    assert "_MESSAGE_BLOCK_TYPES" in inspect.getsource(
        anthropic_adapter._convert_message
    )
    # A tool_result image on a text route is a byte-stable placeholder, never
    # the #65 400 that would end the session; vision routes keep the image.
    assert (
        anthropic_adapter.TOOL_RESULT_IMAGE_PLACEHOLDER
        == "[image omitted: this model route has no vision]"
    )
    anth_prep = inspect.getsource(server._prepare_anthropic_invocation)
    assert anth_prep.index("omit_tool_result_images(") < anth_prep.index(
        "_prepare_chat_messages("
    )
    assert "if not engine_serves_media(engine):" in anth_prep


def test_189_text_files_wrap_deterministically_and_non_text_is_refused():
    """The ``<file>`` wire format decides every cached file prefix: same file
    bytes must give the same part bytes on all three surfaces, and a PDF or
    binary file must be a 400, never decoded into garbage text or dropped."""
    import base64

    import pytest

    from vllm_mlx import server
    from vllm_mlx.api.anthropic_adapter import _document_block_to_text
    from vllm_mlx.api.content_parts import (
        ContentPartRejected,
        base64_file_to_text,
        normalize_chat_content,
    )

    raw = base64.b64encode(b"x = 1\n").decode()
    wrapped = '<file name="a.py">\nx = 1\n\n</file>'
    assert base64_file_to_text("a.py", raw) == wrapped
    part = {"type": "file", "file": {"filename": "a.py", "file_data": raw}}
    assert normalize_chat_content([part]) == [{"type": "text", "text": wrapped}]
    responses_part = {"type": "input_file", "filename": "a.py", "file_data": raw}
    assert server._response_content_to_chat_content([responses_part]) == wrapped
    source = {"type": "text", "data": "x = 1\n"}
    assert _document_block_to_text(source, "a.py") == wrapped
    pdf = base64.b64encode(b"%PDF-1.7").decode()
    for bad in (pdf, "data:application/pdf;base64,AA=="):
        with pytest.raises(ContentPartRejected, match="PDF support is pending"):
            base64_file_to_text("r.pdf", bad)
