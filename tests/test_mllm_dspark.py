"""PATCHES.md #185 — the token contract of block speculative decoding on the
batched MLLM path (``vllm_mlx/mllm_dspark.py``).

mlx-vlm's round (``DFlashBatch.step``) is replaced by a scripted stand-in, so
these tests pin what the fork owns: emit order, finishing inside a drafted
run, the completion-store trim count, budgets, bypasses, bootstrap capture
and failure fallback. The real round runs in scripts/fork/e2e_mllm_dspark.py.
"""

import sys
import types
from types import SimpleNamespace

import mlx.core as mx
import pytest

STOP = 99
FEAT = 4


class _Request(SimpleNamespace):
    pass


def _request(uid, **kw):
    base = dict(
        uid=uid,
        request_id=f"req-{uid}",
        mllm_draft=True,
        has_media=False,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        num_tokens=0,
        output_tokens=[],
    )
    base.update(kw)
    return _Request(**base)


class _Batch:
    def __init__(self, requests, y, max_tokens):
        self.requests = list(requests)
        self.uids = [r.uid for r in requests]
        self.request_ids = [r.request_id for r in requests]
        self.y = mx.array(y)
        self.logprobs = [mx.zeros((1,))] * len(requests)
        self.max_tokens = list(max_tokens)
        self.num_tokens = [0] * len(requests)
        self.cache = ["cache"]
        self.logits_processors = None
        self.samplers = None
        self.decode_rope_deltas = None

    def __len__(self):
        return len(self.uids)

    def filter(self, keep):
        for name in ("requests", "uids", "request_ids", "max_tokens", "num_tokens"):
            setattr(self, name, [getattr(self, name)[k] for k in keep])
        self.y = self.y[mx.array(keep)]

    def extract_cache(self, idx):
        return f"cache-{self.uids[idx]}"


class _LM:
    """Target language model: logits favour token 7, features are ones."""

    def __init__(self):
        self.calls = []

    def __call__(self, tokens, cache=None, capture_layer_ids=None, **kw):
        self.calls.append(capture_layer_ids)
        b, t = tokens.shape
        logits = mx.zeros((b, t, 128))
        logits[..., 7] = 5.0
        hidden = [mx.ones((b, t, FEAT // 2)) for _ in range(2)]
        return SimpleNamespace(logits=logits, hidden_states=hidden)


class _Gen:
    """Minimal MLLMBatchGenerator: ``_next`` keeps the base contract
    (``_step`` feeds the pending token, then the pending token is emitted)."""

    def __init__(self, batch):
        self.active_batch = batch
        self.language_model = _LM()
        self.model = object()
        self.stop_tokens = {STOP}
        self.sampler = lambda lp: mx.argmax(lp, axis=-1)
        self._prefill_progress = {}
        self.stored = []
        self.plain_steps = 0

    def _step(self, input_tokens, cache, *a, **kw):
        self.plain_steps += 1
        out = self.language_model(input_tokens, cache=cache)
        lp = out.logits[:, -1, :]
        return mx.argmax(lp, axis=-1), list(lp)

    def _maybe_store_prefix_cache(self, batch, end_idx):
        self.stored.append([(batch.uids[e], batch.num_tokens[e]) for e in end_idx])

    def _next(self):
        from vllm_mlx.mllm_batch_generator import MLLMBatchResponse

        batch = self.active_batch
        if batch is None:
            return []
        y = batch.y
        batch.y, batch.logprobs = self._step(
            y[:, None], batch.cache, batch.logits_processors, None, batch.samplers
        )
        out, keep, end = [], [], []
        for i, (tok, uid) in enumerate(zip(y.tolist(), list(batch.uids))):
            batch.num_tokens[i] += 1
            batch.requests[i].output_tokens.append(tok)
            finish = None
            if tok in self.stop_tokens:
                finish = "stop"
            elif batch.num_tokens[i] >= batch.max_tokens[i]:
                finish = "length"
            (end if finish else keep).append(i)
            out.append(
                MLLMBatchResponse(
                    uid=uid,
                    request_id=batch.request_ids[i],
                    token=tok,
                    logprobs=mx.zeros((1,)),
                    finish_reason=finish,
                )
            )
        self._maybe_store_prefix_cache(batch, end)
        if end:
            if keep:
                batch.filter(keep)
            else:
                self.active_batch = None
        return out


class _Draft:
    def __init__(self):
        self.config = SimpleNamespace(target_layer_ids=[1, 2], block_size=8)
        self.accept_lens, self.draft_lens = [], []

    def reset(self, model):
        self.accept_lens, self.draft_lens = [], []

    def make_cache(self):
        return ["draft-cache"]


@pytest.fixture
def fake_mlx_vlm(monkeypatch):
    """Scripted ``DFlashBatch``: each step pops one row list per call."""
    script = {"rounds": [], "calls": [], "raise": None}

    class FakeDFlashBatch:
        def step(self, budgets, positions, thinking_budget_criteria=None):
            script["calls"].append(
                {
                    "budgets": list(budgets),
                    "positions": list(positions),
                    "bonus": list(self.bonus),
                    "hidden_lens": [h.shape[1] for h in self.hidden],
                }
            )
            if script["raise"] is not None:
                raise script["raise"]
            rows = script["rounds"].pop(0)
            rows = [row[:b] for row, b in zip(rows, budgets)]
            self.hidden = [mx.ones((1, len(r), FEAT)) for r in rows]
            for r in rows:
                self.draft.accept_lens.append(len(r) - 1)
                self.draft.draft_lens.append(7)
            return rows

    dflash = types.ModuleType("mlx_vlm.speculative.dflash")
    dflash.DFlashBatch = FakeDFlashBatch
    dflash._dflash_block_total = lambda draft, size: size or 8
    dflash._supports_positioned_target_sampling = lambda s: False
    common = types.ModuleType("mlx_vlm.speculative.common")
    common._SpeculativeSamplerRNG = lambda draft, enabled: SimpleNamespace()
    monkeypatch.setitem(sys.modules, "mlx_vlm.speculative.dflash", dflash)
    monkeypatch.setitem(sys.modules, "mlx_vlm.speculative.common", common)
    return script


def _install(gen):
    from vllm_mlx.mllm_dspark import install_dspark_mllm

    draft = _Draft()
    install_dspark_mllm(gen, draft)
    return draft


def _tokens(responses):
    return [(r.uid, r.token, r.finish_reason) for r in responses]


def test_new_row_bootstraps_with_a_capture_step_then_rounds_run(fake_mlx_vlm):
    gen = _Gen(_Batch([_request(1)], [10], [100]))
    _install(gen)
    first = gen._next()
    assert _tokens(first) == [(1, 10, None)]
    assert fake_mlx_vlm["calls"] == []  # no state yet: plain step with capture
    assert gen.language_model.calls == [[1, 2]]

    fake_mlx_vlm["rounds"].append([[21, 22, 23, 30]])
    second = gen._next()
    # pending 7 (from the capture step), then the accepted drafts, same call
    assert _tokens(second) == [
        (1, 7, None),
        (1, 21, None),
        (1, 22, None),
        (1, 23, None),
    ]
    assert all(r.from_draft for r in second[1:])
    call = fake_mlx_vlm["calls"][0]
    assert call["bonus"] == [7] and call["hidden_lens"] == [1]
    # 100 max, 1 emitted, pending 7 emitted this step -> 98 left for the round
    assert call["budgets"] == [98]
    assert gen.active_batch.y.tolist() == [30]  # the new bonus is pending
    assert gen.active_batch.num_tokens == [5]

    fake_mlx_vlm["rounds"].append([[40]])
    third = gen._next()
    assert _tokens(third) == [(1, 30, None)]
    stats = gen.get_mtp_stats()
    assert stats["implementation"] == "dspark"
    assert stats["rounds"] == 2 and stats["accepted"] == 3 and stats["errors"] == 0


def test_stop_inside_drafted_run_finishes_there_and_trims_the_rest(fake_mlx_vlm):
    gen = _Gen(_Batch([_request(1)], [10], [100]))
    _install(gen)
    gen._next()
    fake_mlx_vlm["rounds"].append([[21, STOP, 23, 24, 30]])
    out = gen._next()
    assert _tokens(out) == [(1, 7, None), (1, 21, None), (1, STOP, "stop")]
    assert gen.active_batch is None
    # emitted: 10, 7, 21, STOP = 4; committed but unemitted: 23, 24 = 2
    assert gen.stored[-1] == [(1, 6)]


def test_max_tokens_is_exact_through_drafted_tokens(fake_mlx_vlm):
    gen = _Gen(_Batch([_request(1)], [10], [6]))
    _install(gen)
    gen._next()  # emits 10 (1/6)
    fake_mlx_vlm["rounds"].append([[21, 22, 23, 24, 25, 26, 30]])
    out = gen._next()
    # budget 6 - 1 - 1 = 4 tokens from the round: 21 22 23 + bonus 24
    assert fake_mlx_vlm["calls"][0]["budgets"] == [4]
    assert _tokens(out) == [(1, 7, None), (1, 21, None), (1, 22, None), (1, 23, None)]
    assert gen.active_batch.num_tokens == [5]
    out = gen._next()  # pending 24 is the 6th token -> length
    assert _tokens(out) == [(1, 24, "length")]
    assert gen.active_batch is None


def test_pending_stop_token_takes_a_plain_capture_step(fake_mlx_vlm):
    gen = _Gen(_Batch([_request(1)], [10], [100]))
    _install(gen)
    gen._next()
    gen.active_batch.y = mx.array([STOP])
    out = gen._next()
    assert _tokens(out) == [(1, STOP, "stop")]
    assert fake_mlx_vlm["calls"] == []
    assert gen.get_mtp_stats()["bypass_counts"]["finishing_row"] == 1
    assert gen.stored[-1] == [(1, 2)]  # nothing committed past the stop


def test_logits_processors_and_mixed_sampling_bypass_rounds(fake_mlx_vlm):
    gen = _Gen(_Batch([_request(1), _request(2, temperature=0.7)], [10, 11], [50, 50]))
    _install(gen)
    gen._next()
    gen._next()
    assert fake_mlx_vlm["calls"] == []
    assert gen.get_mtp_stats()["bypass_counts"]["mixed_sampling"] >= 1
    assert gen.language_model.calls[-1] == [1, 2]  # features still captured

    gen2 = _Gen(_Batch([_request(3)], [10], [50]))
    gen2.active_batch.logits_processors = [[lambda ctx, lg: lg]]
    _install(gen2)
    gen2._next()
    gen2._next()
    assert gen2.get_mtp_stats()["bypass_counts"]["logits_processors"] >= 1


def test_rows_not_opted_in_use_the_original_step(fake_mlx_vlm):
    gen = _Gen(_Batch([_request(1, mllm_draft=False)], [10], [50]))
    _install(gen)
    gen._next()
    gen._next()
    assert fake_mlx_vlm["calls"] == []
    assert gen.language_model.calls == [None, None]


def test_round_failure_falls_back_and_disables_after_repeats(fake_mlx_vlm):
    from vllm_mlx import mllm_dspark

    gen = _Gen(_Batch([_request(1)], [10], [1000]))
    _install(gen)
    gen._next()
    fake_mlx_vlm["raise"] = RuntimeError("boom")
    for _ in range(mllm_dspark._DISABLE_AFTER_ERRORS * 2 + 2):
        out = gen._next()
        assert len(out) == 1  # decoding continues plainly
    stats = gen.get_mtp_stats()
    assert stats["errors"] == mllm_dspark._DISABLE_AFTER_ERRORS
    assert stats["disabled"] and "boom" in stats["disabled_reason"]


def test_a_row_leaving_drops_its_drafter_state(fake_mlx_vlm):
    gen = _Gen(_Batch([_request(1), _request(2)], [10, STOP], [100, 100]))
    _install(gen)
    out = gen._next()  # row 2 finishes on its first token
    assert (2, STOP, "stop") in _tokens(out)
    fake_mlx_vlm["rounds"].append([[21, 30]])
    out = gen._next()
    assert fake_mlx_vlm["calls"][0]["bonus"] == [7]
    assert _tokens(out) == [(1, 7, None), (1, 21, None)]
