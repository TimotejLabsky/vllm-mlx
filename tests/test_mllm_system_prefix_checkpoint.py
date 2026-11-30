# SPDX-License-Identifier: Apache-2.0
"""#183: a non-rewindable MLLM prompt cache checkpoints the system prefix.

Inkling 2 (``inkling2_loop``) gives every layer short-convolution recurrent
state (``CacheList(AttentionSinkKVCache, ArraysCache(4))``), so a stored
prompt can never be trimmed back. Before #183 a new conversation on the same
system prompt with a different first question reused nothing.
"""

import threading
from unittest.mock import MagicMock

import mlx.core as mx
import pytest

USER = 7  # stands in for <|message_user|>
SYSTEM = [3, 11, 12, 13, 14, 15, 16]  # system prompt + tools; 7 = mid-chunk cut


class _Tokenizer:
    all_special_ids = [USER]

    def encode(self, text, add_special_tokens=True):
        if text == "<|message_user|>":
            return [USER]
        if text == "<|im_start|>user\n":
            return [12, 13]  # plain-text tokens on this vocabulary
        return []


def _gen(monkeypatch, *, recurrent=True, min_prefix_tokens=1):
    from mlx_lm.models.cache import ArraysCache, KVCache

    from vllm_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig
    from vllm_mlx.mllm_batch_generator import (
        MLLMBatchGenerator,
        MLLMBatchStats,
        install_chunked_prefill_mllm,
    )

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen._stats = MLLMBatchStats()
    gen._pending_error_responses = []
    gen._aborted_request_ids = set()
    gen._prefill_progress = {}
    gen._prefix_checkpoint_lock = threading.Lock()
    gen._request_prefix_checkpoints = {}
    gen.active_batch = None
    gen.stop_tokens = {1}
    gen.unprocessed_requests = []
    gen._think_suffix_len = 0
    gen.max_kv_size = 0
    gen._has_empty_rotating_cache = lambda cache: False
    gen.processor = MagicMock(tokenizer=_Tokenizer())
    gen.prefix_cache = MemoryAwarePrefixCache(
        MagicMock(),
        MemoryCacheConfig(max_memory_mb=1, min_prefix_tokens=min_prefix_tokens),
    )

    def make_cache(*_a, **_k):
        return [ArraysCache(size=1), KVCache()] if recurrent else [KVCache()]

    monkeypatch.setattr("mlx_lm.models.cache.make_prompt_cache", make_cache)
    chunks = []

    class LanguageModel:
        def __call__(self, tokens, cache, **_kwargs):
            chunks.append(tokens.reshape(-1).tolist())
            kv = cache[-1]
            if recurrent:  # running token count = the "recurrent" state
                prev = 0 if cache[0][0] is None else int(cache[0][0].item())
                cache[0][0] = mx.array([[prev + tokens.shape[1]]])
            start = int(kv.offset)
            values = mx.arange(start + 1, start + 1 + tokens.shape[1]).reshape(
                1, 1, -1, 1
            )
            kv.update_and_fetch(values, values + 100)
            return mx.zeros((1, tokens.shape[1], 4))

    gen.language_model = LanguageModel()
    gen._next = lambda: []
    gen._preprocess_request = lambda _: None
    install_chunked_prefill_mllm(gen, budget=4)
    return gen, chunks


def _run(gen, request_id, tokens, max_steps=40):
    from vllm_mlx.mllm_batch_generator import MLLMBatchRequest

    req = MLLMBatchRequest(uid=len(request_id), request_id=request_id, prompt="x")
    req.input_ids = mx.array([tokens])
    req.is_text_only = True
    req.temperature = 0.0
    req.top_p = 1.0
    gen.active_batch = None
    gen.unprocessed_requests.append(req)
    for _ in range(max_steps):
        gen._next()
        if gen._partial is None and req not in gen.unprocessed_requests:
            return req
    raise AssertionError("interleaved prefill did not finish")


def _prefilled(chunks):
    """Prompt tokens run through the model (the fake decode step feeds [0])."""
    return sum(len(c) for c in chunks if c != [0])


def test_first_subsequence():
    from vllm_mlx.mllm_batch_generator import _first_subsequence

    assert _first_subsequence([1, 2, 3, 2, 3], (2, 3)) == 1
    assert _first_subsequence([1, 2, 4, 2, 3], (2, 3)) == 3
    assert _first_subsequence([1, 2], (2, 3)) is None
    assert _first_subsequence([1, 2], ()) is None


def test_inkling_marker_is_in_the_family_table():
    from vllm_mlx.system_kv import TEMPLATE_MARKERS, detect_template_markers

    families = [f for f, _m, _g in TEMPLATE_MARKERS]
    # Bare "[INST]" stays last: it is the likeliest to occur inside content.
    assert families[-1] == "mistral" and "inkling" in families
    prompt = "<|message_system|><|content_text|>sys<|end_message|><|message_user|>"
    assert detect_template_markers(prompt)[0] == "inkling"


def test_plan_cuts_at_first_user_turn(monkeypatch):
    gen, _ = _gen(monkeypatch)
    from mlx_lm.models.cache import ArraysCache, KVCache

    prompt = SYSTEM + [USER, 21, 22, USER, 23]
    at, key = gen._prefill_checkpoint_plan(
        mx.array([prompt]), [ArraysCache(size=1), KVCache()]
    )
    assert at == len(SYSTEM) and key == SYSTEM


def test_plan_skips_rewindable_cache_and_short_or_resident_prefix(monkeypatch):
    from mlx_lm.models.cache import ArraysCache, KVCache

    prompt = mx.array([SYSTEM + [USER, 21, 22]])
    gen, _ = _gen(monkeypatch)
    # Plain KV caches are trimmed back at fetch (LCP): no checkpoint needed.
    assert gen._prefill_checkpoint_plan(prompt, [KVCache()]) == (None, None)
    # No user marker: nothing to anchor.
    assert gen._prefill_checkpoint_plan(
        mx.array([SYSTEM + [21, 22]]), [ArraysCache(size=1), KVCache()]
    ) == (None, None)
    # Already resident.
    gen.prefix_cache.store(SYSTEM, [KVCache()], evict_prefixes=False)
    assert gen._prefill_checkpoint_plan(prompt, [ArraysCache(size=1), KVCache()]) == (
        None,
        None,
    )
    # Below min_prefix_tokens: fetch would refuse to serve it anyway.
    gen, _ = _gen(monkeypatch, min_prefix_tokens=64)
    assert gen._prefill_checkpoint_plan(prompt, [ArraysCache(size=1), KVCache()]) == (
        None,
        None,
    )


def test_text_encoded_markers_of_other_families_are_ignored(monkeypatch):
    """SYSTEM contains [12, 13] = '<|im_start|>user\\n' as plain text; ChatML
    is tried first, but its encoding does not start with a special token."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    gen, _ = _gen(monkeypatch)
    at, _key = gen._prefill_checkpoint_plan(
        mx.array([SYSTEM + [USER, 21]]), [ArraysCache(size=1), KVCache()]
    )
    assert at == len(SYSTEM)


def test_no_processor_means_no_checkpoint(monkeypatch):
    from mlx_lm.models.cache import ArraysCache, KVCache

    gen, _ = _gen(monkeypatch)
    del gen.processor
    assert gen._prefill_checkpoint_plan(
        mx.array([SYSTEM + [USER, 21]]), [ArraysCache(size=1), KVCache()]
    ) == (None, None)


def test_second_session_reuses_the_system_prefix(monkeypatch):
    """The issue #152 scenario: same system prompt, different first question."""
    gen, chunks = _gen(monkeypatch)
    first = SYSTEM + [USER, 21, 22, 23, 24, 25]
    _run(gen, "session-1", first)

    # Prefill stopped at the boundary (chunk budget 4: the second chunk is cut to 3).
    assert _prefilled(chunks) == len(first), chunks
    assert chunks[:2] == [SYSTEM[:4], SYSTEM[4:]]
    # Both the system checkpoint and the full prompt are resident.
    assert SYSTEM in gen.prefix_cache and first in gen.prefix_cache
    stored, remaining = gen.prefix_cache.fetch(SYSTEM)
    assert remaining == []
    assert int(stored[0][0].item()) == len(SYSTEM)  # recurrent state at the cut
    assert stored[1].offset == len(SYSTEM)

    chunks.clear()
    second = SYSTEM + [USER, 31, 32, 33, 34, 35]
    req = _run(gen, "session-2", second)
    assert req.cached_tokens == len(SYSTEM)
    assert _prefilled(chunks) == len(second) - len(SYSTEM)
    # The non-rewindable full prompt did not evict the shared prefix.
    assert SYSTEM in gen.prefix_cache and second in gen.prefix_cache


def test_follow_up_turn_still_hits_the_full_prompt(monkeypatch):
    gen, chunks = _gen(monkeypatch)
    first = SYSTEM + [USER, 21, 22, 23, 24, 25]
    _run(gen, "turn-1", first)
    chunks.clear()
    follow_up = first + [41, 42, USER, 43, 44]
    req = _run(gen, "turn-2", follow_up)
    assert req.cached_tokens == len(first)
    assert _prefilled(chunks) == len(follow_up) - len(first)


@pytest.mark.parametrize("recurrent", [True, False])
def test_cold_state_is_unchanged_by_the_cut(monkeypatch, recurrent):
    """The cold request continues from a clone of the checkpoint; its final
    prompt state must equal an uncut run's."""
    prompt = SYSTEM + [USER, 21, 22, 23, 24, 25]
    gen, _ = _gen(monkeypatch, recurrent=recurrent)
    _run(gen, "cut", prompt)
    stored, remaining = gen.prefix_cache.fetch(prompt)
    if not recurrent:
        # Rewindable: stored at completion only, no checkpoint entry.
        assert SYSTEM not in gen.prefix_cache
        return
    assert remaining == []
    assert int(stored[0][0].item()) == len(prompt)
    assert stored[1].keys.reshape(-1).tolist() == list(range(1, len(prompt) + 1))


def _filled(cache_list, n):
    from mlx_lm.models.cache import ArraysCache

    for c in cache_list:
        if isinstance(c, ArraysCache):
            c[0] = mx.array([[n]])
        else:
            v = mx.arange(1, n + 1).reshape(1, 1, -1, 1)
            c.update_and_fetch(v, v + 100)
    return cache_list


@pytest.mark.parametrize("recurrent", [True, False])
def test_prompt_resumed_from_a_hit_is_stored_for_hybrids(monkeypatch, recurrent):
    """A prefix hit with a short remainder runs outside both prefill paths
    that store: without this, the next turn falls back to the restored entry
    (Studio e2e 2026-11-30: an exact re-send got only the system prefix)."""
    from types import SimpleNamespace

    from mlx_lm.models.cache import ArraysCache, KVCache

    gen, _ = _gen(monkeypatch)
    prompt = SYSTEM + [USER, 31, 32]
    req = SimpleNamespace(
        request_id="hit", input_ids=mx.array([prompt]), is_text_only=True
    )
    gen._prefix_cache_key = lambda r: prompt
    cache = _filled(
        [ArraysCache(size=1), KVCache()] if recurrent else [KVCache()],
        len(prompt),
    )
    logits = mx.array([[0.0, 1.0, 0.0, 0.0]])
    assert gen._publish_prompt_after_hit(req, cache, logits) is recurrent
    assert (prompt in gen.prefix_cache) is recurrent
    if recurrent:
        aux = gen.prefix_cache.fetch_exact_auxiliary(prompt)
        assert aux["last_logits"].tolist() == logits.tolist()


def test_hit_branch_calls_the_store():
    import inspect

    from vllm_mlx.mllm_batch_generator import MLLMBatchGenerator

    src = inspect.getsource(MLLMBatchGenerator._process_prompts)
    assert "self._publish_prompt_after_hit(req, request_cache, last_logits)" in src
