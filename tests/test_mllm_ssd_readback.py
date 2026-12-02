"""PATCHES.md #193 — the MLLM path's SSD tier is read back, not write-only.

Before #193 the MLLM prefix cache spilled evictions to ``SSDCacheTier`` and
nothing on the MLLM path ever called ``check_ssd``; the KVCache/ArraysCache
serializers also could not snapshot Inkling 2's mlx-vlm
``CacheList(AttentionSinkKVCache, ArraysCache)`` at all. These tests pin the
class-preserving round trip, the promotion gates and the scheduler wiring.
"""

import asyncio
import os
import time
from types import SimpleNamespace

import mlx.core as mx
import pytest

from vllm_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig
from vllm_mlx.ssd_cache import (
    SSDCacheConfig,
    SSDCacheTier,
    rebuild_fork_legacy_layers,
)

vlm_cache = pytest.importorskip("mlx_vlm.models.cache")
from mlx_lm.models import cache as lm_cache  # noqa: E402


def _kv(n, seed=0, dtype=mx.float16):
    mx.random.seed(seed)
    k = mx.random.normal((1, 2, n, 8)).astype(dtype)
    v = mx.random.normal((1, 2, n, 8)).astype(dtype)
    return k, v


def _vlm_hybrid(n, seed=0):
    kv = vlm_cache.KVCache()
    kv.update_and_fetch(*_kv(n, seed))
    arr = vlm_cache.ArraysCache(2)
    mx.random.seed(seed + 1)
    arr[0] = mx.random.normal((1, 3, 16))
    arr[1] = mx.random.normal((1, 3, 24))
    return vlm_cache.CacheList(kv, arr)


def _eq(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(mx.all(a == b))


def _tier(tmp_path, preserving=True):
    tier = SSDCacheTier(
        SSDCacheConfig(cache_dir=str(tmp_path / "ssd"), class_preserving=preserving)
    )
    tier.start_writer()
    return tier


def _drain(tier, n=1, timeout=10.0):
    deadline = time.time() + timeout
    while tier._index.get_entry_count() < n and time.time() < deadline:
        time.sleep(0.02)
    assert tier._index.get_entry_count() >= n


def _round_trip(tier, key, cache, aux=None):
    assert tier.enqueue_spill(tuple(key), cache, 1000, auxiliary=aux)
    _drain(tier)
    meta = tier.lookup_ssd(tuple(key))
    read = tier.read_entry_with_auxiliary(tuple(key), meta["file_path"])
    assert read is not None
    layers, aux_np = read
    return rebuild_fork_legacy_layers(layers), aux_np


def test_old_serializers_cannot_spill_an_inkling_layer(tmp_path):
    """The claim behind 'write-only' is narrower on Inkling: the text tier's
    serializers refuse the hybrid CacheList at snapshot, so nothing was even
    written for it."""
    tier = _tier(tmp_path, preserving=False)
    try:
        assert not tier.enqueue_spill((1, 2, 3), [_vlm_hybrid(3)], 100)
    finally:
        tier.close()


def test_vlm_hybrid_cache_list_round_trips_with_logits(tmp_path):
    tier = _tier(tmp_path)
    try:
        cache = [_vlm_hybrid(5, seed=s) for s in (0, 7)]
        logits = mx.random.normal((1, 32)).astype(mx.bfloat16)
        back, aux_np = _round_trip(tier, range(5), cache, {"last_logits": logits})
    finally:
        tier.close()
    for orig, got in zip(cache, back):
        assert type(got) is vlm_cache.CacheList
        kv, arr = got.caches
        assert type(kv) is vlm_cache.KVCache and type(arr) is vlm_cache.ArraysCache
        assert kv.offset == 5
        for a, b in zip(orig.caches[0].state, kv.state):
            assert _eq(a, b)
        for a, b in zip(orig.caches[1].cache, arr.cache):
            assert _eq(a, b)
    arr_np, dt = aux_np["last_logits"]
    assert dt == "bfloat16"
    assert _eq(mx.array(arr_np).astype(mx.bfloat16), logits)


def test_rotating_window_and_bf16_survive(tmp_path):
    """A sliding-window layer must come back as a rotating cache with its
    window, not as a plain KVCache with stray attributes (what the text
    tier's reconstruction builds)."""
    rot = lm_cache.RotatingKVCache(max_size=4, keep=0)
    for i in range(6):
        rot.update_and_fetch(*_kv(1, seed=i, dtype=mx.bfloat16))
    plain = lm_cache.KVCache()
    plain.update_and_fetch(*_kv(6, dtype=mx.bfloat16))
    tier = _tier(tmp_path)
    try:
        back, aux_np = _round_trip(tier, range(6), [rot, plain])
    finally:
        tier.close()
    assert aux_np == {}
    assert type(back[0]) is lm_cache.RotatingKVCache
    assert back[0].max_size == 4 and back[0].offset == rot.offset
    assert type(back[1]) is lm_cache.KVCache and back[1].offset == 6
    k0, v0 = rot.state[:2]
    k1, v1 = back[0].state[:2]
    assert _eq(k0, k1) and _eq(v0, v1)
    assert back[1].keys.dtype == mx.bfloat16


@pytest.mark.skipif(
    not hasattr(vlm_cache, "AttentionSinkKVCache"), reason="mlx-vlm < 0.8"
)
def test_attention_sink_window_and_true_offset_survive(tmp_path):
    """Inkling 2's attention layer (mlx-vlm 0.8+): window and the offset
    past the window come back."""
    sink = vlm_cache.AttentionSinkKVCache(4)
    for s in range(3):  # 9 tokens through a 4-row window
        sink.update_and_fetch(*_kv(3, seed=s))
    layer = vlm_cache.CacheList(sink, vlm_cache.ArraysCache(1))
    layer.caches[1][0] = mx.zeros((1, 2))
    tier = _tier(tmp_path)
    try:
        back, _ = _round_trip(tier, range(9), [layer])
    finally:
        tier.close()
    got = back[0].caches[0]
    assert type(got) is vlm_cache.AttentionSinkKVCache
    assert (got.max_size, got.offset) == (4, 9)
    for a, b in zip(sink.state, got.state):
        assert _eq(a, b)


def test_text_tier_format_unchanged(tmp_path):
    """class_preserving defaults off: the text tier still writes KVCache
    layers and no auxiliary, whatever the caller passes."""
    import json

    tier = _tier(tmp_path, preserving=False)
    try:
        kv = lm_cache.KVCache()
        kv.update_and_fetch(*_kv(4))
        tier.enqueue_spill((1, 2, 3, 4), [kv], 100, auxiliary={"x": mx.zeros(2)})
        _drain(tier)
        meta = tier.lookup_ssd((1, 2, 3, 4))
        with open(
            os.path.join(tier._data_dir, meta["file_path"], "manifest.json")
        ) as f:
            manifest = json.load(f)
    finally:
        tier.close()
    assert manifest["layers"][0]["layer_type"] == "KVCache"
    assert "auxiliary" not in manifest


# --- promotion through the generator + scheduler ---------------------------


def _generator(tmp_path, think_suffix=0, max_mb=64):
    from vllm_mlx.memory_pressure import PressureManager
    from vllm_mlx.mllm_batch_generator import MLLMBatchGenerator
    from vllm_mlx.mllm_scheduler import _ssd_spillable_key

    pc = MemoryAwarePrefixCache(
        object(), MemoryCacheConfig(max_memory_mb=max_mb, min_prefix_tokens=4)
    )
    tier = _tier(tmp_path)
    pc.set_ssd_tier(tier, spill_filter=_ssd_spillable_key)
    bg = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    bg.prefix_cache = pc
    bg._think_suffix_len = think_suffix
    bg._pressure = PressureManager(0)
    bg.unprocessed_requests = []
    return bg, pc, tier


def _req(ids, rid="req-1"):
    return SimpleNamespace(
        request_id=rid,
        input_ids=mx.array(ids)[None, :],
        is_text_only=True,
        images=None,
        videos=None,
        audio=None,
    )


def _scheduler(bg, tier):
    from vllm_mlx.mllm_scheduler import MLLMScheduler

    sched = MLLMScheduler.__new__(MLLMScheduler)
    sched._ssd_tier = tier
    sched.batch_generator = bg
    return sched


def test_evicted_hybrid_entry_promotes_back_with_its_logits(tmp_path):
    bg, pc, tier = _generator(tmp_path)
    try:
        ids = list(range(10, 30))
        logits = mx.random.normal((1, 16))
        entry = pc.prepare_store(ids, [_vlm_hybrid(20)], {"last_logits": logits})
        assert pc.commit_prepared(entry)
        pc._evict_lru()
        _drain(tier)
        assert ids not in pc

        req = _req(ids)
        bg.unprocessed_requests = [req]
        n = asyncio.run(_scheduler(bg, tier)._promote_ssd_candidates(bg))
        assert n == 1
        assert ids in pc
        aux = pc.fetch_exact_auxiliary(ids)
        assert _eq(aux["last_logits"], logits)
        cached, remaining = pc.fetch(ids)
        assert remaining == [] and type(cached[0]) is vlm_cache.CacheList
        assert tier.get_stats()["ssd_hits"] == 1
        # considered once: a second pass does nothing
        assert asyncio.run(_scheduler(bg, tier)._promote_ssd_candidates(bg)) == 0
    finally:
        tier.close()


def test_prefix_entry_promotes_for_a_longer_prompt(tmp_path):
    bg, pc, tier = _generator(tmp_path, think_suffix=2)
    try:
        prefix = list(range(100, 120))
        assert pc.store(prefix, [_vlm_hybrid(20)])
        pc._evict_lru()
        _drain(tier)
        prompt = prefix + [7, 8, 9, 5, 6]
        cand = bg.ssd_promotion_candidate(_req(prompt))
        assert cand["match_type"] == "prefix"
        assert list(cand["matched_key"]) == prefix
    finally:
        tier.close()


def test_no_promotion_when_ram_already_serves_as_much(tmp_path):
    bg, pc, tier = _generator(tmp_path)
    try:
        ids = list(range(200, 220))
        assert pc.store(ids, [_vlm_hybrid(20)])
        pc._evict_lru()
        _drain(tier)
        assert pc.store(ids, [_vlm_hybrid(20)])  # resident again
        assert bg.ssd_promotion_candidate(_req(ids + [1, 2])) is None
    finally:
        tier.close()


def test_media_keys_are_not_spilled(tmp_path):
    bg, pc, tier = _generator(tmp_path)
    try:
        key = [5, 6, -11, -12, -13, 7, 8]
        assert pc.store(key, [_vlm_hybrid(7)])
        pc._evict_lru()
        assert tier._spill_queue.empty()
        time.sleep(0.2)
        assert tier._index.get_entry_count() == 0
    finally:
        tier.close()


def test_pressure_gate_refuses_a_promotion(tmp_path):
    bg, pc, tier = _generator(tmp_path)

    class Hot:
        def under_pressure(self):
            return True

    class Tight:
        def under_pressure(self):
            return False

        def threshold_bytes(self):
            return None

        def ceiling_bytes(self):
            return mx.get_active_memory() + 1000

    try:
        bg._pressure = Hot()
        assert not bg.ssd_promotion_allowed(10)
        bg._pressure = Tight()
        assert bg.ssd_promotion_allowed(10)
        assert not bg.ssd_promotion_allowed(10_000)
    finally:
        tier.close()


def test_oversized_entry_is_not_a_candidate(tmp_path):
    bg, pc, tier = _generator(tmp_path)
    try:
        ids = list(range(300, 320))
        assert pc.store(ids, [_vlm_hybrid(20)])
        pc._evict_lru()
        _drain(tier)
        pc._max_memory = 10  # budget shrank below the entry
        assert bg.ssd_promotion_candidate(_req(ids)) is None
    finally:
        tier.close()
