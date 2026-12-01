"""PATCHES.md #184 — persisted prefix-cache entries round-trip caches that
mlx-lm's ``save_prompt_cache`` / ``load_prompt_cache`` cannot (mlx-vlm's
legacy-protocol ``CacheList``: Inkling 2 reloaded 0 entries every time)."""

import json
import os

import mlx.core as mx
import pytest

from vllm_mlx import prompt_cache_io as pio
from vllm_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig

vlm_cache = pytest.importorskip("mlx_vlm.models.cache")
from mlx_lm.models import cache as lm_cache  # noqa: E402


def _kv(n, heads=2, dim=8, seed=0):
    mx.random.seed(seed)
    return mx.random.normal((1, heads, n, dim)), mx.random.normal((1, heads, n, dim))


def _filled_vlm_kv(n, seed=0):
    c = vlm_cache.KVCache()
    c.update_and_fetch(*_kv(n, seed=seed))
    return c


def _filled_arrays(seed=1):
    mx.random.seed(seed)
    c = vlm_cache.ArraysCache(2)
    c[0] = mx.random.normal((1, 3, 16))
    c[1] = mx.random.normal((1, 3, 24))
    return c


def _hybrid_layer(n, seed=0):
    return vlm_cache.CacheList(_filled_vlm_kv(n, seed), _filled_arrays(seed + 1))


def _arrays_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(mx.all(a == b))


def test_mlx_lm_loader_cannot_round_trip_a_vlm_cache_list(tmp_path):
    """The failure #184 works around, pinned so a future mlx-lm that fixes it
    is noticed (the fork format could then retire)."""
    path = str(tmp_path / "e.safetensors")
    lm_cache.save_prompt_cache(path, [_hybrid_layer(5)])
    with pytest.raises(Exception):
        restored = lm_cache.load_prompt_cache(path)
        assert type(restored[0]) is vlm_cache.CacheList  # wrong class if no raise


def test_vlm_cache_list_round_trips_state_meta_and_classes(tmp_path):
    path = str(tmp_path / "e.safetensors")
    cache = [_hybrid_layer(5, seed=s) for s in (0, 10)]
    fmt = pio.save_prompt_cache_any(path, cache, {"num_tokens": "5"})
    assert fmt == pio.FORK_FORMAT

    restored = pio.load_prompt_cache_any(path, fmt)
    assert len(restored) == 2
    for orig, back in zip(cache, restored):
        assert type(back) is vlm_cache.CacheList
        kv, arr = back.caches
        assert type(kv) is vlm_cache.KVCache
        assert type(arr) is vlm_cache.ArraysCache
        assert kv.offset == orig.caches[0].offset == 5
        for a, b in zip(orig.caches[0].state, kv.state):
            assert _arrays_equal(a, b)
        for a, b in zip(orig.caches[1].cache, arr.cache):
            assert _arrays_equal(a, b)


@pytest.mark.skipif(
    not hasattr(vlm_cache, "AttentionSinkKVCache"), reason="mlx-vlm < 0.8"
)
def test_attention_sink_window_and_true_offset_survive(tmp_path):
    """Inkling 2's attention cache: mlx-lm's save dropped meta_state, i.e. the
    window (max_size) and the offset past the window."""
    sink = vlm_cache.AttentionSinkKVCache(4)
    for s in range(3):  # 9 tokens through a 4-row window
        sink.update_and_fetch(*_kv(3, seed=s))
    layer = vlm_cache.CacheList(sink, _filled_arrays())
    path = str(tmp_path / "e.safetensors")
    pio.save_prompt_cache_any(path, [layer], {})

    back = pio.load_prompt_cache_any(path, pio.FORK_FORMAT)[0].caches[0]
    assert type(back) is vlm_cache.AttentionSinkKVCache
    assert (back.max_size, back.offset) == (sink.max_size, sink.offset) == (4, 9)
    for a, b in zip(sink.state, back.state):
        assert _arrays_equal(a, b)


def test_mlx_lm_caches_keep_mlx_lm_format(tmp_path):
    """The text fleet's entries are written and read exactly as before."""
    c = lm_cache.KVCache()
    c.update_and_fetch(*_kv(4))
    path = str(tmp_path / "e.safetensors")
    assert pio.save_prompt_cache_any(path, [c], {"num_tokens": "4"}) == "mlx_lm"
    _, md = mx.load(path, return_metadata=True)
    assert "vllm_mlx_format" not in md
    # Pre-#184 index entries carry no "format": read with mlx-lm's loader.
    back = pio.load_prompt_cache_any(path, None)
    assert type(back[0]) is lm_cache.KVCache and back[0].offset == 4


def test_mixed_list_uses_fork_format(tmp_path):
    c = lm_cache.KVCache()
    c.update_and_fetch(*_kv(4))
    cache = [c, _hybrid_layer(4)]
    path = str(tmp_path / "e.safetensors")
    assert pio.save_prompt_cache_any(path, cache, {}) == pio.FORK_FORMAT
    back = pio.load_prompt_cache_any(path, pio.FORK_FORMAT)
    assert type(back[0]) is lm_cache.KVCache and back[0].offset == 4
    assert type(back[1]) is vlm_cache.CacheList


def test_refuses_class_outside_allowed_packages(tmp_path):
    path = str(tmp_path / "e.safetensors")
    pio.save_prompt_cache_any(path, [_hybrid_layer(3)], {})
    tensors, md = mx.load(path, return_metadata=True)
    layers = json.loads(md["vllm_mlx_layers"])
    layers[0]["cls"] = "os:system"
    md["vllm_mlx_layers"] = json.dumps(layers)
    mx.save_safetensors(path, tensors, md)
    with pytest.raises(ValueError, match="refusing"):
        pio.load_prompt_cache_any(path, pio.FORK_FORMAT)


def test_unknown_format_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown cache entry format"):
        pio.load_prompt_cache_any(str(tmp_path / "x"), "future-v9")


def test_memory_aware_cache_reloads_a_vlm_hybrid_entry(tmp_path):
    """End to end through save_to_disk / load_from_disk — the path a route
    restart takes (#152: SAVED 1/1, then LOADED 0)."""
    model = object()
    cfg = MemoryCacheConfig(max_memory_mb=100, min_prefix_tokens=1)
    tokens = list(range(6))
    cache = MemoryAwarePrefixCache(model, cfg)
    assert cache.store(tokens, [_hybrid_layer(6, seed=s) for s in (0, 5)])
    assert cache.save_to_disk(str(tmp_path)) is True

    index_path = next(
        os.path.join(d, "index.json")
        for d, _, files in os.walk(tmp_path)
        if "index.json" in files
    )
    with open(index_path) as f:
        assert json.load(f)["entries"][0]["format"] == pio.FORK_FORMAT

    fresh = MemoryAwarePrefixCache(model, cfg)
    assert fresh.load_from_disk(str(tmp_path)) == 1
    hit, remaining = fresh.fetch(tokens + [99])
    assert hit is not None and remaining == [99]
    assert type(hit[0]) is vlm_cache.CacheList
    assert hit[0].caches[0].offset == 6


def _index(tmp_path):
    path = next(
        os.path.join(d, "index.json")
        for d, _, files in os.walk(tmp_path)
        if "index.json" in files
    )
    with open(path) as f:
        return os.path.dirname(path), json.load(f)


def test_exact_hit_logits_survive_a_reload(tmp_path):
    """A hybrid's exact hit replays the stored last logits (it cannot trim
    back one token); without them a reloaded entry serves continuations only
    (Studio e2e: re-send after restart cached 0/2924, follow-up 2924)."""
    cfg = MemoryCacheConfig(max_memory_mb=100, min_prefix_tokens=1)
    tokens = list(range(6))
    logits = mx.random.normal((1, 32)).astype(mx.bfloat16)
    cache = MemoryAwarePrefixCache(object(), cfg)
    assert cache.store(tokens, [_hybrid_layer(6)]) is True
    entry = cache._entries[tuple(tokens)]
    entry.auxiliary = {"last_logits": logits}
    assert cache.save_to_disk(str(tmp_path))
    real_dir, index = _index(tmp_path)
    assert index["entries"][0]["auxiliary"] is True

    fresh = MemoryAwarePrefixCache(object(), cfg)
    assert fresh.load_from_disk(str(tmp_path)) == 1
    aux = fresh.fetch_exact_auxiliary(tokens)
    assert aux is not None and _arrays_equal(aux["last_logits"], logits)
    assert fresh._entries[tuple(tokens)].memory_bytes >= logits.nbytes


def test_stale_logits_sidecar_is_never_paired_with_new_kv(tmp_path):
    cfg = MemoryCacheConfig(max_memory_mb=100, min_prefix_tokens=1)
    first = MemoryAwarePrefixCache(object(), cfg)
    first.store([1, 2, 3], [_hybrid_layer(3)])
    first._entries[(1, 2, 3)].auxiliary = {"last_logits": mx.ones((1, 8))}
    first.save_to_disk(str(tmp_path))

    second = MemoryAwarePrefixCache(object(), cfg)  # same slot 0, no logits
    second.store([7, 8, 9], [_hybrid_layer(3)])
    second.save_to_disk(str(tmp_path))
    real_dir, index = _index(tmp_path)
    assert index["entries"][0]["auxiliary"] is False
    assert not os.path.exists(os.path.join(real_dir, "entry_0_aux.safetensors"))

    third = MemoryAwarePrefixCache(object(), cfg)
    assert third.load_from_disk(str(tmp_path)) == 1
    assert third.fetch_exact_auxiliary([7, 8, 9]) is None


def test_disk_gc_drops_unlisted_logits_sidecars(tmp_path):
    from vllm_mlx.prefix_cache_disk_gc import _ENTRY_FILE

    assert _ENTRY_FILE.match("entry_3_aux.safetensors").group(1) == "3"
