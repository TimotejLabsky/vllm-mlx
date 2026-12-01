"""Persisted prefix-cache entries for caches mlx-lm cannot round-trip (#184).

``MemoryAwarePrefixCache.save_to_disk`` wrote every entry with mlx-lm's
``save_prompt_cache`` / ``load_prompt_cache``. Since mlx-lm PR #1778 that
pair speaks only its own protocol: it records a bare class NAME per layer,
saves ``c.state`` with no ``meta_state``, and rebuilds each layer as
``mlx_lm.models.cache.<name>.from_state(state)``. A cache from another
library breaks all three:

- mlx-vlm keeps the legacy protocol (``state`` + ``meta_state``), so the
  save silently drops the meta (an ``AttentionSinkKVCache`` loses its
  window and true offset);
- the name resolves to mlx-lm's class of the same name, not the class that
  was saved: Inkling 2's ``mlx_vlm`` ``CacheList`` came back as mlx-lm's,
  whose state setter expects ``(state, class_name)`` pairs and indexed
  ``globals()`` with a KV tensor. Every reload of the route failed with
  ``failed to load entry 0: array([[[[...`` and started cold (#152).

This module writes such entries in a fork format instead: each layer
records its class by import path plus its LEGACY state and meta
(``cache_state_compat``), arrays in the safetensors body and the nesting
skeleton as JSON in the safetensors metadata. Entries made only of mlx-lm
classes keep mlx-lm's format, so the text fleet's saved caches are read
exactly as before.
"""

from __future__ import annotations

import importlib
import json
from typing import Any

FORK_FORMAT = "fork-legacy-v1"
_FORMAT_KEY = "vllm_mlx_format"
_LAYERS_KEY = "vllm_mlx_layers"

# Classes are rebuilt by import path; only these packages may be named.
ALLOWED_MODULE_PREFIXES: tuple[str, ...] = ("mlx_lm.", "mlx_vlm.", "vllm_mlx.")


def _lm_cache_module():
    try:
        from mlx_lm.models import cache as lm_cache
    except Exception:  # pragma: no cover - no-MLX lanes
        return None
    return lm_cache


def mlx_lm_round_trips(cache: list[Any]) -> bool:
    """True when ``load_prompt_cache`` would rebuild every layer as the class
    that was saved: the class is mlx-lm's own under that name (and so are a
    ``CacheList``'s children, which mlx-lm also resolves by name)."""
    lm_cache = _lm_cache_module()
    if lm_cache is None:
        return False

    def ok(c) -> bool:
        cls = type(c)
        if getattr(lm_cache, cls.__name__, None) is not cls:
            return False
        if cls.__name__ == "CacheList":
            return all(ok(s) for s in c.caches)
        return True

    return all(ok(c) for c in cache)


def _encode(obj: Any, tensors: dict, path: str) -> Any:
    import mlx.core as mx

    if isinstance(obj, mx.array):
        tensors[path] = obj
        return {"a": path}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, tuple):
        return {"t": [_encode(x, tensors, f"{path}.{i}") for i, x in enumerate(obj)]}
    if isinstance(obj, list):
        return [_encode(x, tensors, f"{path}.{i}") for i, x in enumerate(obj)]
    raise ValueError(f"cache state is not serializable at {path}: {type(obj).__name__}")


def _decode(spec: Any, tensors: dict) -> Any:
    if isinstance(spec, list):
        return [_decode(x, tensors) for x in spec]
    if isinstance(spec, dict):
        if "a" in spec:
            return tensors[spec["a"]]
        return tuple(_decode(x, tensors) for x in spec["t"])
    return spec


def _class_path(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _resolve_class(path: str) -> type:
    module, _, qualname = path.partition(":")
    if not module.startswith(ALLOWED_MODULE_PREFIXES) or not qualname:
        raise ValueError(f"refusing to load cache class {path!r}")
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not isinstance(obj, type) or not hasattr(obj, "from_state"):
        raise ValueError(f"{path!r} is not a cache class")
    return obj


def save_fork_prompt_cache(path: str, cache: list[Any], metadata: dict) -> None:
    """Write ``cache`` in the fork format (see module docstring)."""
    import mlx.core as mx

    from .cache_state_compat import legacy_meta_state, legacy_state

    tensors: dict = {}
    layers = []
    for i, c in enumerate(cache):
        layers.append(
            {
                "cls": _class_path(type(c)),
                "state": _encode(legacy_state(c), tensors, f"{i}.s"),
                "meta": _encode(legacy_meta_state(c, ""), tensors, f"{i}.m"),
            }
        )
    md = {str(k): str(v) for k, v in (metadata or {}).items()}
    md[_FORMAT_KEY] = FORK_FORMAT
    md[_LAYERS_KEY] = json.dumps(layers, separators=(",", ":"))
    mx.save_safetensors(path, tensors, md)


def load_fork_prompt_cache(path: str) -> list[Any]:
    """Inverse of :func:`save_fork_prompt_cache`."""
    import mlx.core as mx

    from .cache_state_compat import from_legacy_state

    tensors, md = mx.load(path, return_metadata=True)
    if md.get(_FORMAT_KEY) != FORK_FORMAT:
        raise ValueError(f"not a {FORK_FORMAT} file: {md.get(_FORMAT_KEY)!r}")
    cache = []
    for layer in json.loads(md[_LAYERS_KEY]):
        cls = _resolve_class(layer["cls"])
        state = _decode(layer["state"], tensors)
        meta = _decode(layer["meta"], tensors)
        cache.append(from_legacy_state(cls, state, meta))
    return cache


def save_prompt_cache_any(path: str, cache: list[Any], metadata: dict) -> str:
    """Save with mlx-lm's format when it round-trips, else the fork format.
    Returns the format written (recorded per entry in the index)."""
    if mlx_lm_round_trips(cache):
        from mlx_lm.models.cache import save_prompt_cache

        save_prompt_cache(path, cache, metadata=metadata)
        return "mlx_lm"
    save_fork_prompt_cache(path, cache, metadata)
    return FORK_FORMAT


def load_prompt_cache_any(path: str, fmt: str | None) -> list[Any]:
    """Load an entry written by :func:`save_prompt_cache_any`. ``fmt`` is
    the index's per-entry format; entries from before #184 have none and
    were written by mlx-lm."""
    if fmt == FORK_FORMAT:
        return load_fork_prompt_cache(path)
    if fmt not in (None, "mlx_lm"):
        raise ValueError(f"unknown cache entry format {fmt!r}")
    from mlx_lm.models.cache import load_prompt_cache

    return load_prompt_cache(path)
