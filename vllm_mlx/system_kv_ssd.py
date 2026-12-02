# SPDX-License-Identifier: Apache-2.0
"""SSD persistence for the system-KV prefix cache (fork patch #16).

Production consumer: the batched cache in ``batched_system_kv.py`` (patch
#38; every text route, ``batched-<tokenizer>`` directory). The original
consumer, SimpleEngine's ``SystemKVManager`` (``system_kv.py``, patches
#4/#6/#9/#12/#13), still uses it on the non-batched CLI mode; it is frozen
(#196). Either cache lives entirely in the serving process. Whenever
vllm-mlx exits — TTL eviction, llama-swap model swap, manual restart, OOM —
every snapshot is lost and the next request pays a full cold prefill (~25 s
on a 4 K-token dense prompt, ~70 s on a 13 K-token MoE workload). This module persists snapshots to NVMe
so the next process can promote a stored prefix (~100 ms–1.5 s disk read)
instead of recomputing it. ~100×–300× speedup vs cold prefill.

Why a dedicated store instead of reusing ``ssd_cache.SSDCacheTier``:
the existing tier serializes via numpy (``np.array(layer.keys)``), which
**raises** on MLX ``bfloat16`` arrays (``Item size 2 ... does not match
dtype B item size 1``). Our snapshots are unquantized (bf16 KV) and hybrid
(bf16 KV layers interleaved with possibly-f32 recurrent ``ArraysCache``
state), so a numpy/float32 bridge cannot round-trip them losslessly. MLX
safetensors (``mx.save_safetensors`` / ``mx.load``) preserves every array's
dtype exactly with zero bookkeeping, so this store uses it for the snapshot
data while reusing the tested ``SSDIndex`` (SQLite, prefix-searchable) for
metadata.

Snapshot shape (one per stored prefix, either engine):
``list[ tuple(keys, values) | list[mx.array] ]`` — a 2-tuple per ``KVCache``
layer (``c.state``), a list per ``ArraysCache`` layer.

Thread-safety: spills run on a background writer thread (non-blocking for
the engine). Promotes (``read_entry``) run synchronously on the caller's
thread — the engine calls them from inside its serialized generation worker,
which is already off the event loop.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .ssd_cache import (
    _PREFIX_FILTER_TOKENS,
    SSDIndex,
    _blob_to_tokens,
    _prefix_hash,
    _tokens_hash,
    _tokens_to_blob,
)

logger = logging.getLogger(__name__)

_BYTES_PER_GB = 1024 * 1024 * 1024
_SNAPSHOT_FILE = "snapshot.safetensors"
_META_FILE = "meta.json"


class _SystemKVIndex(SSDIndex):
    """``SSDIndex`` with this store's own schema version.

    Upstream bumps ``SSDIndex._SCHEMA_VERSION`` when *its* layer serializers
    change (2 = CacheList, #740) and a mismatch drops every row. Our entries
    are MLX-native safetensors written by ``flatten_checkpoints`` — that
    format is versioned in ``meta.json``, not by upstream's serializers — so
    inheriting the bump would wipe every route's spills on deploy (reconcile
    then deletes the data dirs as orphans) for no format change. Bump this
    only when the index rows themselves become unreadable to this module.
    """

    _SCHEMA_VERSION = 1

    # (#178) Write version: bumped AFTER every row insert/delete commits, so
    # a caller that read it before probing can reuse that probe's result
    # exactly while it is unchanged (BatchedSystemKV's per-request memo).
    # touch / update_memory_bytes do not change what a lookup returns.
    _version = 0
    _version_lock = threading.Lock()

    @property
    def version(self) -> int:
        return self._version

    def _bump_version(self) -> None:
        with self._version_lock:
            self._version += 1

    def insert_entry(self, *args, **kwargs):
        try:
            return super().insert_entry(*args, **kwargs)
        finally:
            self._bump_version()

    def delete_entry(self, *args, **kwargs):
        try:
            return super().delete_entry(*args, **kwargs)
        finally:
            self._bump_version()

    def lookup_shared_prefix(
        self, query_tokens: tuple[int, ...], limit: int = 4
    ) -> list[dict]:
        """``SSDIndex.lookup_shared_prefix`` with a C-speed divergence point
        (#130): upstream computes it with ``os.path.commonprefix`` on the raw
        blobs - a Python loop, 10.9 ms per 95K common tokens per candidate -
        and decodes every candidate's token tuple, not just the ``limit``
        returned. Same query, same filtering, same results and order."""
        query_len = len(query_tokens)
        if query_len < _PREFIX_FILTER_TOKENS:
            return []
        query_blob = _tokens_to_blob(query_tokens)
        query_arr = np.frombuffer(query_blob, dtype=np.int32)
        with self._db_lock:
            rows = self._conn.execute(
                "SELECT token_hash, tokens_blob, num_tokens, file_path, "
                "memory_bytes FROM entries WHERE prefix_hash = ?",
                (_prefix_hash(query_tokens),),
            ).fetchall()
        results = []
        for row in rows:
            stored_blob = row["tokens_blob"]
            n = row["num_tokens"]
            # Full-prefix entries belong to lookup_prefix.
            if n <= query_len and stored_blob == query_blob[: n * 4]:
                continue
            common_len = _blob_common_len(stored_blob, query_arr)
            if common_len <= 0:
                continue
            results.append((common_len, row))
        results.sort(key=lambda r: r[0], reverse=True)
        return [
            {
                "token_hash": row["token_hash"],
                "file_path": row["file_path"],
                "memory_bytes": row["memory_bytes"],
                "num_tokens": row["num_tokens"],
                "common_len": common_len,
                # The entry's own token key - read_entry needs it for index
                # touch/quarantine (the query's prefix is NOT this key).
                "tokens": _blob_to_tokens(row["tokens_blob"]),
            }
            for common_len, row in results[:limit]
        ]


def _blob_common_len(stored_blob: bytes, query_arr: np.ndarray) -> int:
    """Common token-prefix length of an int32 token blob and a query array."""
    stored = np.frombuffer(stored_blob, dtype=np.int32)
    n = min(len(stored), len(query_arr))
    diff = np.flatnonzero(stored[:n] != query_arr[:n])
    return int(diff[0]) if diff.size else n


@dataclass
class SystemKVSSDStats:
    """Counters for the system-KV SSD store. Surfaced via get_stats()."""

    spill_count: int = 0
    spill_bytes: int = 0
    spill_drops: int = 0
    promote_count: int = 0
    promote_bytes: int = 0
    promote_latency_sum: float = 0.0
    promote_misses: int = 0
    read_failures: int = 0
    evictions: int = 0
    # Queued spills dropped by memory-pressure relief (drop_backlog) — kept
    # apart from spill_drops (the enqueue-time cap) so the two causes read
    # separately in /v1/status.
    backlog_drops: int = 0
    busy_writes: int = 0  # spills written while the engine was busy
    # (#140) checkpoints left out of queued spills by prune_spill_ladder
    ckpt_pruned: int = 0
    ckpt_pruned_bytes: int = 0
    # (#170) shorter copies of a chain deleted when its longer copy landed
    superseded: int = 0
    superseded_bytes: int = 0
    # (#173) spills refused because the volume was under the free-space floor
    spill_refused_low_disk: int = 0

    def to_dict(self) -> dict:
        avg_ms = (
            (self.promote_latency_sum / self.promote_count * 1000.0)
            if self.promote_count
            else 0.0
        )
        return {
            "spill_count": self.spill_count,
            "spill_bytes": self.spill_bytes,
            "spill_drops": self.spill_drops,
            "promote_count": self.promote_count,
            "promote_bytes": self.promote_bytes,
            "avg_promote_latency_ms": round(avg_ms, 2),
            "promote_misses": self.promote_misses,
            "read_failures": self.read_failures,
            "evictions": self.evictions,
            "backlog_drops": self.backlog_drops,
            "busy_writes": self.busy_writes,
            "ckpt_pruned": self.ckpt_pruned,
            "ckpt_pruned_bytes": self.ckpt_pruned_bytes,
            "superseded": self.superseded,
            "superseded_bytes": self.superseded_bytes,
            "spill_refused_low_disk": self.spill_refused_low_disk,
        }


def _default_ckpt_min_gap() -> int:
    try:
        return max(
            0, int(os.environ.get("VLLM_MLX_SSD_SYSTEM_KV_CKPT_MIN_GAP", "") or 16)
        )
    except ValueError:
        return 16


def _default_max_entries() -> int:
    """(#177) Entry-count cap of the tier, beside the GB cap. 64 was fixed:
    a classifier that re-sends the same ~90 short prompts every day (~85 MB
    each, 5 GB of a 20 GB tier) cycled through it and LRU dropped each one
    just before it came round again - 0 hits a day."""
    try:
        return max(
            1, int(os.environ.get("VLLM_MLX_SSD_SYSTEM_KV_MAX_ENTRIES", "") or 64)
        )
    except ValueError:
        return 64


def _default_supersede_slack() -> int:
    try:
        return max(0, int(os.environ.get("VLLM_MLX_SSD_SUPERSEDE_SLACK", "") or 0))
    except ValueError:
        return 0


def _default_min_free_pct() -> float:
    """(#173) Free-space floor, percent of the volume. 0 disables the check."""
    try:
        v = float(os.environ.get("VLLM_MLX_SSD_MIN_FREE_PCT", "") or 10.0)
    except ValueError:
        return 10.0
    return min(100.0, max(0.0, v))


@dataclass
class SystemKVSSDConfig:
    cache_dir: str
    max_size_gb: float = 50.0
    max_entries: int = field(default_factory=_default_max_entries)
    spill_queue_size: int = 16
    # Cap on the bytes of snapshots queued-but-not-yet-written. The queue
    # holds references to flattened (still-resident) mx arrays, so a backlog
    # of multi-GB deep-context snapshots pins unified memory — the residual
    # vector behind the Metal-abort class the defer-until-idle change
    # (2026-06-12) otherwise addressed. A new spill that would push the queue
    # over this cap is dropped (a sub-prefix is usually already on disk, so
    # the loss costs at most one re-grow). 12 GB ≈ two big snapshots; one
    # oversized spill is always admitted when the queue is empty so huge
    # prefixes can still persist.
    max_queued_gb: float = 12.0
    # Defer-until-idle assumes idle windows exist. A batched route under
    # sustained agent load never goes idle, so the backlog sat at the cap for
    # hours (2026-09-17: 4 writes vs 30 drops in 3 h, ~12 GB pinned). After a
    # queued spill has waited this long the writer may go ahead while busy,
    # provided ``can_write_busy`` agrees (the caller's "not under memory
    # pressure" check). 0 = never write while busy (SimpleEngine; batched sets it).
    busy_write_after_s: float = 0.0
    # (#140) Spilled checkpoints closer than this to the previous kept one
    # are left out (see prune_spill_ladder). 0 keeps the whole ladder.
    ckpt_min_gap: int = field(default_factory=_default_ckpt_min_gap)
    # (#170) When a spill lands, entries on disk whose tokens are a strict
    # prefix of it are deleted - the older copies a growing session left
    # behind (#164) - provided the new entry has a checkpoint at most this
    # many tokens below the old copy's end, so anything that copy could
    # serve the new one serves for <= slack tokens of extra prefill.
    # 0 = keep every copy (the old behaviour, LRU removes them).
    supersede_slack: int = field(default_factory=_default_supersede_slack)
    # (#173) Refuse a spill that would leave the tier's volume with less than
    # this percent free. The per-store caps are independent per route, so
    # their sum can exceed the disk; this is the one bound that is global.
    min_free_pct: float = field(default_factory=_default_min_free_pct)
    dir_permissions: int = 0o700
    file_permissions: int = 0o600
    # Stale ``*.tmp`` dirs older than this (seconds) are interrupted writes —
    # the startup reconcile pass removes them.
    tmp_stale_seconds: float = 300.0

    @property
    def max_size_bytes(self) -> int:
        return int(self.max_size_gb * _BYTES_PER_GB)

    @property
    def max_queued_bytes(self) -> int:
        return int(self.max_queued_gb * _BYTES_PER_GB)


def _snapshot_nbytes(snapshot: list) -> int:
    from .system_kv import state_arrays

    total = 0
    for st in snapshot:
        total += sum(int(a.nbytes) for a in state_arrays(st))
    return total


def flatten_snapshot(snapshot: list) -> tuple[dict, list[dict]]:
    """Flatten a snapshot into an mx-array dict + per-layer metadata.

    KVCache layers (tuple state) -> ``l{i}_k`` / ``l{i}_v``.
    ArraysCache layers (list state) -> ``l{i}_s{j}`` for j in range(n).
    1632-shape recurrent layers (#81, ``(cache, left_padding, lengths)``)
    -> ``l{i}_s{j}`` for the cache items plus ``l{i}_lp`` / ``l{i}_ln``,
    kind ``arrays3``. A pre-#81 reader hitting ``arrays3`` raises and the
    entry is quarantined — the documented rollback cost.
    (#164) A grown batched entry's segmented KV layer (``[(k, v), ...]``)
    -> ``l{i}_k{j}`` / ``l{i}_v{j}``, kind ``kvseg``: written segment by
    segment, so spilling a grown chain copies nothing in memory. Same
    rollback cost for a pre-#164 reader (quarantine).
    """
    from .system_kv import is_new_recurrent_state

    tensors: dict[str, Any] = {}
    layer_meta: list[dict] = []
    for i, st in enumerate(snapshot):
        if is_new_recurrent_state(st):
            for j, a in enumerate(st[0]):
                tensors[f"l{i}_s{j}"] = a
            tensors[f"l{i}_lp"] = st[1]
            tensors[f"l{i}_ln"] = st[2]
            layer_meta.append({"i": i, "kind": "arrays3", "n": len(st[0])})
        elif isinstance(st, list) and st and isinstance(st[0], tuple):
            for j, (k, v) in enumerate(st):
                tensors[f"l{i}_k{j}"] = k
                tensors[f"l{i}_v{j}"] = v
            layer_meta.append({"i": i, "kind": "kvseg", "n": len(st)})
        elif isinstance(st, tuple):
            if len(st) != 2:
                raise ValueError(
                    f"unexpected KV state arity {len(st)} at layer {i}"
                )
            tensors[f"l{i}_k"] = st[0]
            tensors[f"l{i}_v"] = st[1]
            layer_meta.append({"i": i, "kind": "kv"})
        elif isinstance(st, list):
            for j, a in enumerate(st):
                tensors[f"l{i}_s{j}"] = a
            layer_meta.append({"i": i, "kind": "arrays", "n": len(st)})
        else:
            raise ValueError(
                f"unexpected snapshot layer type {type(st).__name__} at layer {i}"
            )
    return tensors, layer_meta


def unflatten_snapshot(tensors: dict, layer_meta: list[dict]) -> list:
    """Rebuild a snapshot from an mx-array dict + per-layer metadata.

    Inverse of ``flatten_snapshot``. Returns the same shape the engine
    restores via ``cache[i].state = saved_state`` (tuple for KV, list for
    ArraysCache). Dtypes are whatever ``mx.load`` returned — i.e. the exact
    dtypes captured at spill time.
    """
    snapshot: list = []
    for lm in layer_meta:
        i = lm["i"]
        if lm["kind"] == "kv":
            snapshot.append((tensors[f"l{i}_k"], tensors[f"l{i}_v"]))
        elif lm["kind"] == "arrays":
            snapshot.append([tensors[f"l{i}_s{j}"] for j in range(lm["n"])])
        elif lm["kind"] == "arrays3":
            snapshot.append((
                [tensors[f"l{i}_s{j}"] for j in range(lm["n"])],
                tensors[f"l{i}_lp"],
                tensors[f"l{i}_ln"],
            ))
        elif lm["kind"] == "kvseg":
            # Kept as segments: only the batched tier writes these, and it
            # restores segment lists natively - no O(chain) concat on load.
            snapshot.append(
                [(tensors[f"l{i}_k{j}"], tensors[f"l{i}_v{j}"]) for j in range(lm["n"])]
            )
        else:
            raise ValueError(f"unknown layer kind {lm['kind']!r} at layer {i}")
    return snapshot


def flatten_checkpoints(checkpoints: list | None) -> tuple[dict, list[dict]]:
    """Flatten partial-restore checkpoints (format v2/v3).

    Checkpoint ``n``'s state for layer ``i``, array ``j`` becomes tensor key
    ``c{n}_l{i}_s{j}``; metadata records position, per-layer array counts,
    layer state kind (list vs tuple — Rotating sliding-window states are
    tuples), and the layer's ``meta_state`` (JSON-able tuple of strings) so
    ``unflatten_checkpoints`` rebuilds the
    ``{"pos", "states": {i: state}, "metas": {i: meta|None}}`` shape exactly.
    """
    from .system_kv import is_new_recurrent_state

    tensors: dict[str, Any] = {}
    ckpt_meta: list[dict] = []
    for n, cp in enumerate(checkpoints or []):
        layers = []
        cp_metas = cp.get("metas") or {}
        for i, st in sorted(cp["states"].items()):
            m = cp_metas.get(i)
            if is_new_recurrent_state(st):
                # 1632 shape (#81): cache items + lp/ln metadata arrays.
                for j, a in enumerate(st[0]):
                    tensors[f"c{n}_l{i}_s{j}"] = a
                tensors[f"c{n}_l{i}_lp"] = st[1]
                tensors[f"c{n}_l{i}_ln"] = st[2]
                layers.append({
                    "i": i,
                    "n": len(st[0]),
                    "kind3": True,
                    "meta": list(m) if m else None,
                })
                continue
            seq = st if isinstance(st, list) else list(st)
            for j, a in enumerate(seq):
                tensors[f"c{n}_l{i}_s{j}"] = a
            layers.append({
                "i": i,
                "n": len(seq),
                "tuple": not isinstance(st, list),
                "meta": list(m) if m else None,
            })
        cm = {"pos": cp["pos"], "layers": layers}
        # (#132) Thinning flags (#88 boundary, #132 anchor) survive a spill,
        # so a promoted ladder is thinned by the same policy as a resident
        # one. Additive keys: older readers ignore them, format unchanged.
        for flag in ("boundary", "anchor"):
            if cp.get(flag):
                cm[flag] = True
        ckpt_meta.append(cm)
    return tensors, ckpt_meta


def prune_spill_ladder(
    checkpoints: list | None, num_tokens: int, min_gap: int
) -> tuple[list, list]:
    """(#140) The checkpoints worth writing to disk: ``(kept, pruned)``.

    Measured on the Studio's stores 2026-10-13: checkpoints were 86 of
    167 GB, and 31 GB of them were one of two kinds of dead weight:

    * at or past ``num_tokens`` (13 GB) - ``select_restore_pos`` restores a
      fully shared chain from the snapshot itself and only searches the
      ladder below ``donor_len``, so such a checkpoint is never used;
    * within ``min_gap`` tokens of the previous kept one (18 GB) - the
      end-of-prompt cluster (turn start, divergence cut, re-send point, 1-7
      tokens apart). Keeping the EARLIEST is usable by every query the
      later ones were, at <= ``min_gap - 1`` extra tokens of re-prefill.

    The kept checkpoint inherits a dropped neighbour's ``boundary`` /
    ``anchor`` flags so ladder thinning after a promote protects it the same
    way. Kept dicts that gain a flag are copies - the input ladder belongs
    to a resident entry and is never mutated.
    """
    kept: list = []
    pruned: list = []
    for cp in sorted(checkpoints or [], key=lambda c: c["pos"]):
        if cp["pos"] >= num_tokens:
            pruned.append(cp)
            continue
        if kept and min_gap > 0 and cp["pos"] - kept[-1]["pos"] < min_gap:
            pruned.append(cp)
            flags = [f for f in ("boundary", "anchor") if cp.get(f)]
            if any(not kept[-1].get(f) for f in flags):
                kept[-1] = dict(kept[-1], **{f: True for f in flags})
            continue
        kept.append(cp)
    return kept, pruned


def unflatten_checkpoints(tensors: dict, ckpt_meta: list[dict]) -> list:
    """Inverse of ``flatten_checkpoints``. Missing meta (format v1 entries)
    is handled by the caller passing ``[]``. ``meta_state`` values are
    restored to tuples of strings (the mlx-lm convention).
    """
    checkpoints: list = []
    for n, cm in enumerate(ckpt_meta or []):
        states = {}
        metas = {}
        for lm in cm["layers"]:
            i = lm["i"]
            seq = [tensors[f"c{n}_l{i}_s{j}"] for j in range(lm["n"])]
            if lm.get("kind3"):
                states[i] = (
                    seq, tensors[f"c{n}_l{i}_lp"], tensors[f"c{n}_l{i}_ln"]
                )
            else:
                states[i] = tuple(seq) if lm.get("tuple") else seq
            m = lm.get("meta")
            metas[i] = tuple(m) if m else None
        cp = {"pos": cm["pos"], "states": states, "metas": metas}
        for flag in ("boundary", "anchor"):
            if cm.get(flag):
                cp[flag] = True
        checkpoints.append(cp)
    return checkpoints


def _spill_done(on_done) -> None:
    if on_done is None:
        return
    try:
        on_done()
    except Exception:
        logger.debug("[system_kv_ssd] spill on_done callback failed", exc_info=True)


class SystemKVSSDStore:
    """NVMe-backed persistence for system-KV snapshots (batched + SimpleEngine)."""

    def __init__(
        self,
        config: SystemKVSSDConfig,
        idle_check=None,
        can_write_busy=None,
    ) -> None:
        self._config = config
        self._cache_dir = config.cache_dir
        self._data_dir = os.path.join(self._cache_dir, "data")
        os.makedirs(self._cache_dir, mode=config.dir_permissions, exist_ok=True)
        os.makedirs(self._data_dir, mode=config.dir_permissions, exist_ok=True)
        self._index = _SystemKVIndex(self._cache_dir)
        self._stats = SystemKVSSDStats()
        self._lock = threading.Lock()
        self._spill_queue: queue.Queue = queue.Queue(maxsize=config.spill_queue_size)
        # Bytes currently queued-but-not-written (snapshot nbytes), kept under
        # ``_lock`` — bounds the unified-memory pin held by the backlog.
        self._queued_bytes = 0
        self._writer_stop = threading.Event()
        self._writer_thread: threading.Thread | None = None
        # Defer-until-idle (2026-06-12): multi-GB spills (an 80K-token 27B
        # snapshot is ~5 GB) used to serialize + write WHILE the next
        # generation ran — unified-memory spikes and I/O on the writer
        # thread degraded decode and contributed to a Metal abort under
        # tight memory. When ``idle_check`` (a callable returning True when
        # no generation is in flight) is provided, the writer holds heavy
        # work until the engine is idle; queued spills drain in the gaps
        # between turns and on close().
        self._idle_check = idle_check
        # ``busy_write_after_s`` escape hatch (see the config field).
        self._can_write_busy = can_write_busy
        # Bumped by drop_backlog(): the item the writer already dequeued and
        # is holding in its idle-wait carries the generation it was taken
        # under, so relief can drop that one too (it is pinned bytes like
        # the rest of the queue).
        self._backlog_gen = 0
        self._held_bytes = 0  # nbytes of the spill the writer is holding
        self._wake = threading.Event()
        self._low_disk_logged = 0.0  # monotonic time of the last warning

    # ---- writer lifecycle -------------------------------------------------

    def start_writer(self) -> None:
        if self._writer_thread is not None:
            return
        self._reconcile()
        self._writer_stop.clear()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="system-kv-ssd-writer"
        )
        self._writer_thread.start()
        logger.info("[system_kv_ssd] writer thread started (%s)", self._cache_dir)

    def _reconcile(self) -> None:
        """Startup housekeeping (runs once before the writer thread starts).

        (a) Remove stale ``*.tmp`` dirs — interrupted writes from a SIGKILL
            (llama-swap's grace is shorter than a multi-GB serialize) left
            them behind.
        (b) Reconcile the SQLite index against the on-disk ``data/`` dirs:
            drop index rows whose dir is gone, delete dirs with no row.
        (c) Backfill ``memory_bytes`` from the actual snapshot file size for
            rows that disagree — entries written before the disk-byte cap fix
            indexed only the snapshot's in-RAM bytes and excluded the
            checkpoint tensors (~37% undercount observed live: 23.3 GB on
            disk vs 16.9 GB indexed), so the cap never fired.

        Best-effort: any per-entry failure is logged at debug and skipped so a
        single bad row never blocks startup.
        """
        now = time.time()
        # (a) stale tmp dirs
        try:
            for name in os.listdir(self._data_dir):
                if not name.endswith(".tmp"):
                    continue
                p = os.path.join(self._data_dir, name)
                try:
                    stale = now - os.path.getmtime(p) > self._config.tmp_stale_seconds
                except OSError:
                    stale = True
                if stale:
                    shutil.rmtree(p, ignore_errors=True)
        except FileNotFoundError:
            pass
        # (b)+(c) index <-> disk reconciliation
        try:
            indexed = {e["file_path"]: e for e in self._index.all_entries()}
        except Exception:
            logger.debug("[system_kv_ssd] reconcile: index read failed", exc_info=True)
            return
        on_disk: set[str] = set()
        try:
            for name in os.listdir(self._data_dir):
                if name.endswith(".tmp"):
                    continue
                if os.path.isdir(os.path.join(self._data_dir, name)):
                    on_disk.add(name)
        except FileNotFoundError:
            pass
        # index rows whose data dir vanished -> drop the row
        for fp, e in indexed.items():
            if fp in on_disk:
                continue
            try:
                self._index.delete_entry(_blob_to_tokens(e["tokens_blob"]))
            except Exception:
                logger.debug("[system_kv_ssd] reconcile: row drop failed", exc_info=True)
        # data dirs with no index row -> orphan, remove
        for fp in on_disk - set(indexed):
            self._delete_entry(fp)
        # backfill memory_bytes from the real snapshot file size
        fixed = 0
        for fp, e in indexed.items():
            if fp not in on_disk:
                continue
            snap_path = os.path.join(self._data_dir, fp, _SNAPSHOT_FILE)
            try:
                actual = os.path.getsize(snap_path)
            except OSError:
                continue
            if actual != e.get("memory_bytes"):
                try:
                    self._index.update_memory_bytes(
                        _blob_to_tokens(e["tokens_blob"]), actual
                    )
                    fixed += 1
                except Exception:
                    logger.debug(
                        "[system_kv_ssd] reconcile: byte backfill failed",
                        exc_info=True,
                    )
        if fixed:
            logger.info(
                "[system_kv_ssd] reconcile: backfilled disk bytes for %d "
                "entries in %s",
                fixed,
                self._cache_dir,
            )
        # The accounting may now exceed the cap (previously undercounted) —
        # evict down to it before serving.
        self._enforce_capacity()

    def _writer_loop(self) -> None:
        draining = False  # close() sets the poison pill; drain without waiting
        while not self._writer_stop.is_set():
            try:
                item = self._spill_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:  # poison pill
                break
            with self._lock:
                gen = self._backlog_gen
                self._held_bytes = item[6]
            dropped = False
            wrote_busy = False
            # Wait for an idle window before the heavy serialization —
            # unless we're draining at shutdown (idle never comes then).
            if self._idle_check is not None and not draining:
                waiting_since = time.monotonic()
                while not self._writer_stop.is_set():
                    with self._lock:
                        dropped = self._backlog_gen != gen
                    if dropped:
                        break
                    try:
                        if self._idle_check():
                            break
                    except Exception:
                        break
                    if self._may_write_busy(waiting_since):
                        wrote_busy = True
                        break
                    # drop_backlog() sets the event so a relieved backlog
                    # leaves memory now, not at the next poll.
                    self._wake.wait(1.0)
                    self._wake.clear()
                    # If close() queued the pill behind this item, switch to
                    # drain mode so shutdown isn't blocked by a busy engine.
                    if not self._spill_queue.empty():
                        try:
                            if self._spill_queue.queue[-1] is None:  # type: ignore[attr-defined]
                                draining = True
                                break
                        except Exception:
                            pass
            (
                tokens,
                tensors,
                layer_meta,
                ckpt_meta,
                snap_meta,
                kinds,
                nbytes,
                on_done,
                gen_start,
                supersede,
            ) = item
            # The snapshot is leaving the queue (about to be written and then
            # dropped) — release its share of the pinned-byte budget.
            with self._lock:
                self._queued_bytes = max(0, self._queued_bytes - nbytes)
                self._held_bytes = 0
                if dropped:
                    self._stats.backlog_drops += 1
                elif wrote_busy:
                    self._stats.busy_writes += 1
            try:
                if not dropped:
                    self._write_entry(
                        tokens,
                        tensors,
                        layer_meta,
                        ckpt_meta,
                        snap_meta,
                        kinds,
                        nbytes,
                        gen_start=gen_start,
                        supersede=supersede,
                    )
            except Exception:
                logger.exception(
                    "[system_kv_ssd] failed to write entry (%d tokens)", len(tokens)
                )
            finally:
                _spill_done(on_done)
                # Loop locals outlive the iteration: without this the writer
                # kept the last snapshot's arrays referenced until the NEXT
                # spill arrived — on an empty queue, indefinitely.
                item = tensors = None

    def _may_write_busy(self, waiting_since: float) -> bool:
        after = self._config.busy_write_after_s
        if after <= 0 or time.monotonic() - waiting_since < after:
            return False
        if self._can_write_busy is None:
            return True
        try:
            return bool(self._can_write_busy())
        except Exception:
            return False

    def drop_backlog(self) -> int:
        """Drop every queued-but-unwritten spill; returns the bytes released.

        Memory-pressure relief calls this BEFORE evicting resident entries:
        the backlog is pinned unified memory that serves no request (the
        entry it mirrors is still in the bag, or already gone), so it is the
        cheapest thing to give back. The spill the writer is holding in its
        idle-wait is dropped too, via the generation bump."""
        released = 0
        pill = False
        with self._lock:
            self._backlog_gen += 1
            released += self._held_bytes
            while True:
                try:
                    queued = self._spill_queue.get_nowait()
                except queue.Empty:
                    break
                if queued is None:
                    pill = True
                    continue
                nbytes = queued[6]
                released += nbytes
                _spill_done(queued[7])
                self._queued_bytes = max(0, self._queued_bytes - nbytes)
                self._stats.backlog_drops += 1
        if pill:
            try:
                self._spill_queue.put_nowait(None)
            except queue.Full:
                self._writer_stop.set()
        self._wake.set()
        if released:
            logger.warning(
                "[system_kv_ssd] dropped %.1f GB of queued spills under "
                "memory pressure",
                released / _BYTES_PER_GB,
            )
        return released

    def close(self) -> None:
        """Drain pending spills, stop the writer, close the index. Idempotent.

        The poison pill is enqueued WITHOUT setting the stop flag first, so the
        writer drains everything already queued (write-through spills from the
        session) before exiting on the pill — they aren't lost on shutdown.
        """
        if self._writer_thread is not None:
            try:
                self._spill_queue.put(None, timeout=2.0)
            except queue.Full:
                self._writer_stop.set()
            # Bounded below llama-swap's ~5 s SIGTERM->SIGKILL grace so the
            # index close() (committing the SQLite rows of everything written
            # this session) reliably runs before a kill. The resident working
            # set is already on disk via idle-window write-through; this drain
            # is a best-effort tail, not the persistence path, so a tight
            # deadline trades a little tail-drain for a guaranteed index commit
            # (interrupted writes are recovered by the next startup reconcile).
            self._writer_thread.join(timeout=4.0)
            self._writer_stop.set()
            self._writer_thread = None
        try:
            self._index.close()
        except Exception:
            logger.debug("[system_kv_ssd] index close failed", exc_info=True)

    # ---- spill ------------------------------------------------------------

    def enqueue_spill(
        self,
        tokens: tuple[int, ...],
        snapshot: list,
        checkpoints: list | None = None,
        meta: list | None = None,
        kinds: list | None = None,
        on_done=None,
        gen_start: int | None = None,
        supersede: tuple[int, ...] | None = None,
    ) -> bool:
        """``gen_start`` (#170) is persisted so a promoted entry still knows
        where its prompt ends; ``supersede`` is an on-disk key the RAM tier
        found to be an older copy of this same conversation, deleted once
        this spill has landed.

        ``on_done`` (#108) is called exactly once when the queued spill
        leaves the queue for good - written, failed, or dropped by
        ``drop_backlog`` - from whichever thread that happens on. It is NOT
        called when this method returns False (nothing was queued).

        Queue a snapshot (+ partial-restore checkpoints + per-layer
        meta_state/kinds) for async write-through. False if dropped.

        Flattening (cheap, no copy — mx arrays are reference-held) happens on
        the caller's thread so the snapshot reference can't drift before the
        writer runs; the actual disk write is on the writer thread.
        """
        try:
            checkpoints, pruned = prune_spill_ladder(
                checkpoints, len(tokens), self._config.ckpt_min_gap
            )
            tensors, layer_meta = flatten_snapshot(snapshot)
            ckpt_tensors, ckpt_meta = flatten_checkpoints(checkpoints)
            tensors.update(ckpt_tensors)
        except Exception:
            logger.exception("[system_kv_ssd] flatten failed; skipping spill")
            return False
        # meta_state values are tuples of strings (mlx-lm convention) —
        # JSON-encode as lists, restored to tuples in read_entry.
        snap_meta_json = (
            [list(m) if m else None for m in meta] if meta else None
        )
        nbytes = _snapshot_nbytes(snapshot)
        # (#173) Refuse up front too: a False return is what tells the RAM
        # tier the chain is NOT on disk (no spill_pending pin, no `disk`
        # lineage key naming a file that never lands, not evicted as
        # "cheap to re-promote"). The writer re-checks for the race.
        if not self._disk_floor_ok(nbytes):
            return False
        # Byte-cap the backlog: drop if this spill would push the pinned bytes
        # over the cap AND something is already queued (an empty queue always
        # admits one spill, even an oversized one, so huge prefixes persist).
        with self._lock:
            over_budget = (
                self._queued_bytes > 0
                and self._queued_bytes + nbytes > self._config.max_queued_bytes
            )
            if not over_budget:
                self._queued_bytes += nbytes
        if over_budget:
            with self._lock:
                self._stats.spill_drops += 1
            logger.warning(
                "[system_kv_ssd] spill backlog at %.1f GB (cap %.1f GB), "
                "dropping %d-token spill (%.1f MB)",
                self._queued_bytes / _BYTES_PER_GB,
                self._config.max_queued_gb,
                len(tokens),
                nbytes / 1e6,
            )
            return False
        try:
            self._spill_queue.put_nowait(
                (
                    tokens,
                    tensors,
                    layer_meta,
                    ckpt_meta,
                    snap_meta_json,
                    kinds,
                    nbytes,
                    on_done,
                    gen_start,
                    supersede,
                )
            )
            if pruned:
                from .system_kv import ckpt_bytes

                with self._lock:
                    self._stats.ckpt_pruned += len(pruned)
                    self._stats.ckpt_pruned_bytes += ckpt_bytes(pruned)
            return True
        except queue.Full:
            with self._lock:
                self._queued_bytes = max(0, self._queued_bytes - nbytes)
                self._stats.spill_drops += 1
            logger.warning(
                "[system_kv_ssd] spill queue full, dropping (%d tokens)", len(tokens)
            )
            return False

    def _disk_floor_ok(self, nbytes: int) -> bool:
        """(#173) False when writing ``nbytes`` would leave the volume under
        the free-space floor. Runs on the writer thread (one statvfs per
        spill, never on the event loop) and never raises: an unreadable
        volume fails open, since the write itself reports a real ENOSPC."""
        pct = self._config.min_free_pct
        if pct <= 0:
            return True
        try:
            du = shutil.disk_usage(self._data_dir)
        except Exception:
            return True
        if du.total <= 0 or (du.free - nbytes) >= du.total * pct / 100.0:
            return True
        with self._lock:
            self._stats.spill_refused_low_disk += 1
            refused = self._stats.spill_refused_low_disk
        now = time.monotonic()
        if now - self._low_disk_logged >= 60.0:
            self._low_disk_logged = now
            logger.warning(
                "[system_kv_ssd] spill refused: %.1f GB free of %.1f GB, "
                "floor %.1f%% (%d refused so far)",
                du.free / _BYTES_PER_GB,
                du.total / _BYTES_PER_GB,
                pct,
                refused,
            )
        return False

    def _write_entry(
        self,
        tokens: tuple[int, ...],
        tensors: dict,
        layer_meta: list[dict],
        ckpt_meta: list[dict],
        snap_meta: list | None,
        kinds: list | None,
        nbytes: int,
        gen_start: int | None = None,
        supersede: tuple[int, ...] | None = None,
    ) -> None:
        import mlx.core as mx

        if not self._disk_floor_ok(nbytes):
            return
        entry_hash = _tokens_hash(tokens)
        entry_dir = os.path.join(self._data_dir, entry_hash)
        tmp_dir = entry_dir + ".tmp"
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
        os.makedirs(tmp_dir, mode=self._config.dir_permissions, exist_ok=True)

        snap_path = os.path.join(tmp_dir, _SNAPSHOT_FILE)
        # mx.save_safetensors requires contiguous, evaluated arrays.
        mx.eval(list(tensors.values()))
        mx.save_safetensors(snap_path, tensors)
        os.chmod(snap_path, self._config.file_permissions)

        meta_path = os.path.join(tmp_dir, _META_FILE)
        with open(meta_path, "w") as f:
            json.dump(
                {
                    "format": 3,
                    "layers": layer_meta,
                    "num_tokens": len(tokens),
                    "checkpoints": ckpt_meta,
                    "meta": snap_meta,
                    "kinds": kinds,
                    # (#170) additive: where the generated output begins
                    "gen_start": gen_start,
                },
                f,
            )
        os.chmod(meta_path, self._config.file_permissions)

        disk_bytes = os.path.getsize(snap_path)

        if os.path.exists(entry_dir):
            shutil.rmtree(entry_dir)
        os.rename(tmp_dir, entry_dir)

        # Index the ACTUAL on-disk size, not the snapshot's in-RAM nbytes:
        # the safetensors file also holds the flattened partial-restore
        # checkpoint tensors, which nbytes excludes — so indexing nbytes
        # undercounts the footprint and the capacity cap never fires (live:
        # 23.3 GB on disk vs 16.9 GB indexed on the 27B dir).
        self._index.insert_entry(
            tokens_key=tokens,
            file_path=entry_hash,
            memory_bytes=disk_bytes,
            num_tokens=len(tokens),
        )
        with self._lock:
            self._stats.spill_count += 1
            self._stats.spill_bytes += disk_bytes
        logger.info(
            "[system_kv_ssd] spilled %d-token snapshot (%.1f MB on disk)",
            len(tokens),
            disk_bytes / 1e6,
        )
        self._supersede_prefixes(tokens, ckpt_meta)
        if supersede is not None and tuple(supersede) != tuple(tokens):
            self._supersede_key(tuple(supersede), len(tokens))
        self._enforce_capacity()

    def _supersede_key(self, key: tuple[int, ...], new_len: int) -> None:
        """(#170) Delete one named older copy (the RAM tier's lineage pick)."""
        try:
            for row in self._index.lookup_prefix(key):
                if row["num_tokens"] != len(key):
                    continue
                self._delete_entry(row["file_path"])
                self._index.delete_entry(key)
                with self._lock:
                    self._stats.superseded += 1
                    self._stats.superseded_bytes += row.get("memory_bytes") or 0
                logger.info(
                    "[system_kv_ssd] superseded %d-token copy by %d-token spill "
                    "(same conversation)",
                    len(key),
                    new_len,
                )
        except Exception:
            logger.debug("[system_kv_ssd] supersede failed", exc_info=True)

    def _supersede_prefixes(self, tokens: tuple[int, ...], ckpt_meta: list) -> None:
        """(#170) Delete the shorter on-disk copies of the chain just written.

        A session that grows turn by turn is re-spilled every
        ``VLLM_MLX_SSD_SPILL_GROWN_DELTA`` tokens (#164), and every earlier
        copy stayed on disk until LRU reached it: one 68K session at a 4K
        delta would hold ~17 near-identical copies of itself and push other
        sessions out of the tier. A strict-prefix copy is redundant when the
        new entry can resume within ``supersede_slack`` tokens of its end
        (hybrid models resume mid-chain only at a checkpoint); otherwise it
        is kept.
        """
        slack = self._config.supersede_slack
        if slack <= 0:
            return
        try:
            positions = [cm["pos"] for cm in ckpt_meta or []]
            for row in self._index.lookup_prefix(tokens):
                n = row["num_tokens"]
                if n >= len(tokens):
                    continue
                if not any(n - slack <= p <= n for p in positions):
                    continue
                self._delete_entry(row["file_path"])
                self._index.delete_entry(tuple(tokens[:n]))
                with self._lock:
                    self._stats.superseded += 1
                    self._stats.superseded_bytes += row.get("memory_bytes") or 0
                logger.info(
                    "[system_kv_ssd] superseded %d-token copy by %d-token spill",
                    n,
                    len(tokens),
                )
        except Exception:
            logger.debug("[system_kv_ssd] supersede failed", exc_info=True)

    def _enforce_capacity(self) -> None:
        cfg = self._config
        try:
            while (
                self._index.get_total_bytes() > cfg.max_size_bytes
                or self._index.get_entry_count() > cfg.max_entries
            ):
                victims = self._index.get_lru(limit=1)
                if not victims:
                    break
                v = victims[0]
                self._delete_entry(v["file_path"])
                self._index.delete_entry(_blob_to_tokens(v["tokens_blob"]))
                with self._lock:
                    self._stats.evictions += 1
        except Exception:
            logger.debug("[system_kv_ssd] capacity enforcement failed", exc_info=True)

    def _delete_entry(self, file_path: str) -> None:
        entry_dir = os.path.join(self._data_dir, file_path)
        if os.path.isdir(entry_dir):
            shutil.rmtree(entry_dir, ignore_errors=True)

    # ---- promote ----------------------------------------------------------

    @property
    def index_version(self) -> int:
        """(#178) Changes whenever a lookup could answer differently."""
        return self._index.version

    def lookup_prefix(self, tokens: tuple[int, ...]) -> dict | None:
        """Longest stored entry whose tokens are a prefix of ``tokens``."""
        results = self._index.lookup_prefix(tokens)
        if results:
            return results[0]  # sorted num_tokens DESC
        return None

    def lookup_shared(
        self, tokens: tuple[int, ...], limit: int = 4
    ) -> list[dict]:
        """Stored entries that SHARE a prefix with ``tokens`` without being
        one (divergent chains — same system prompt, different history).

        Returns candidates with ``common_len`` (token-level divergence
        point), sorted by common_len descending. The caller combines this
        with each entry's checkpoint positions (``read_meta``) to pick the
        best partial-restore source.
        """
        return self._index.lookup_shared_prefix(tokens, limit=limit)

    def read_meta(self, file_path: str) -> dict | None:
        """Read just an entry's meta.json (cheap — no tensor I/O).

        Format v1 entries (pre-checkpoint) come back with an empty
        ``checkpoints`` list.
        """
        meta_path = os.path.join(self._data_dir, file_path, _META_FILE)
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            meta.setdefault("checkpoints", [])
            return meta
        except Exception:
            return None

    def read_entry(self, tokens: tuple[int, ...], file_path: str) -> dict | None:
        """Load an entry from disk. Returns ``{"snapshot": list,
        "checkpoints": list, "meta": list | None, "kinds": list | None}``
        or None on failure.

        Synchronous (safetensors read + dtype-exact mx.load). Quarantines and
        de-indexes a corrupt entry so it isn't retried. Format v1/v2 entries
        load with ``checkpoints == []`` / ``meta is None`` / ``kinds is
        None`` — correct for every model that could have written them
        (Rotating models could not cache before format v3).
        """
        import mlx.core as mx

        entry_dir = os.path.join(self._data_dir, file_path)
        snap_path = os.path.join(entry_dir, _SNAPSHOT_FILE)
        meta_path = os.path.join(entry_dir, _META_FILE)
        t0 = time.time()
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            tensors = mx.load(snap_path)
            snapshot = unflatten_snapshot(tensors, meta["layers"])
            checkpoints = unflatten_checkpoints(
                tensors, meta.get("checkpoints", [])
            )
            snap_meta_raw = meta.get("meta")
            snap_meta = (
                [tuple(m) if m else None for m in snap_meta_raw]
                if snap_meta_raw
                else None
            )
            snap_kinds = meta.get("kinds")
            mx.eval([a for st in snapshot for a in st])
            mx.eval([
                a
                for cp in checkpoints
                for st in cp["states"].values()
                for a in st
            ])
        except Exception as e:
            logger.warning("[system_kv_ssd] corrupt entry %s: %s", file_path, e)
            self._quarantine(tokens, file_path)
            with self._lock:
                self._stats.read_failures += 1
            return None
        dt = time.time() - t0
        nbytes = _snapshot_nbytes(snapshot)
        self._index.touch(tokens)
        with self._lock:
            self._stats.promote_count += 1
            self._stats.promote_bytes += nbytes
            self._stats.promote_latency_sum += dt
        logger.info(
            "[system_kv_ssd] promoted %d-token snapshot "
            "(%.1f MB, %d checkpoints, %.0f ms)",
            len(tokens),
            nbytes / 1e6,
            len(checkpoints),
            dt * 1000.0,
        )
        return {
            "snapshot": snapshot,
            "checkpoints": checkpoints,
            "meta": snap_meta,
            "kinds": snap_kinds,
            "gen_start": meta.get("gen_start"),  # (#170) None on older entries
        }

    def _quarantine(self, tokens: tuple[int, ...], file_path: str) -> None:
        try:
            self._index.delete_entry(tokens)
        except Exception:
            pass
        self._delete_entry(file_path)

    # ---- stats ------------------------------------------------------------

    def get_stats(self) -> dict:
        d = self._stats.to_dict()
        # The backlog is resident unified memory nothing else accounts for.
        with self._lock:
            d["queued_bytes"] = self._queued_bytes
        d["queue_depth"] = self._spill_queue.qsize()
        try:
            d["entry_count"] = self._index.get_entry_count()
            d["total_bytes"] = self._index.get_total_bytes()
        except Exception:
            pass
        return d
