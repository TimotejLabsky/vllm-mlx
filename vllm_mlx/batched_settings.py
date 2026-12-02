"""Typed settings for the batched system-KV cache (fork patch #197, issue #166).

Every ``VLLM_MLX_*`` variable :class:`~vllm_mlx.batched_system_kv.BatchedSystemKV`
reads lives here as one field of a frozen dataclass: its env name, effective
default, parse rule and a one-line doc. ``BatchedKVSettings.from_env()`` parses
them once (the cache's ``__init__``, i.e. the same moment the scattered reads
used to happen), the scheduler hook logs the non-default ones in one line, and
``stats()["settings"]`` exposes the effective values under ``/v1/status``.

Parse rules are the ones the reads had before this patch, quirks included
(pinned per variable by ``tests/test_batched_settings.py``):

* ``int``: ``int(raw or default)``; a value ``int()`` rejects -> default.
  Empty string -> default. Negative values pass unless the field clamps.
* ``gt0``: an ``int`` read that is on when ``> 0`` ("0", "-1", garbage = off).
* ``opt_float``: unset / empty / garbage -> ``None``.
* SSD floats: unset -> the documented default, empty -> the ``or`` fallback
  (``SSD_SYSTEM_KV_BUSY_WRITE_S=""`` means 0, not 30), garbage -> ``None``,
  which the SSD init turns into "SSD init failed; disabled" exactly as the
  old ``float()`` raise did.

No default is changed here: promoting route-proven flags is issue #167.
"""

from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

# --------------------------------------------------------------- parse rules


def parse_int(raw: Optional[str], default: int) -> int:
    """``int(raw or default)``; ``ValueError`` -> default (old ``_env_int``)."""
    try:
        return int(raw or default)
    except ValueError:
        return default


def parse_opt_float(raw: Optional[str]) -> Optional[float]:
    """Unset / empty / unparsable -> None (old ``_env_float``)."""
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def parse_word_flag(raw: Optional[str], strip: bool) -> bool:
    """``1`` / ``true`` / ``yes`` (case-insensitive). ``strip`` mirrors whether
    the original read stripped whitespace (MISS_CUT did, SYSTEM_KV did not)."""
    value = raw or ""
    if strip:
        value = value.strip()
    return value.lower() in ("1", "true", "yes")


def _ssd_float(raw: Optional[str], unset: str, empty: float) -> Optional[float]:
    """``float(os.environ.get(name, unset) or empty)`` with the raise turned
    into None (the consumer re-raises inside the SSD init's try)."""
    try:
        return float((unset if raw is None else raw) or empty)
    except ValueError:
        return None


def _int_rule(default: int, lo: Optional[int] = None) -> Callable:
    if lo is None:
        return lambda raw: parse_int(raw, default)
    return lambda raw: max(lo, parse_int(raw, default))


def _gt0_rule(default: int = 0) -> Callable:
    return lambda raw: parse_int(raw, default) > 0


def _setting(env: str, default: Any, parse: Callable, doc: str):
    return field(default=default, metadata={"env": env, "parse": parse, "doc": doc})


# ---------------------------------------------------------------- settings


@dataclass(frozen=True)
class BatchedKVSettings:
    """Effective batched system-KV settings. Field default == what an unset
    variable parses to (pinned by a test)."""

    # -- enablement / bag shape
    enabled: bool = _setting(
        "VLLM_MLX_BATCHED_SYSTEM_KV",
        False,
        lambda raw: parse_word_flag(raw, strip=False),
        "build the batched hybrid-safe prefix cache (1/true/yes; not stripped)",
    )
    slots: int = _setting(
        "VLLM_MLX_SYSTEM_KV_SLOTS", 4, _int_rule(4, 1), "max entries (>=1)"
    )
    ram_mb: int = _setting(
        "VLLM_MLX_SYSTEM_KV_RAM_MB",
        0,
        _int_rule(0),
        "RAM budget MB, 0 = unlimited; the floor in dynamic mode (#101)",
    )
    ram_dynamic: bool = _setting(
        "VLLM_MLX_SYSTEM_KV_RAM_DYNAMIC",
        False,
        _gt0_rule(),
        "let the budget grow into free headroom under the watermark (#101)",
    )
    ram_max_mb: int = _setting(
        "VLLM_MLX_SYSTEM_KV_RAM_MAX_MB", 0, _int_rule(0), "dynamic budget cap MB"
    )
    ram_reserve_mb: int = _setting(
        "VLLM_MLX_SYSTEM_KV_RAM_RESERVE_MB",
        8192,
        _int_rule(8192),
        "prefill reserve MB kept free by the dynamic budget",
    )
    ckpt_capacity: int = _setting(
        "VLLM_MLX_SYSTEM_KV_CHECKPOINTS",
        8,
        _int_rule(8, 1),
        "checkpoints kept per entry (>=1)",
    )
    partial_min: int = _setting(
        "VLLM_MLX_SYSTEM_KV_PARTIAL_MIN",
        256,
        _int_rule(256, 1),
        "min shared tokens for a partial hit (>=1)",
    )
    ckpt_interval: int = _setting(
        "VLLM_MLX_BATCHED_KV_CKPT_INTERVAL",
        2048,
        _int_rule(2048, 256),
        "prefill segment / checkpoint interval tokens (>=256)",
    )
    boundary_min_step: int = _setting(
        "VLLM_MLX_BATCHED_KV_BOUNDARY_MIN_STEP",
        2048,
        _int_rule(2048, 0),
        "min distance between message-boundary checkpoints (#88, >=0)",
    )
    match_memo_on: bool = _setting(
        "VLLM_MLX_BATCHED_MATCH_MEMO",
        True,
        _gt0_rule(1),
        "per-request prefix-match memo (#178); 0 = off",
    )
    gen_span_max: int = _setting(
        "VLLM_MLX_BATCHED_GEN_SPAN_MAX",
        4096,
        _int_rule(4096),
        "generated-span registry capacity (#163)",
    )
    # -- admission gates
    pad_waste_mb: int = _setting(
        "VLLM_MLX_BATCHED_PAD_WASTE_MB",
        0,
        _int_rule(0),
        "co-batch pad-waste budget MB, 0 = off",
    )
    kv_budget_mb: int = _setting(
        "VLLM_MLX_BATCHED_KV_BUDGET_MB",
        0,
        _int_rule(0),
        "total padded-KV budget MB, 0 = off",
    )
    bpt_floor_kb: int = _setting(
        "VLLM_MLX_BATCHED_BPT_FLOOR_KB",
        0,
        _int_rule(0),
        "bytes/token floor KB for the gates (#102), 0 = off",
    )
    mem_watermark_pct: int = _setting(
        "VLLM_MLX_BATCHED_MEM_WATERMARK_PCT",
        0,
        _int_rule(0),
        "admission + #48 relief watermark, % of working set, 0 = off",
    )
    solo_transient_mb: int = _setting(
        "VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB",
        0,
        _int_rule(0),
        "per-chunk prefill transient MB for the solo guard (#105), 0 = off",
    )
    solo_ceiling_pct: int = _setting(
        "VLLM_MLX_BATCHED_SOLO_CEILING_PCT",
        95,
        _int_rule(95),
        "OOM wall the solo / projected guards price against, % of working set",
    )
    score_bytes_per_pair: Optional[float] = _setting(
        "VLLM_MLX_BATCHED_SCORE_BYTES_PER_PAIR",
        None,
        lambda raw: (None if (v := parse_opt_float(raw)) is None else max(0.0, v)),
        "override the probed attention-score bytes/pair (#150); None = probe",
    )
    attn_geometry_override: str = _setting(
        "VLLM_MLX_BATCHED_ATTN_GEOMETRY",
        "",
        lambda raw: raw or "",
        "heads,kv_heads,head_dim override (#150); invalid = no geometry",
    )
    lazy_restore: bool = _setting(
        "VLLM_MLX_BATCHED_LAZY_RESTORE",
        False,
        _gt0_rule(),
        "build restored caches at admission, not enqueue (#106)",
    )
    projected_admission: bool = _setting(
        "VLLM_MLX_BATCHED_PROJECTED_ADMISSION",
        False,
        _gt0_rule(),
        "project process memory against the OOM wall before admitting (#106)",
    )
    admission_sjf: bool = _setting(
        "VLLM_MLX_BATCHED_ADMISSION_ORDER",
        False,
        lambda raw: ("fcfs" if raw is None else raw).lower() == "sjf",
        "sjf = shortest-job-first admission (#131); anything else = fcfs",
    )
    sjf_window: int = _setting(
        "VLLM_MLX_BATCHED_SJF_WINDOW",
        8,
        _int_rule(8, 1),
        "waiting requests ranked by SJF (>=1)",
    )
    sjf_aging_tok_per_s: int = _setting(
        "VLLM_MLX_BATCHED_SJF_AGING_TOK_PER_S",
        100,
        _int_rule(100, 0),
        "SJF aging credit, tokens per second waited (>=0)",
    )
    sjf_max_wait_s: int = _setting(
        "VLLM_MLX_BATCHED_SJF_MAX_WAIT_S",
        240,
        _int_rule(240, 0),
        "SJF starvation bound seconds (>=0)",
    )
    turn_hold_s: float = _setting(
        "VLLM_MLX_BATCHED_TURN_HOLD_S",
        0.0,
        lambda raw: parse_opt_float(raw) or 0.0,
        "turn-affinity hold seconds (#165), 0 = off",
    )
    turn_hold_min_tokens: int = _setting(
        "VLLM_MLX_BATCHED_TURN_HOLD_MIN_TOKENS",
        16384,
        _int_rule(16384),
        "min finished-turn chain length that arms the hold (#165)",
    )
    # -- matching / reconcile
    divergence_log: bool = _setting(
        "VLLM_MLX_DIVERGENCE_LOG",
        False,
        lambda raw: raw == "1",
        "divergence-point log (#128); exactly '1'",
    )
    reconcile_generated_on: bool = _setting(
        "VLLM_MLX_BATCHED_RECONCILE_GENERATED",
        False,
        _gt0_rule(),
        "splice the model's own tokens over a whitespace re-render (#139)",
    )
    reconcile_max_tail: int = _setting(
        "VLLM_MLX_BATCHED_RECONCILE_MAX_TAIL",
        4096,
        _int_rule(4096, 0),
        "max tail tokens the reconcile walks (>=0)",
    )
    reconcile_tool_order_on: bool = _setting(
        "VLLM_MLX_BATCHED_RECONCILE_TOOL_ORDER",
        False,
        _gt0_rule(),
        "also splice re-ordered tool-call arguments (patch #166)",
    )
    miss_cut_on: bool = _setting(
        "VLLM_MLX_BATCHED_MISS_CUT",
        False,
        lambda raw: parse_word_flag(raw, strip=True),
        "checkpoint a MISS at its split with an entry (#177; 1/true/yes)",
    )
    # -- SSD tier
    ssd_prefer_gain: int = _setting(
        "VLLM_MLX_SYSTEM_KV_SSD_PREFER_GAIN",
        512,
        _int_rule(512, 0),
        "SSD candidate beats a RAM partial by this many tokens (#117), 0 = off",
    )
    ssd_dir: Optional[str] = _setting(
        "VLLM_MLX_SSD_SYSTEM_KV_DIR",
        None,
        lambda raw: raw or None,
        "SSD tier base dir; unset/empty = no SSD tier",
    )
    ssd_gb: Optional[float] = _setting(
        "VLLM_MLX_SSD_SYSTEM_KV_GB",
        50.0,
        lambda raw: _ssd_float(raw, "50", 50),
        "SSD tier cap GB (empty = 50; garbage disables the tier)",
    )
    ssd_max_queued_gb: Optional[float] = _setting(
        "VLLM_MLX_SSD_SYSTEM_KV_MAX_QUEUED_GB",
        4.0,
        lambda raw: _ssd_float(raw, "4", 4),
        "SSD write backlog cap GB (#103; empty = 4; garbage disables the tier)",
    )
    ssd_busy_write_s: Optional[float] = _setting(
        "VLLM_MLX_SSD_SYSTEM_KV_BUSY_WRITE_S",
        30.0,
        lambda raw: _ssd_float(raw, "30", 0),
        "write while busy after this wait (#103; EMPTY = 0; garbage disables)",
    )
    spill_grown_delta: int = _setting(
        "VLLM_MLX_SSD_SPILL_GROWN_DELTA",
        0,
        _int_rule(0),
        "spill a grown chain this many tokens past its disk copy (#164), 0 = off",
    )
    spill_min_tokens: int = _setting(
        "VLLM_MLX_SSD_SPILL_MIN_TOKENS",
        0,
        _int_rule(0, 0),
        "chains shorter than this stay RAM-only (#169), 0 = spill all",
    )

    # ------------------------------------------------------------------ API

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None):
        env = os.environ if environ is None else environ
        return cls(
            **{
                f.name: f.metadata["parse"](env.get(f.metadata["env"]))
                for f in dataclasses.fields(cls)
            }
        )

    @classmethod
    def describe(cls) -> list:
        """``[(env, field, default, doc)]`` for docs / the PR table."""
        return [
            (f.metadata["env"], f.name, f.default, f.metadata["doc"])
            for f in dataclasses.fields(cls)
        ]

    def as_env_dict(self) -> dict:
        """Effective value per env-var name (the ``/v1/status`` block).
        Non-finite floats become strings: the status JSON forbids NaN/inf."""
        out = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if isinstance(value, float) and not math.isfinite(value):
                value = str(value)
            out[f.metadata["env"]] = value
        return out

    def non_defaults(self) -> dict:
        """Env name -> effective value, for settings that differ from the
        default (NaN counts as non-default)."""
        out = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if value == f.default and not (
                isinstance(value, float) and math.isnan(value)
            ):
                continue
            out[f.metadata["env"]] = value
        return out

    def log_line(self) -> str:
        diff = self.non_defaults()
        if not diff:
            return "all defaults"
        return " ".join(f"{k}={v}" for k, v in sorted(diff.items()))
