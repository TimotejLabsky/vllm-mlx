"""Patch #197 (issue #166): BatchedKVSettings parses every batched system-KV
env var exactly as the scattered reads in ``BatchedSystemKV.__init__`` did.

``_OLD`` holds the pre-#197 expressions, copied verbatim from
``batched_system_kv.py`` (2c378f4b) with ``os.environ`` swapped for a dict.
Each one is compared against ``BatchedKVSettings.from_env`` over valid,
empty, garbage and boundary inputs. ``RAISE`` marks inputs the old SSD reads
raised on (the SSD init caught it and disabled the tier); the new parse
yields ``None`` there and the init re-raises.
"""

import logging
import math

import pytest

from vllm_mlx import batched_system_kv as bkv
from vllm_mlx.batched_settings import BatchedKVSettings

RAISE = "RAISE"


def _old_env_int(env, name, default):
    try:
        return int(env.get(name, "") or default)
    except ValueError:
        return default


def _old_env_float(env, name):
    raw = env.get(name, "")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _old_score(env):
    override = _old_env_float(env, "VLLM_MLX_BATCHED_SCORE_BYTES_PER_PAIR")
    return None if override is None else max(0.0, override)


def _raising(fn):
    def wrapped(env):
        try:
            return fn(env)
        except ValueError:
            return RAISE

    return wrapped


I = _old_env_int  # noqa: E741 - short alias for the table

_OLD = {
    "enabled": lambda e: e.get("VLLM_MLX_BATCHED_SYSTEM_KV", "").lower()
    in ("1", "true", "yes"),
    "match_memo_on": lambda e: I(e, "VLLM_MLX_BATCHED_MATCH_MEMO", 1) > 0,
    "slots": lambda e: max(1, I(e, "VLLM_MLX_SYSTEM_KV_SLOTS", 4)),
    "ram_mb": lambda e: I(e, "VLLM_MLX_SYSTEM_KV_RAM_MB", 0),
    "ram_dynamic": lambda e: I(e, "VLLM_MLX_SYSTEM_KV_RAM_DYNAMIC", 0) > 0,
    "ram_max_mb": lambda e: I(e, "VLLM_MLX_SYSTEM_KV_RAM_MAX_MB", 0),
    "ram_reserve_mb": lambda e: I(e, "VLLM_MLX_SYSTEM_KV_RAM_RESERVE_MB", 8192),
    "ckpt_capacity": lambda e: max(1, I(e, "VLLM_MLX_SYSTEM_KV_CHECKPOINTS", 8)),
    "partial_min": lambda e: max(1, I(e, "VLLM_MLX_SYSTEM_KV_PARTIAL_MIN", 256)),
    "ckpt_interval": lambda e: max(
        256, I(e, "VLLM_MLX_BATCHED_KV_CKPT_INTERVAL", 2048)
    ),
    "boundary_min_step": lambda e: max(
        0, I(e, "VLLM_MLX_BATCHED_KV_BOUNDARY_MIN_STEP", 2048)
    ),
    "pad_waste_mb": lambda e: I(e, "VLLM_MLX_BATCHED_PAD_WASTE_MB", 0),
    "kv_budget_mb": lambda e: I(e, "VLLM_MLX_BATCHED_KV_BUDGET_MB", 0),
    "bpt_floor_kb": lambda e: I(e, "VLLM_MLX_BATCHED_BPT_FLOOR_KB", 0),
    "solo_transient_mb": lambda e: I(e, "VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB", 0),
    "solo_ceiling_pct": lambda e: I(e, "VLLM_MLX_BATCHED_SOLO_CEILING_PCT", 95),
    "score_bytes_per_pair": _old_score,
    "attn_geometry_override": lambda e: e.get("VLLM_MLX_BATCHED_ATTN_GEOMETRY", ""),
    "lazy_restore": lambda e: I(e, "VLLM_MLX_BATCHED_LAZY_RESTORE", 0) > 0,
    "projected_admission": lambda e: I(e, "VLLM_MLX_BATCHED_PROJECTED_ADMISSION", 0)
    > 0,
    "admission_sjf": lambda e: e.get("VLLM_MLX_BATCHED_ADMISSION_ORDER", "fcfs").lower()
    == "sjf",
    "sjf_window": lambda e: max(1, I(e, "VLLM_MLX_BATCHED_SJF_WINDOW", 8)),
    "sjf_aging_tok_per_s": lambda e: max(
        0, I(e, "VLLM_MLX_BATCHED_SJF_AGING_TOK_PER_S", 100)
    ),
    "sjf_max_wait_s": lambda e: max(0, I(e, "VLLM_MLX_BATCHED_SJF_MAX_WAIT_S", 240)),
    "divergence_log": lambda e: e.get("VLLM_MLX_DIVERGENCE_LOG") == "1",
    "reconcile_generated_on": lambda e: I(e, "VLLM_MLX_BATCHED_RECONCILE_GENERATED", 0)
    > 0,
    "reconcile_max_tail": lambda e: max(
        0, I(e, "VLLM_MLX_BATCHED_RECONCILE_MAX_TAIL", 4096)
    ),
    "reconcile_tool_order_on": lambda e: I(
        e, "VLLM_MLX_BATCHED_RECONCILE_TOOL_ORDER", 0
    )
    > 0,
    "ssd_prefer_gain": lambda e: max(
        0, I(e, "VLLM_MLX_SYSTEM_KV_SSD_PREFER_GAIN", 512)
    ),
    "miss_cut_on": lambda e: e.get("VLLM_MLX_BATCHED_MISS_CUT", "").strip().lower()
    in ("1", "true", "yes"),
    "mem_watermark_pct": lambda e: I(e, "VLLM_MLX_BATCHED_MEM_WATERMARK_PCT", 0),
    # ``if ssd_base:`` gated the tier, so "" and unset are the same (None).
    "ssd_dir": lambda e: e.get("VLLM_MLX_SSD_SYSTEM_KV_DIR") or None,
    "ssd_gb": _raising(lambda e: float(e.get("VLLM_MLX_SSD_SYSTEM_KV_GB", "50") or 50)),
    "ssd_max_queued_gb": _raising(
        lambda e: float(e.get("VLLM_MLX_SSD_SYSTEM_KV_MAX_QUEUED_GB", "4") or 4)
    ),
    "ssd_busy_write_s": _raising(
        lambda e: float(e.get("VLLM_MLX_SSD_SYSTEM_KV_BUSY_WRITE_S", "30") or 0)
    ),
    "gen_span_max": lambda e: I(e, "VLLM_MLX_BATCHED_GEN_SPAN_MAX", 4096),
    "spill_grown_delta": lambda e: I(e, "VLLM_MLX_SSD_SPILL_GROWN_DELTA", 0),
    "spill_min_tokens": lambda e: max(0, I(e, "VLLM_MLX_SSD_SPILL_MIN_TOKENS", 0)),
    "turn_hold_s": lambda e: _old_env_float(e, "VLLM_MLX_BATCHED_TURN_HOLD_S") or 0.0,
    "turn_hold_min_tokens": lambda e: I(
        e, "VLLM_MLX_BATCHED_TURN_HOLD_MIN_TOKENS", 16384
    ),
}

# None = unset. Covers valid, empty, whitespace, garbage, signs, floats,
# boundaries around every clamp, flag words, and float specials.
_INPUTS = [
    None,
    "",
    " ",
    "0",
    "1",
    "-1",
    "-5000",
    "2",
    "7",
    " 7 ",
    "+3",
    "1_000",
    "255",
    "256",
    "257",
    "4096",
    "100000",
    "2.5",
    "-0.5",
    "1e3",
    "nan",
    "inf",
    "garbage",
    "true",
    "TRUE",
    " true",
    "yes",
    "on",
    "sjf",
    "SJF",
    " sjf",
    "fcfs",
    "8,2,128",
    "/tmp/ssd",
]


def _norm(v):
    if v is None:
        return RAISE  # only the SSD floats map None <-> RAISE (checked below)
    return v


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        return math.isnan(b)
    return a == b and type(a) is type(b)


def _fields():
    return {env: name for env, name, _d, _doc in BatchedKVSettings.describe()}


def test_197_table_covers_every_field():
    assert set(_OLD) == set(_fields().values())


@pytest.mark.parametrize("raw", _INPUTS, ids=repr)
@pytest.mark.parametrize("field_name", sorted(_OLD))
def test_197_new_parse_equals_old(field_name, raw):
    env_name = {v: k for k, v in _fields().items()}[field_name]
    env = {} if raw is None else {env_name: raw}
    old = _OLD[field_name](env)
    new = getattr(BatchedKVSettings.from_env(env), field_name)
    if field_name in ("ssd_gb", "ssd_max_queued_gb", "ssd_busy_write_s"):
        new = _norm(new)
    # int-valued old results stay ints, floats stay floats, bools stay bools
    assert _same(old, new), (field_name, raw, old, new)


def test_197_field_default_is_the_unset_parse():
    unset = BatchedKVSettings.from_env({})
    assert unset == BatchedKVSettings()
    for _env, name, default, doc in BatchedKVSettings.describe():
        assert _same(getattr(unset, name), default), name
        assert doc


def test_197_other_vars_do_not_leak_into_one_another():
    env = {"VLLM_MLX_SYSTEM_KV_SLOTS": "9", "VLLM_MLX_BATCHED_TURN_HOLD_S": "6"}
    s = BatchedKVSettings.from_env(env)
    assert s.slots == 9 and s.turn_hold_s == 6.0
    assert s.non_defaults() == {
        "VLLM_MLX_SYSTEM_KV_SLOTS": 9,
        "VLLM_MLX_BATCHED_TURN_HOLD_S": 6.0,
    }
    assert s.log_line() == (
        "VLLM_MLX_BATCHED_TURN_HOLD_S=6.0 VLLM_MLX_SYSTEM_KV_SLOTS=9"
    )
    assert BatchedKVSettings().log_line() == "all defaults"


class _FakeModel:
    layers = []


def test_197_cache_attributes_come_from_the_settings(monkeypatch):
    for env_name in _fields():
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv("VLLM_MLX_SYSTEM_KV_SLOTS", "0")  # clamps to 1
    monkeypatch.setenv("VLLM_MLX_BATCHED_ADMISSION_ORDER", "sjf")
    monkeypatch.setenv("VLLM_MLX_BATCHED_TURN_HOLD_S", "garbage")
    monkeypatch.setenv("VLLM_MLX_SYSTEM_KV_SSD_PREFER_GAIN", "-3")
    kv = bkv.BatchedSystemKV(_FakeModel())
    assert kv.settings == BatchedKVSettings.from_env()
    assert kv.slots == 1
    assert kv.admission_sjf is True
    assert kv.turn_hold_s == 0.0
    assert kv.ssd_prefer_gain == 0
    assert kv.ckpt_interval == 2048 and kv.sjf_max_wait_s == 240
    # explicit settings win over the env (tests / future step-2 callers)
    kv2 = bkv.BatchedSystemKV(
        _FakeModel(), settings=BatchedKVSettings(slots=3, lazy_restore=True)
    )
    assert kv2.slots == 3 and kv2.lazy_restore is True and not kv2.admission_sjf


def test_197_status_block_exposes_effective_settings(monkeypatch):
    monkeypatch.setenv("VLLM_MLX_BATCHED_KV_BUDGET_MB", "4096")
    kv = bkv.BatchedSystemKV(_FakeModel())
    settings = kv.stats()["settings"]
    assert settings["VLLM_MLX_BATCHED_KV_BUDGET_MB"] == 4096
    assert set(settings) == set(_fields())


def test_197_garbage_ssd_float_still_disables_the_tier(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_MLX_SSD_SYSTEM_KV_BUSY_WRITE_S", "soon")
    kv = bkv.BatchedSystemKV(_FakeModel())
    assert not kv.has_ssd


def test_197_maybe_create_logs_non_defaults_once(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_MLX_BATCHED_SYSTEM_KV", "1")
    monkeypatch.setenv("VLLM_MLX_BATCHED_LAZY_RESTORE", "1")
    with caplog.at_level(logging.INFO, logger="vllm_mlx.batched_system_kv"):
        kv = bkv.maybe_create(_FakeModel(), None)
    assert kv is not None
    lines = [r.getMessage() for r in caplog.records if "settings" in r.getMessage()]
    assert len(lines) == 1
    assert "VLLM_MLX_BATCHED_LAZY_RESTORE=True" in lines[0]
    assert "VLLM_MLX_BATCHED_SYSTEM_KV=True" in lines[0]


def test_197_status_block_is_strict_json_safe():
    import json

    s = BatchedKVSettings.from_env({"VLLM_MLX_BATCHED_TURN_HOLD_S": "nan"})
    json.dumps(s.as_env_dict(), allow_nan=False)
    assert s.as_env_dict()["VLLM_MLX_BATCHED_TURN_HOLD_S"] == "nan"
