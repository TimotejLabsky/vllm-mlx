"""PATCHES.md #194 — the MLLM prefix-cache budget does not depend on what
else was loaded when the route started (issue #163: Inkling got 1.56 GB,
``20%`` of the memory then FREE, with other routes co-resident)."""

from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import pytest

from vllm_mlx.memory_cache import MemoryCacheConfig, model_weight_bytes

GB = 1024**3


def test_working_set_basis_ignores_free_memory():
    cfg = MemoryCacheConfig(
        budget_basis="working_set",
        resident_model_bytes=20 * GB,
        max_memory_percent=0.20,
    )
    for free in (2 * GB, 40 * GB):
        with (
            patch(
                "vllm_mlx.memory_cache._get_working_set_memory",
                return_value=(60 * GB, "recommended working set"),
            ),
            patch("vllm_mlx.memory_cache._get_available_memory", return_value=free),
        ):
            assert cfg.compute_memory_limit() == int(40 * GB * 0.20)


def test_budget_inputs_are_logged(caplog):
    cfg = MemoryCacheConfig(budget_basis="working_set", resident_model_bytes=10 * GB)
    with patch(
        "vllm_mlx.memory_cache._get_working_set_memory",
        return_value=(50 * GB, "recommended working set"),
    ):
        with caplog.at_level("INFO", logger="vllm_mlx.memory_cache"):
            cfg.compute_memory_limit()
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "recommended working set 50.0 GB" in msg
    assert "model weights 10.0 GB" in msg


def test_explicit_mb_still_wins():
    cfg = MemoryCacheConfig(
        budget_basis="working_set", resident_model_bytes=GB, max_memory_mb=12288
    )
    assert cfg.compute_memory_limit() == 12288 * 1024 * 1024


def test_weights_past_the_working_set_floor_at_minimum():
    cfg = MemoryCacheConfig(budget_basis="working_set", resident_model_bytes=80 * GB)
    with patch(
        "vllm_mlx.memory_cache._get_working_set_memory",
        return_value=(60 * GB, "total RAM"),
    ):
        assert cfg.compute_memory_limit() == 100 * 1024 * 1024


def test_unreadable_working_set_falls_back_to_available():
    cfg = MemoryCacheConfig(budget_basis="working_set", max_memory_percent=0.25)
    with (
        patch("vllm_mlx.memory_cache._get_working_set_memory", return_value=(0, "")),
        patch("vllm_mlx.memory_cache._get_available_memory", return_value=8 * GB),
    ):
        assert cfg.compute_memory_limit() == 2 * GB


def test_default_basis_is_unchanged_for_the_text_path():
    cfg = MemoryCacheConfig(max_memory_percent=0.25)
    assert cfg.budget_basis == "available"
    with patch("vllm_mlx.memory_cache._get_available_memory", return_value=8 * GB):
        assert cfg.compute_memory_limit() == 2 * GB


def test_unknown_basis_rejected():
    with pytest.raises(ValueError):
        MemoryCacheConfig(budget_basis="free")


def test_model_weight_bytes_sums_parameters():
    layer = nn.Linear(16, 8)  # 16*8 + 8 fp32
    assert model_weight_bytes(layer) == (16 * 8 + 8) * 4
    assert model_weight_bytes(SimpleNamespace()) == 0
    mx.eval(layer.parameters())


def test_mllm_scheduler_uses_the_working_set_basis(monkeypatch):
    from tests.test_mllm_ssd_spill import _bare_scheduler, _install_fakes
    from vllm_mlx.mllm_scheduler import MLLMSchedulerConfig

    _, _, generator_kwargs = _install_fakes(monkeypatch, SimpleNamespace())
    sched = _bare_scheduler(MLLMSchedulerConfig())
    sched.model = nn.Linear(4, 4)
    sched._ensure_batch_generator()
    cfg = generator_kwargs[0]["prefix_cache_config"]
    assert cfg.budget_basis == "working_set"
    assert cfg.resident_model_bytes == (16 + 4) * 4
