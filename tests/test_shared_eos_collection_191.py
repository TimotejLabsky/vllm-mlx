# SPDX-License-Identifier: Apache-2.0
"""PATCHES.md #191 — the text and MLLM batched schedulers collect their stop
tokens through one helper, so a config-only EOS id (declared in config.json
or generation_config.json but not by the tokenizer) stops both paths."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_mlx.mllm_scheduler import MLLMScheduler
from vllm_mlx.scheduler import Scheduler
from vllm_mlx.utils.tokenizer import EXTRA_EOS_ENV, collect_stop_token_ids

VOCAB = {"<|end|>": 200020}


def _tok(path, eos=1, **extra):
    return SimpleNamespace(
        eos_token_id=eos,
        unk_token_id=0,
        name_or_path=str(path) if path is not None else None,
        convert_tokens_to_ids=lambda t: VOCAB.get(t, 0),
        **extra,
    )


def _text_scheduler(actual, wrapper):
    sched = Scheduler.__new__(Scheduler)
    sched._actual_tokenizer = actual
    sched.tokenizer = wrapper
    return sched


def _mllm_scheduler(tokenizer):
    return SimpleNamespace(processor=SimpleNamespace(tokenizer=tokenizer))


@pytest.fixture(autouse=True)
def _no_extra(monkeypatch):
    monkeypatch.delenv(EXTRA_EOS_ENV, raising=False)


@pytest.mark.parametrize("config_name", ["config.json", "generation_config.json"])
def test_config_only_eos_stops_both_paths(tmp_path, config_name):
    (tmp_path / config_name).write_text(json.dumps({"eos_token_id": [1, 106, 50]}))
    hf = _tok(tmp_path)  # tokenizer declares only <eos>=1
    # A wrapper that was NOT built with the config list (mlx-lm folds it in
    # when it loads; anything else that builds the scheduler did not).
    wrapper = _tok(None, eos_token_ids={1})

    text = Scheduler._get_stop_tokens(_text_scheduler(hf, wrapper))
    mllm = MLLMScheduler._get_stop_tokens(_mllm_scheduler(hf))
    assert text == mllm == {1, 106, 50}


def test_text_path_unions_both_tokenizer_views(tmp_path):
    hf = _tok(tmp_path, eos=2)
    wrapper = _tok(None, eos=2, eos_token_ids={2, 7})
    assert Scheduler._get_stop_tokens(_text_scheduler(hf, wrapper)) == {2, 7}


def test_extra_eos_env_applies_once_on_both_paths(tmp_path, monkeypatch):
    monkeypatch.setenv(EXTRA_EOS_ENV, "<|end|>, 42")
    hf = _tok(tmp_path)
    text = Scheduler._get_stop_tokens(_text_scheduler(hf, hf))
    mllm = MLLMScheduler._get_stop_tokens(_mllm_scheduler(hf))
    assert text == mllm == {1, 200020, 42}


def test_non_path_name_is_ignored():
    """A mock tokenizer's auto-attribute is not a path to read configs from."""
    tok = MagicMock(eos_token_id=3, eos_token_ids=None)
    assert collect_stop_token_ids([None, tok]) == {3}


def test_union_of_config_and_generation_config(tmp_path):
    """mlx-lm lets generation_config.json REPLACE config.json's list; the
    shared helper unions them (the one place the text stop set can grow)."""
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 9}))
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [1, 2]})
    )
    assert collect_stop_token_ids([_tok(tmp_path)]) == {1, 2, 9}
