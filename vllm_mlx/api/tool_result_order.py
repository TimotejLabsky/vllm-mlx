# SPDX-License-Identifier: Apache-2.0
"""Parallel tool results in the order of the calls they answer (fork #158).

An agent that runs several tool calls at once returns the results in the
order they finished, each with its own id. Chat templates that render a
tool result without that id (Qwen's ``<tool_response>`` body, and the
non-native ``[Tool Result (id)]`` text some routes fall back to) leave the
model to pair results with calls by position, so a swapped pair attributes
each result to the other call.

``order_tool_results`` puts every run of consecutive ``role="tool"``
messages into the order of the ``tool_calls`` of the assistant turn(s)
right before it. It moves messages only; no message is changed, dropped or
merged. A result whose id matches no call keeps its place after the
matched ones, in the order it arrived.

``VLLM_MLX_TOOL_RESULT_ORDER=0`` turns it off.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return os.environ.get("VLLM_MLX_TOOL_RESULT_ORDER", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _get(message: Any, key: str) -> Any:
    if isinstance(message, dict):
        return message.get(key)
    return getattr(message, key, None)


def _call_ids(message: Any) -> list[str]:
    ids = []
    for call in _get(message, "tool_calls") or []:
        call_id = _get(call, "id")
        if isinstance(call_id, str) and call_id:
            ids.append(call_id)
    return ids


def order_tool_results(messages: list[Any]) -> list[Any]:
    """Return ``messages`` with each tool-result run in call order.

    Accepts dicts and pydantic messages, mixed. Returns the input list
    itself when nothing moves.
    """
    if not enabled() or len(messages) < 3:
        return messages

    ordered: list[Any] | None = None
    moved_runs = 0
    index = 0
    total = len(messages)
    while index < total:
        if _get(messages[index], "role") != "tool":
            index += 1
            continue
        start = index
        while index < total and _get(messages[index], "role") == "tool":
            index += 1
        if index - start < 2:
            continue

        # The calls this run answers: the nearest earlier assistant turn
        # (an assistant text turn and its tool-call turn can arrive as two
        # messages; they are merged later). An Anthropic user turn that
        # carries text beside its tool_result blocks converts to a user
        # message followed by the results, so user/system messages between
        # the calls and the run are stepped over; another tool run is not.
        rank: dict[str, int] = {}
        back = start - 1
        while back >= 0 and _get(messages[back], "role") in ("user", "system"):
            back -= 1
        turns = []
        while back >= 0 and _get(messages[back], "role") == "assistant":
            turns.append(messages[back])
            back -= 1
        for turn in reversed(turns):
            for call_id in _call_ids(turn):
                rank.setdefault(call_id, len(rank))
        if not rank:
            continue

        run = messages[start:index]
        unmatched = len(rank)
        keys = [rank.get(_get(m, "tool_call_id") or "", unmatched) for m in run]
        if keys == sorted(keys):
            continue
        # sorted() is stable: results that share a key (duplicate or
        # unknown ids) keep the order they arrived in.
        by_call = [m for _, m in sorted(zip(keys, run), key=lambda pair: pair[0])]
        if ordered is None:
            ordered = list(messages)
        ordered[start:index] = by_call
        moved_runs += 1

    if ordered is None:
        return messages
    logger.info(
        "Reordered parallel tool results into call order (%d run(s))", moved_runs
    )
    return ordered
