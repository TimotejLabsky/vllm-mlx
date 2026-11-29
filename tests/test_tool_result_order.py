"""Parallel tool results reach the template in call order (fork #158)."""

import pytest

from vllm_mlx.api.anthropic_adapter import anthropic_to_openai
from vllm_mlx.api.anthropic_models import (
    AnthropicContentBlock,
    AnthropicMessage,
    AnthropicRequest,
)
from vllm_mlx.api.models import Message
from vllm_mlx.api.tool_result_order import order_tool_results


def _call(call_id, name="read"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }


def _assistant(*ids):
    return {"role": "assistant", "content": "", "tool_calls": [_call(i) for i in ids]}


def _tool(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _ids(messages):
    return [m["tool_call_id"] for m in messages if m["role"] == "tool"]


def test_swapped_pair_is_put_in_call_order_with_content_bound_to_its_id():
    messages = [
        {"role": "user", "content": "read both"},
        _assistant("a", "b"),
        _tool("b", "B-content"),
        _tool("a", "A-content"),
    ]
    out = order_tool_results(messages)
    assert [(m["tool_call_id"], m["content"]) for m in out[2:]] == [
        ("a", "A-content"),
        ("b", "B-content"),
    ]
    # the input list is not mutated
    assert _ids(messages) == ["b", "a"]


@pytest.mark.parametrize(
    "messages",
    [
        [_assistant("a", "b"), _tool("a", "1"), _tool("b", "2")],  # ordered
        [{"role": "user", "content": "x"}, _assistant("a"), _tool("a", "1")],  # one
        [
            {"role": "user", "content": "x"},
            _tool("b", "2"),
            _tool("a", "1"),
        ],  # no calls
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
    ],
)
def test_nothing_to_move_returns_the_same_list(messages):
    assert order_tool_results(messages) is messages


def test_unknown_ids_follow_the_matched_ones_in_arrival_order():
    messages = [
        _assistant("a", "b"),
        _tool("zz", "?"),
        _tool("b", "2"),
        _tool("", "empty"),
        _tool("a", "1"),
    ]
    assert _ids(order_tool_results(messages)) == ["a", "b", "zz", ""]


def test_each_run_is_ordered_against_its_own_assistant_turn():
    messages = [
        _assistant("a", "b"),
        _tool("b", "2"),
        _tool("a", "1"),
        _assistant("c", "d"),
        _tool("d", "4"),
        _tool("c", "3"),
    ]
    assert _ids(order_tool_results(messages)) == ["a", "b", "c", "d"]


def test_text_turn_plus_call_turn_and_two_call_turns_count_as_one():
    messages = [
        {"role": "assistant", "content": "let me look"},
        _assistant("a"),
        _assistant("b", "c"),
        _tool("c", "3"),
        _tool("a", "1"),
        _tool("b", "2"),
    ]
    assert _ids(order_tool_results(messages)) == ["a", "b", "c"]


def test_pydantic_messages_are_ordered_too():
    messages = [
        Message(role="user", content="go"),
        Message(role="assistant", content="", tool_calls=[_call("a"), _call("b")]),
        Message(role="tool", tool_call_id="b", content="2"),
        Message(role="tool", tool_call_id="a", content="1"),
    ]
    out = order_tool_results(messages)
    assert [m.tool_call_id for m in out[2:]] == ["a", "b"]
    assert out[2] is messages[3]


def test_env_switch_turns_it_off(monkeypatch):
    monkeypatch.setenv("VLLM_MLX_TOOL_RESULT_ORDER", "0")
    messages = [_assistant("a", "b"), _tool("b", "2"), _tool("a", "1")]
    assert order_tool_results(messages) is messages


def _anthropic_request(with_text):
    results = [
        AnthropicContentBlock(type="tool_result", tool_use_id="b", content="B"),
        AnthropicContentBlock(type="tool_result", tool_use_id="a", content="A"),
    ]
    if with_text:
        results.insert(0, AnthropicContentBlock(type="text", text="and then?"))
    return AnthropicRequest(
        model="m",
        max_tokens=16,
        messages=[
            AnthropicMessage(role="user", content="read both"),
            AnthropicMessage(
                role="assistant",
                content=[
                    AnthropicContentBlock(
                        type="tool_use", id="a", name="read", input={}
                    ),
                    AnthropicContentBlock(
                        type="tool_use", id="b", name="read", input={}
                    ),
                ],
            ),
            AnthropicMessage(role="user", content=results),
        ],
    )


@pytest.mark.parametrize("with_text", [False, True])
def test_claude_code_completion_order_through_the_adapter(with_text):
    """The shape Claude Code sends: results in completion order, optionally
    beside user text (which converts to a user message BEFORE the results)."""
    converted = anthropic_to_openai(_anthropic_request(with_text)).messages
    out = order_tool_results(converted)
    tools = [(m.tool_call_id, m.content) for m in out if m.role == "tool"]
    assert tools == [("a", "A"), ("b", "B")]
    assert len(out) == len(converted)
