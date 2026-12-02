# SPDX-License-Identifier: Apache-2.0
"""Fork #188: an unsupported content part is a 400 that names it, never a skip."""

import json

import pytest
from fastapi.testclient import TestClient

import vllm_mlx.server as server
from vllm_mlx.api.anthropic_adapter import anthropic_to_openai
from vllm_mlx.api.anthropic_models import AnthropicRequest
from vllm_mlx.api.content_parts import ContentPartRejected, normalize_chat_content
from vllm_mlx.api.models import Message
from vllm_mlx.api.responses_models import ResponsesRequest
from vllm_mlx.api.utils import extract_multimodal_content
from vllm_mlx.engine.base import GenerationOutput

# ---------------------------------------------------------------------------
# OpenAI chat
# ---------------------------------------------------------------------------


def test_known_parts_pass_through_as_the_same_object():
    content = [
        {"type": "text", "text": "a"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]
    assert normalize_chat_content(content) is content
    assert normalize_chat_content("plain") == "plain"


@pytest.mark.parametrize("part_type", ["input_audio", "input_file", "bogus", ""])
def test_unknown_part_is_rejected_by_name(part_type):
    content = [{"type": "text", "text": "a"}, {"type": part_type}]
    if part_type in ("input_file",):
        content[1]["file_id"] = "file-123"
    with pytest.raises(ContentPartRejected) as info:
        normalize_chat_content(content)
    if part_type and part_type != "input_file":
        assert repr(part_type) in str(info.value)
        assert info.value.code == "content_part_not_supported"
    assert info.value.status_code == 400


def test_refusal_part_becomes_text():
    out = normalize_chat_content([{"type": "refusal", "refusal": "no"}])
    assert out == [{"type": "text", "text": "no"}]


def test_extract_multimodal_content_no_longer_skips_unknown_parts():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "x"}]},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]},
    ]
    with pytest.raises(ContentPartRejected, match="input_audio"):
        extract_multimodal_content(messages)


def test_content_part_model_keeps_unknown_fields():
    # Without extra="allow" a file payload vanished at parse time.
    msg = Message(
        role="user",
        content=[
            {"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}}
        ],
    )
    dumped = msg.content[0].model_dump(exclude_none=True)
    assert dumped["input_audio"] == {"data": "AA", "format": "wav"}


# ---------------------------------------------------------------------------
# Server rendering (OpenAI and Anthropic shapes), pre-generation
# ---------------------------------------------------------------------------


class _RecordingEngine:
    model_name = "test-model"
    is_mllm = False
    preserve_native_tool_format = False
    tokenizer = None

    def __init__(self):
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return GenerationOutput(
            text="ok",
            new_text="ok",
            finished=True,
            finish_reason="stop",
            prompt_tokens=4,
            completion_tokens=1,
        )

    async def stream_chat(self, messages, **kwargs):
        yield await self.chat(messages, **kwargs)


@pytest.fixture
def client_and_engine(monkeypatch):
    engine = _RecordingEngine()
    monkeypatch.setattr(server, "_engine", engine)
    monkeypatch.setattr(server, "_model_manager", None)
    monkeypatch.setattr(server, "_model_name", engine.model_name)
    monkeypatch.setattr(server, "_reasoning_parser", None)
    monkeypatch.setattr(server, "_default_thinking_token_budget", None)
    monkeypatch.setattr(server, "_enable_auto_tool_choice", False)
    monkeypatch.setattr(server, "_tool_call_parser", None)
    monkeypatch.setattr(server, "_tool_parser_instance", None)
    monkeypatch.setattr(server, "_api_key", None)
    client = TestClient(server.app, raise_server_exceptions=False)
    yield client, engine
    client.close()


@pytest.mark.parametrize("stream", [False, True])
def test_chat_completions_unknown_part_is_openai_400(client_and_engine, stream):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "stream": stream,
            "max_tokens": 4,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "listen"},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "AA", "format": "wav"},
                        },
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["error"]["code"] == "content_part_not_supported"
    assert body["error"]["type"] == "invalid_request_error"
    assert "input_audio" in body["error"]["message"]
    assert engine.calls == []


@pytest.mark.parametrize("stream", [False, True])
def test_messages_unknown_block_is_anthropic_400(client_and_engine, stream):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/messages",
        json={
            "model": "test-model",
            "max_tokens": 4,
            "stream": stream,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see"},
                        {"type": "search_result", "title": "x", "content": []},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert "search_result" in body["error"]["message"]
    assert engine.calls == []


@pytest.mark.parametrize("stream", [False, True])
def test_responses_unknown_part_is_openai_400(client_and_engine, stream):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/responses",
        json={
            "model": "test-model",
            "stream": stream,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "hi"},
                        {"type": "input_audio", "input_audio": {"data": "AA"}},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["error"]["code"] == "content_part_not_supported"
    assert "input_audio" in body["error"]["message"]
    assert engine.calls == []


def test_responses_input_image_on_text_route_is_media_400(client_and_engine):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/responses",
        json={
            "model": "test-model",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "what is it"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,iVBORw0KGgo=",
                        },
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 400, resp.text
    assert "media_not_supported" in resp.text
    assert engine.calls == []


# ---------------------------------------------------------------------------
# Responses conversion
# ---------------------------------------------------------------------------


def _responses_messages(input_items):
    request = ResponsesRequest(model="m", input=input_items)
    return server._responses_input_to_chat_messages(request)


def test_responses_text_content_stays_a_string():
    msgs = _responses_messages(
        [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "a"},
                    {"type": "input_text", "text": ""},
                    {"type": "input_text", "text": "b"},
                ],
            }
        ]
    )
    assert msgs == [{"role": "user", "content": "a\nb"}]


@pytest.mark.parametrize("typed", [True, False])
def test_responses_input_image_maps_to_image_url_part(typed):
    item = {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "what is it"},
            {"type": "input_image", "image_url": "https://example.com/a.png"},
        ],
    }
    if typed:
        item["type"] = "message"
    # An untyped EasyInputMessage used to be skipped whole.
    msgs = _responses_messages([item])
    assert msgs == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is it"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/a.png"},
                },
            ],
        }
    ]


def test_responses_input_image_by_file_id_is_rejected():
    with pytest.raises(ContentPartRejected, match="file_id"):
        _responses_messages(
            [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "file_id": "file-1"}],
                }
            ]
        )


def test_responses_input_image_reaches_mllm_engine_with_parts():
    class _Mllm(_RecordingEngine):
        is_mllm = True

    server._engine, saved = _Mllm(), server._engine
    try:
        request = ResponsesRequest(
            model=server._model_name or "m",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "what"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AA==",
                        },
                    ],
                }
            ],
        )
        _, _, messages, _ = server._prepare_responses_request(
            request, validate_remote_media=False
        )
    finally:
        server._engine = saved
    parts = messages[-1]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url"]


# ---------------------------------------------------------------------------
# Anthropic adapter
# ---------------------------------------------------------------------------


def _anthropic(messages, system=None):
    return anthropic_to_openai(
        AnthropicRequest(model="m", max_tokens=8, messages=messages, system=system)
    )


def test_anthropic_unknown_block_rejected():
    with pytest.raises(ContentPartRejected, match="server_tool_use"):
        _anthropic([{"role": "assistant", "content": [{"type": "server_tool_use"}]}])


def test_anthropic_unknown_system_block_rejected():
    with pytest.raises(ContentPartRejected, match="image"):
        _anthropic(
            [{"role": "user", "content": "hi"}],
            system=[{"type": "text", "text": "s"}, {"type": "image"}],
        )


def test_anthropic_thinking_history_is_accepted_and_not_replayed():
    result = _anthropic(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "s"},
                    {"type": "redacted_thinking", "data": "xx"},
                    {"type": "text", "text": "answer"},
                ],
            },
        ]
    )
    assert result.messages[-1].content == "answer"


def test_anthropic_tool_result_image_travels_in_a_following_user_message():
    result = _anthropic(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "read", "input": {}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "text", "text": "a picture"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "iVBORw0KGgo=",
                                },
                            },
                        ],
                    }
                ],
            },
        ]
    )
    roles = [m.role for m in result.messages]
    assert roles == ["assistant", "tool", "user"]
    assert result.messages[1].content == "a picture"
    parts = [p.model_dump(exclude_none=True) for p in result.messages[2].content]
    assert parts == [
        {"type": "text", "text": "[Image from tool result t1]"},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
        },
    ]


def test_anthropic_tool_result_unknown_item_rejected():
    with pytest.raises(ContentPartRejected, match="search_result"):
        _anthropic(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [{"type": "search_result", "title": "x"}],
                        }
                    ],
                }
            ]
        )


def test_anthropic_tool_reference_is_dropped_not_rejected():
    result = _anthropic(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "text", "text": "found"},
                            {"type": "tool_reference", "tool_name": "x"},
                        ],
                    }
                ],
            }
        ]
    )
    assert [(m.role, m.content) for m in result.messages] == [("tool", "found")]


def test_anthropic_non_text_document_in_tool_result_is_a_placeholder():
    result = _anthropic(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": "JVBERi0xLjQ=",
                                },
                            },
                            {"type": "document", "source": {"type": "url"}},
                        ],
                    }
                ],
            }
        ]
    )
    assert result.messages[-1].content == (
        "[document omitted: application/pdf not supported]\n"
        "[document omitted: source type url not supported]"
    )


def test_anthropic_top_level_pdf_document_still_rejected():
    with pytest.raises(ContentPartRejected, match="PDF support is pending"):
        _anthropic(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": "JVBERi0xLjQ=",
                            },
                        }
                    ],
                }
            ]
        )


def _tool_result_image_request(stream=False, top_level_image=False):
    image = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": "iVBORw0KGgo=",
        },
    }
    user = [
        {
            "type": "tool_result",
            "tool_use_id": "t1",
            "content": [{"type": "text", "text": "a picture"}, image],
        }
    ]
    if top_level_image:
        user.append(image)
    return {
        "model": "test-model",
        "max_tokens": 4,
        "stream": stream,
        "messages": [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "read", "input": {}}
                ],
            },
            {"role": "user", "content": user},
        ],
    }


@pytest.mark.parametrize("stream", [False, True])
def test_text_route_tool_result_image_is_a_placeholder(client_and_engine, stream):
    client, engine = client_and_engine
    resp = client.post("/v1/messages", json=_tool_result_image_request(stream))
    assert resp.status_code == 200, resp.text
    messages, kwargs = engine.calls[0]
    assert not kwargs.get("images")
    contents = [m["content"] for m in messages]
    assert "a picture\n[image omitted: this model route has no vision]" in contents[-1]
    assert not any("Image from tool result" in str(c) for c in contents)


def test_text_route_top_level_image_still_400(client_and_engine):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/messages", json=_tool_result_image_request(top_level_image=True)
    )
    assert resp.status_code == 400, resp.text
    assert "media_not_supported" in resp.text
    assert engine.calls == []


def test_vision_route_keeps_the_tool_result_image():
    from vllm_mlx.api.anthropic_models import AnthropicRequest as _Req

    class _Mllm(_RecordingEngine):
        is_mllm = True

    body = _tool_result_image_request()
    body.pop("stream")
    openai_request = anthropic_to_openai(_Req(**body))
    prepared = server._prepare_anthropic_invocation(
        _Mllm(), openai_request, effective_max_tokens=4
    )
    last = prepared.messages[-1]
    assert last["role"] == "user"
    assert [p["type"] for p in last["content"]] == ["text", "image_url"]
    assert "omitted" not in json.dumps(prepared.messages)


def test_anthropic_text_only_request_unchanged():
    result = _anthropic(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        system=[{"type": "text", "text": "sys"}],
    )
    assert [(m.role, m.content) for m in result.messages] == [
        ("system", "sys"),
        ("user", "hi"),
    ]
