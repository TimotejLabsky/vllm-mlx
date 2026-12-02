# SPDX-License-Identifier: Apache-2.0
"""Fork #189: text-like files become one deterministic ``<file>`` text part."""

import base64

import pytest
from fastapi.testclient import TestClient

import vllm_mlx.server as server
from vllm_mlx.api.anthropic_adapter import anthropic_to_openai
from vllm_mlx.api.anthropic_models import AnthropicRequest
from vllm_mlx.api.content_parts import (
    ContentPartRejected,
    base64_file_to_text,
    normalize_chat_messages,
    wrap_file_text,
)
from vllm_mlx.api.responses_models import ResponsesRequest
from vllm_mlx.api.utils import extract_multimodal_content
from vllm_mlx.engine.base import GenerationOutput

TEXT = 'def f():\n    return "ü"\n'
B64 = base64.b64encode(TEXT.encode()).decode()
WRAPPED = f'<file name="a.py">\n{TEXT}\n</file>'


def test_wire_format_is_pinned():
    # Changing these bytes changes every cached file prefix (#189).
    assert wrap_file_text("a.py", TEXT) == WRAPPED
    assert wrap_file_text('x"<y>&\nz', "t") == (
        '<file name="x&quot;&lt;y&gt;&amp; z">\nt\n</file>'
    )


@pytest.mark.parametrize(
    "data",
    [
        B64,
        f"data:text/x-python;base64,{B64}",
        f"data:application/octet-stream;base64,{B64}",
        "\n".join(B64[i : i + 8] for i in range(0, len(B64), 8)),
    ],
)
def test_base64_text_file_decodes_deterministically(data):
    assert base64_file_to_text("a.py", data) == WRAPPED
    assert base64_file_to_text("a.py", data) == base64_file_to_text("a.py", data)


def test_bom_is_dropped():
    raw = base64.b64encode("﻿hi".encode()).decode()
    assert base64_file_to_text("t", raw) == '<file name="t">\nhi\n</file>'


@pytest.mark.parametrize(
    "data,needle",
    [
        (base64.b64encode(b"%PDF-1.7\n...").decode(), "PDF support is pending"),
        ("data:application/pdf;base64," + B64, "PDF support is pending"),
        (base64.b64encode(b"\xff\xfe\x00bin").decode(), "UTF-8"),
        (base64.b64encode(b"a\x00b").decode(), "NUL"),
        ("data:image/png;base64," + B64, "image/png"),
    ],
)
def test_non_text_files_are_rejected(data, needle):
    with pytest.raises(ContentPartRejected) as info:
        base64_file_to_text("f", data)
    assert needle in str(info.value)
    assert info.value.status_code == 400


def test_invalid_base64_is_rejected():
    with pytest.raises(ContentPartRejected, match="not valid base64"):
        base64_file_to_text("f", "!!!not base64!!!")


def test_size_cap_is_413_and_env_configurable(monkeypatch):
    monkeypatch.setenv("VLLM_MLX_MAX_FILE_PART_BYTES", "8")
    with pytest.raises(ContentPartRejected) as info:
        base64_file_to_text("a.py", B64)
    assert info.value.status_code == 413
    assert info.value.code == "file_too_large"
    monkeypatch.setenv("VLLM_MLX_MAX_FILE_PART_BYTES", "0")  # 0 disables
    assert base64_file_to_text("a.py", B64) == WRAPPED


# ---------------------------------------------------------------------------
# OpenAI chat: file / input_file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "part",
    [
        {"type": "file", "file": {"filename": "a.py", "file_data": B64}},
        {"type": "input_file", "filename": "a.py", "file_data": B64},
    ],
)
def test_chat_file_part_becomes_text(part):
    messages = [{"role": "user", "content": [{"type": "text", "text": "Q"}, part]}]
    processed, images, _, _ = extract_multimodal_content(
        normalize_chat_messages(messages)
    )
    assert processed == [{"role": "user", "content": f"Q\n{WRAPPED}"}]
    assert images == []


@pytest.mark.parametrize(
    "payload,needle",
    [
        ({"file_id": "file-1"}, "file_id"),
        ({"file_url": "https://example.com/a.pdf"}, "file_url"),
        ({}, "no file_data"),
    ],
)
def test_chat_file_references_are_rejected(payload, needle):
    messages = [{"role": "user", "content": [{"type": "file", "file": payload}]}]
    with pytest.raises(ContentPartRejected, match=needle):
        normalize_chat_messages(messages)


class _RecordingEngine:
    model_name = "test-model"
    is_mllm = False
    preserve_native_tool_format = False
    tokenizer = None

    def __init__(self):
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append(messages)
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


def test_chat_route_sends_the_wrapped_file_to_the_engine(client_and_engine):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "max_tokens": 4,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Q"},
                        {
                            "type": "file",
                            "file": {"filename": "a.py", "file_data": B64},
                        },
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    assert engine.calls[0][-1]["content"] == f"Q\n{WRAPPED}"


def test_chat_route_pdf_is_openai_400(client_and_engine):
    client, engine = client_and_engine
    pdf = base64.b64encode(b"%PDF-1.4 ...").decode()
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "file",
                            "file": {
                                "filename": "r.pdf",
                                "file_data": f"data:application/pdf;base64,{pdf}",
                            },
                        }
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "file_type_not_supported"
    assert "PDF support is pending" in resp.json()["error"]["message"]
    assert engine.calls == []


def test_messages_route_text_document_reaches_the_engine(client_and_engine):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/messages",
        json={
            "model": "test-model",
            "max_tokens": 4,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "title": "a.py",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": TEXT,
                            },
                        },
                        {"type": "text", "text": "Q"},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    assert engine.calls[0][-1]["content"] == f"{WRAPPED}\nQ"


def test_messages_route_pdf_document_is_anthropic_400(client_and_engine):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/messages",
        json={
            "model": "test-model",
            "max_tokens": 4,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": B64,
                            },
                        }
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["type"] == "error"
    assert "PDF support is pending" in body["error"]["message"]
    assert engine.calls == []


# ---------------------------------------------------------------------------
# Anthropic adapter / Responses conversion
# ---------------------------------------------------------------------------


def _anthropic(content):
    return anthropic_to_openai(
        AnthropicRequest(
            model="m", max_tokens=8, messages=[{"role": "user", "content": content}]
        )
    )


def test_anthropic_base64_text_document():
    result = _anthropic(
        [
            {
                "type": "document",
                "title": "a.py",
                "source": {"type": "base64", "media_type": "text/plain", "data": B64},
            }
        ]
    )
    assert result.messages[-1].content == WRAPPED


@pytest.mark.parametrize("src_type", ["url", "file", "content"])
def test_anthropic_non_inline_document_sources_are_rejected(src_type):
    with pytest.raises(ContentPartRejected, match="PDF support is pending"):
        _anthropic([{"type": "document", "source": {"type": src_type}}])


def test_anthropic_document_inside_tool_result():
    result = _anthropic(
        [
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [
                    {
                        "type": "document",
                        "title": "a.py",
                        "source": {"type": "text", "data": TEXT},
                    }
                ],
            }
        ]
    )
    assert result.messages[-1].role == "tool"
    assert result.messages[-1].content == WRAPPED


def test_responses_input_file_becomes_text():
    request = ResponsesRequest(
        model="m",
        input=[
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Q"},
                    {"type": "input_file", "filename": "a.py", "file_data": B64},
                ],
            }
        ],
    )
    msgs = server._responses_input_to_chat_messages(request)
    assert msgs == [{"role": "user", "content": f"Q\n{WRAPPED}"}]


def test_responses_input_file_by_id_is_rejected():
    request = ResponsesRequest(
        model="m",
        input=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_file", "file_id": "file-1"}],
            }
        ],
    )
    with pytest.raises(ContentPartRejected, match="file_id"):
        server._responses_input_to_chat_messages(request)
