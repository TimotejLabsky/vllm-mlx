# SPDX-License-Identifier: Apache-2.0
"""Content-part policy for every API surface (fork patches #188 and #189).

#188: a content part the server cannot carry to the model is a 400 that names
its type. Before it, ``extract_multimodal_content``, the Responses converter
and the Anthropic adapter each skipped unknown parts, so the request answered
200 about content the model never saw.

#189: text-like files become one text part, deterministically:

    <file name="NAME">
    TEXT
    </file>

Same file bytes give the same part bytes, so the same tokens, so the normal
prefix/system-KV hits. Non-text files (PDF, binary), ``file_id`` references
and URLs are a 400; PDF support is pending a dependency decision (issue #159).
"""

from __future__ import annotations

import base64
import binascii
import os
from typing import Any

# Part types the OpenAI chat path carries to the model (text, or media handled
# by extract_multimodal_content / the MLLM path / the #65 text-only guard).
CHAT_PART_TYPES = frozenset(
    {"text", "image_url", "image", "video", "video_url", "audio", "audio_url"}
)
# File part shapes converted to text by #189: OpenAI chat ``file`` (payload
# under ``file``) and Responses-style ``input_file`` (payload at top level).
FILE_PART_TYPES = frozenset({"file", "input_file"})

DEFAULT_MAX_FILE_BYTES = 1024 * 1024
_MAX_FILE_BYTES_ENV = "VLLM_MLX_MAX_FILE_PART_BYTES"

PDF_PENDING = "PDF support is pending (issue #159)"

# Declared media types that are text even though they are not ``text/*``.
_TEXT_APPLICATION_TYPES = frozenset(
    {
        "application/json",
        "application/jsonl",
        "application/x-ndjson",
        "application/xml",
        "application/yaml",
        "application/x-yaml",
        "application/toml",
        "application/javascript",
        "application/x-javascript",
        "application/typescript",
        "application/x-sh",
        "application/x-python",
        "application/sql",
        "application/csv",
        "application/markdown",
    }
)
# Declared types we cannot vouch for either way: decide from the bytes.
_UNKNOWN_MEDIA_TYPES = frozenset({"", "application/octet-stream"})


class ContentPartRejected(Exception):
    """A content part the server will not silently drop.

    Deliberately NOT a ``ValueError``: the server's exception handler renders
    it per surface (OpenAI ``{"error": {...}}`` or Anthropic
    ``{"type": "error", ...}``), and generic ``ValueError`` catches on the way
    must not flatten it first.
    """

    status_code = 400
    code = "content_part_not_supported"

    def __init__(
        self,
        message: str,
        *,
        part_type: str | None = None,
        code: str | None = None,
        status_code: int | None = None,
        param: str | None = None,
    ):
        super().__init__(message)
        self.part_type = part_type
        self.param = param
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code

    def openai_body(self) -> dict:
        return {
            "error": {
                "message": str(self),
                "type": "invalid_request_error",
                "param": self.param,
                "code": self.code,
            }
        }

    def anthropic_body(self) -> dict:
        kind = "request_too_large" if self.status_code == 413 else None
        return {
            "type": "error",
            "error": {
                "type": kind or "invalid_request_error",
                "message": str(self),
            },
        }


def unsupported_part(part_type: object, surface: str, supported) -> Exception:
    """The #188 rejection for one unknown/unsupported part type."""
    shown = part_type if part_type else "(missing)"
    return ContentPartRejected(
        f"content part type {shown!r} is not supported on {surface}; "
        f"supported types: {', '.join(sorted(supported))}",
        part_type=str(part_type or ""),
    )


def max_file_bytes() -> int:
    """``VLLM_MLX_MAX_FILE_PART_BYTES`` (decoded bytes per file; 0 disables)."""
    try:
        return int(os.environ.get(_MAX_FILE_BYTES_ENV, "") or DEFAULT_MAX_FILE_BYTES)
    except ValueError:
        return DEFAULT_MAX_FILE_BYTES


def _too_large(name: str, size: int, cap: int) -> ContentPartRejected:
    return ContentPartRejected(
        f"file {name!r} is {size} bytes; the limit is {cap} bytes "
        f"({_MAX_FILE_BYTES_ENV})",
        code="file_too_large",
        status_code=413,
    )


def _check_size(name: str, size: int) -> None:
    cap = max_file_bytes()
    if cap > 0 and size > cap:
        raise _too_large(name, size, cap)


def _is_text_media_type(media_type: str) -> bool:
    return (
        media_type.startswith("text/")
        or media_type in _TEXT_APPLICATION_TYPES
        or media_type.endswith("+json")
        or media_type.endswith("+xml")
    )


def _reject_non_text(name: str, what: str) -> ContentPartRejected:
    return ContentPartRejected(
        f"file {name!r} is {what}; only UTF-8 text files are supported. "
        f"{PDF_PENDING}.",
        part_type="file",
        code="file_type_not_supported",
    )


def _check_media_type(name: str, media_type: str) -> None:
    media_type = media_type.lower()
    if media_type in _UNKNOWN_MEDIA_TYPES or _is_text_media_type(media_type):
        return
    raise _reject_non_text(name, f"{media_type!r}")


def _decode_text(name: str, raw: bytes) -> str:
    if raw.startswith(b"%PDF-"):
        raise _reject_non_text(name, "a PDF")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _reject_non_text(name, "not valid UTF-8 (binary?)") from None
    if "\x00" in text:
        raise _reject_non_text(name, "binary (contains NUL bytes)")
    # A leading BOM is an encoding artefact, not content.
    return text[1:] if text.startswith("﻿") else text


def _escape_name(name: str) -> str:
    return (
        name.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def wrap_file_text(name: str, text: str) -> str:
    """The #189 wire format. Changing it changes every cached file prefix."""
    return f'<file name="{_escape_name(name)}">\n{text}\n</file>'


def text_file_to_text(name: str, text: str) -> str:
    """A file already given as text (Anthropic ``source.type: text``)."""
    _check_size(name, len(text.encode("utf-8")))
    if "\x00" in text:
        raise _reject_non_text(name, "binary (contains NUL bytes)")
    return wrap_file_text(name, text)


def base64_file_to_text(name: str, data: str, media_type: str = "") -> str:
    """A base64 file (bare base64 or a ``data:`` URL) → wrapped text."""
    if not isinstance(data, str) or not data:
        raise ContentPartRejected(
            f"file {name!r} carries no data", code="invalid_file_part"
        )
    if data.startswith("data:"):
        header, sep, payload = data.partition(",")
        if not sep or ";base64" not in header:
            raise ContentPartRejected(
                f"file {name!r}: file_data must be base64 or a base64 data: URL",
                code="invalid_file_part",
            )
        media_type = header[len("data:") :].split(";", 1)[0] or media_type
        data = payload
    _check_media_type(name, media_type or "")
    data = "".join(data.split())  # line-wrapped base64 is common
    # Refuse an oversized payload before decoding it.
    _check_size(name, (len(data) * 3) // 4 - data[-2:].count("="))
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ContentPartRejected(
            f"file {name!r}: file_data is not valid base64",
            code="invalid_file_part",
        ) from None
    _check_size(name, len(raw))
    return wrap_file_text(name, _decode_text(name, raw))


def openai_file_part_to_text(part: dict) -> str:
    """OpenAI chat ``file`` / Responses ``input_file`` part → wrapped text."""
    part_type = part.get("type", "")
    payload = part.get("file") if part_type == "file" else None
    if not isinstance(payload, dict):
        payload = part
    name = payload.get("filename") or "file"
    if payload.get("file_data"):
        return base64_file_to_text(name, payload["file_data"])
    if payload.get("file_id"):
        raise ContentPartRejected(
            f"{part_type} part references file_id {payload['file_id']!r}; this "
            "server has no Files API. Send the content inline as file_data "
            f"(base64). {PDF_PENDING}.",
            part_type=part_type,
            code="file_type_not_supported",
        )
    if payload.get("file_url"):
        raise ContentPartRejected(
            f"{part_type} part with file_url is not supported; send the content "
            f"inline as file_data (base64). {PDF_PENDING}.",
            part_type=part_type,
            code="file_type_not_supported",
        )
    raise ContentPartRejected(
        f"{part_type} part carries no file_data", code="invalid_file_part"
    )


def _as_dict(item: Any) -> Any:
    if hasattr(item, "model_dump"):
        return item.model_dump(exclude_none=True)
    return item


def normalize_chat_content(content: Any) -> Any:
    """One message's ``content`` on the OpenAI chat path.

    Returns ``content`` unchanged (the same object) unless it holds a file
    part; file parts become text parts in place. Raises
    :class:`ContentPartRejected` on any other unsupported part type.
    """
    if not isinstance(content, list):
        return content
    out = None
    for index, item in enumerate(content):
        part = _as_dict(item)
        part_type = part.get("type", "") if isinstance(part, dict) else ""
        if part_type in CHAT_PART_TYPES:
            continue
        if part_type == "refusal":
            # An assistant refusal in history is text the model wrote.
            replacement = {"type": "text", "text": part.get("refusal", "") or ""}
        elif part_type in FILE_PART_TYPES:
            replacement = {"type": "text", "text": openai_file_part_to_text(part)}
        else:
            raise unsupported_part(
                part_type,
                "chat completions",
                CHAT_PART_TYPES | FILE_PART_TYPES | {"refusal"},
            )
        if out is None:
            out = list(content)
        out[index] = replacement
    return content if out is None else out


def normalize_chat_messages(messages):
    """Apply :func:`normalize_chat_content` to every message.

    Messages without file parts are returned as the same objects, so the
    common request stays byte-identical to before #188/#189.
    """
    result = None
    for index, msg in enumerate(messages or ()):
        if isinstance(msg, dict):
            content = msg.get("content")
        else:
            content = getattr(msg, "content", None)
        new_content = normalize_chat_content(content)
        if new_content is content:
            continue
        if result is None:
            result = list(messages)
        if isinstance(msg, dict):
            result[index] = {**msg, "content": new_content}
        else:
            result[index] = msg.model_copy(update={"content": new_content})
    return messages if result is None else result
