# SPDX-License-Identifier: Apache-2.0
"""Content-part policy for every API surface (fork patch #188).

A content part the server cannot carry to the model is a 400 that names its
type. Before #188, ``extract_multimodal_content``, the Responses converter and
the Anthropic adapter each skipped unknown parts, so the request answered 200
about content the model never saw.
"""

from __future__ import annotations

from typing import Any

# Part types the OpenAI chat path carries to the model (text, or media handled
# by extract_multimodal_content / the MLLM path / the #65 text-only guard).
CHAT_PART_TYPES = frozenset(
    {"text", "image_url", "image", "video", "video_url", "audio", "audio_url"}
)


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


def _as_dict(item: Any) -> Any:
    if hasattr(item, "model_dump"):
        return item.model_dump(exclude_none=True)
    return item


def normalize_chat_content(content: Any) -> Any:
    """One message's ``content`` on the OpenAI chat path.

    Returns ``content`` unchanged (the same object) unless a part needs
    rewriting (an assistant ``refusal`` becomes text). Raises
    :class:`ContentPartRejected` on any unsupported part type.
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
        else:
            raise unsupported_part(
                part_type, "chat completions", CHAT_PART_TYPES | {"refusal"}
            )
        if out is None:
            out = list(content)
        out[index] = replacement
    return content if out is None else out


def normalize_chat_messages(messages):
    """Apply :func:`normalize_chat_content` to every message.

    Messages that need no rewrite are returned as the same objects, so the
    common request stays byte-identical to before #188.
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
