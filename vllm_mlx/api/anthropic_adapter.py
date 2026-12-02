# SPDX-License-Identifier: Apache-2.0
"""
Adapter for converting between Anthropic Messages API and OpenAI Chat Completions API.

Handles translation of:
- Requests: Anthropic → OpenAI format
- Responses: OpenAI → Anthropic format
- Messages: Content blocks, tool calls, tool results
"""

import json
import logging
import re
import uuid

from .anthropic_models import (
    AnthropicMessage,
    AnthropicRequest,
    AnthropicResponse,
    AnthropicResponseContentBlock,
    AnthropicToolDef,
    AnthropicUsage,
)
from .content_parts import (
    ContentPartRejected,
    PDF_PENDING,
    base64_file_to_text,
    text_file_to_text,
    unsupported_part,
)
from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Message,
    ToolDefinition,
)
from .prompt_canonicalize import canonicalize_system_prompt

# Fork #188: block types each position accepts. Anything else is a 400 that
# names the type -- the adapter used to skip it and answer 200 without it.
_MESSAGE_BLOCK_TYPES = frozenset(
    {
        "text",
        "image",
        "document",
        "tool_use",
        "tool_result",
        "thinking",
        "redacted_thinking",
    }
)
_TOOL_RESULT_BLOCK_TYPES = frozenset({"text", "image", "document"})
_SYSTEM_BLOCK_TYPES = frozenset({"text"})

logger = logging.getLogger(__name__)

# Fork #188: tool_result media must never end a session. These strings are
# part of the prompt on every later turn: keep them byte-stable (cache keys).
TOOL_RESULT_IMAGE_PLACEHOLDER = "[image omitted: this model route has no vision]"
_TOOL_RESULT_IMAGE_LABEL = "[Image from tool result {}]"
_TOOL_RESULT_IMAGE_LABEL_RE = re.compile(r"\[Image from tool result ([^\]]*)\]")


def _document_placeholder(source: dict | None) -> str:
    source = source or {}
    src_type = source.get("type")
    if src_type == "base64":
        kind = source.get("media_type") or "application/octet-stream"
    else:
        kind = source.get("media_type") or f"source type {src_type}"
    return f"[document omitted: {kind} not supported]"


def _merge_system_messages(messages: list[Message]) -> list[Message]:
    """Collapse all system messages into one at index 0.

    Claude Code can send a top-level ``system`` field plus additional
    ``role="system"`` items inside ``messages``. Qwen, Llama, and Gemma
    templates require at most one leading system message and otherwise raise
    ``System message must be at the beginning.``
    """

    def _to_text(value) -> str:
        if isinstance(value, str):
            return value
        if hasattr(value, "model_dump"):
            value = value.model_dump(exclude_none=True)
        if isinstance(value, dict):
            return value.get("text") or ""
        if isinstance(value, list):
            return "\n".join(_to_text(item) for item in value)
        return ""

    if not any(message.role == "system" for message in messages):
        return messages

    system_texts = [
        text
        for text in (
            _to_text(message.content)
            for message in messages
            if message.role == "system"
        )
        if text
    ]
    non_system = [message for message in messages if message.role != "system"]

    # Preserve an explicit system message even if canonicalization emptied it.
    return [Message(role="system", content="\n\n".join(system_texts)), *non_system]


def anthropic_to_openai(request: AnthropicRequest) -> ChatCompletionRequest:
    """
    Convert an Anthropic Messages API request to OpenAI Chat Completions format.

    Handles:
    - system field → system message
    - Content blocks → OpenAI message format
    - tool_use/tool_result → OpenAI tool_calls/tool messages
    - Anthropic tools → OpenAI tools

    Args:
        request: Anthropic Messages API request

    Returns:
        OpenAI ChatCompletionRequest
    """
    messages = []

    # Convert system to system message
    if request.system:
        if isinstance(request.system, str):
            system_text = request.system
        elif isinstance(request.system, list):
            # System can be a list of content blocks
            parts = []
            for block in request.system:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    parts.append(block)
                else:
                    raise unsupported_part(
                        block.get("type") if isinstance(block, dict) else None,
                        "/v1/messages system",
                        _SYSTEM_BLOCK_TYPES,
                    )
            system_text = "\n".join(parts)
        else:
            system_text = str(request.system)
        # Strip per-request billing/tracking headers injected by some
        # clients (e.g. Claude Code).  These contain a per-request hash
        # that prevents prefix-cache reuse across turn boundaries.
        #
        # Use the shared canonicalizer rather than an inline pattern. The
        # local one was unanchored, so it deleted the header text wherever
        # it appeared -- including mid-sentence in a user's own prompt --
        # and this pass runs before canonicalize_system_messages(), which
        # cannot restore what was already removed.
        system_text = canonicalize_system_prompt(system_text) or ""
        messages.append(Message(role="system", content=system_text))

    # Convert each message
    for msg in request.messages:
        converted = _convert_message(msg)
        messages.extend(converted)

    # Claude Code may inject system-role items after the initial user turn,
    # notably around agent metadata and compacted conversation continuations.
    # Normalize them before model chat templates enforce system-at-index-zero.
    messages = _merge_system_messages(messages)

    # Convert tools
    tools = None
    if request.tools:
        tools = [_convert_tool(t) for t in request.tools]

    # Convert tool_choice
    tool_choice = None
    if request.tool_choice:
        tool_choice = _convert_tool_choice(request.tool_choice)

    enable_thinking, thinking_budget = _convert_thinking(request.thinking)

    return ChatCompletionRequest(
        model=request.model,
        messages=messages,
        enable_thinking=enable_thinking,
        thinking_token_budget=thinking_budget,
        max_tokens=request.max_tokens,
        temperature=request.temperature if request.temperature is not None else 0.7,
        top_p=request.top_p if request.top_p is not None else 0.9,
        stream=request.stream,
        stop=request.stop_sequences,
        tools=tools,
        tool_choice=tool_choice,
        # Forward response_format as-is; ChatCompletionRequest coerces raw
        # dicts into the strict ResponseFormat model via pydantic.
        response_format=request.response_format,
        chat_template_kwargs=request.chat_template_kwargs,
    )


def _convert_thinking(thinking: dict | None) -> tuple[bool | None, int | None]:
    """Map Anthropic ``thinking`` onto ``(enable_thinking, thinking_token_budget)``.

    ``disabled`` turns thinking off and ``enabled`` on, with ``budget_tokens`` as
    the request's budget (the server only lets it tighten a route default,
    fork #120). ``adaptive``, unknown types and a missing field leave the route
    default untouched. The field was previously dropped, so ``disabled`` did
    nothing on thinking routes.
    """
    if not isinstance(thinking, dict):
        return None, None
    kind = thinking.get("type")
    if kind == "disabled":
        return False, None
    if kind == "enabled":
        budget = thinking.get("budget_tokens")
        if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0:
            return True, budget
        return True, None
    return None, None


def openai_to_anthropic(
    response: ChatCompletionResponse,
    model: str,
) -> AnthropicResponse:
    """
    Convert an OpenAI Chat Completions response to Anthropic Messages API format.

    Args:
        response: OpenAI ChatCompletionResponse
        model: Model name for the response

    Returns:
        Anthropic Messages API response
    """
    content = []
    choice = response.choices[0] if response.choices else None

    if choice:
        # Add text content
        if choice.message.content:
            content.append(
                AnthropicResponseContentBlock(
                    type="text",
                    text=choice.message.content,
                )
            )

        # Add tool use blocks
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                try:
                    tool_input = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, AttributeError):
                    tool_input = {}

                content.append(
                    AnthropicResponseContentBlock(
                        type="tool_use",
                        id=tc.id,
                        name=tc.function.name,
                        input=tool_input,
                    )
                )

        stop_reason = _convert_stop_reason(choice.finish_reason)
    else:
        stop_reason = "end_turn"

    # If no content blocks, add empty text
    if not content:
        content.append(AnthropicResponseContentBlock(type="text", text=""))

    return AnthropicResponse(
        model=model,
        content=content,
        stop_reason=stop_reason,
        usage=AnthropicUsage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        ),
    )


def _image_block_to_part(source: dict | None) -> dict:
    """Anthropic image ``source`` -> OpenAI ``image_url`` part (upstream #776)."""
    source = source or {}
    src_type = source.get("type")
    if src_type == "base64":
        media_type = source.get("media_type") or "image/png"
        data = source.get("data") or ""
        if not data:
            # A data URI with an empty payload is worse than an error: the
            # request would look well-formed and the model would answer
            # about nothing.
            raise ValueError("image block carries no data")
        url = f"data:{media_type};base64,{data}"
    elif src_type == "url":
        url = source.get("url") or ""
    else:
        # Refuse rather than drop: an unknown source type that silently
        # vanishes is the exact failure this branch exists to end.
        raise ValueError(
            f"unsupported image source type {src_type!r}; expected 'base64' or 'url'"
        )
    if not url:
        raise ValueError("image block carries no data")
    return {"type": "image_url", "image_url": {"url": url}}


def _document_block_to_text(source: dict | None, title: str | None) -> str:
    """Fork #189: a text document block -> the deterministic ``<file>`` text."""
    source = source or {}
    name = title or "document"
    src_type = source.get("type")
    if src_type == "text":
        data = source.get("data")
        if not isinstance(data, str):
            raise ContentPartRejected(
                f"document {name!r} carries no text data", code="invalid_file_part"
            )
        return text_file_to_text(name, data)
    if src_type == "base64":
        return base64_file_to_text(
            name, source.get("data") or "", source.get("media_type") or ""
        )
    raise ContentPartRejected(
        f"document source type {src_type!r} is not supported; send the text "
        f"inline (source type 'text', or 'base64' with a text media type). "
        f"{PDF_PENDING}.",
        part_type="document",
        code="file_type_not_supported",
    )


def _tool_result_image_ids(msg: Message) -> list[str] | None:
    """Tool ids, one per image, if ``msg`` is the adapter's tool-result image
    message (label + images, repeated); ``None`` for any other message."""
    if msg.role != "user" or not isinstance(msg.content, list) or not msg.content:
        return None
    ids: list[str] = []
    current = None
    for part in msg.content:
        if hasattr(part, "model_dump"):
            part = part.model_dump(exclude_none=True)
        if not isinstance(part, dict):
            return None
        if part.get("type") == "text":
            match = _TOOL_RESULT_IMAGE_LABEL_RE.fullmatch(part.get("text") or "")
            if match is None:
                return None
            current = match.group(1)
        elif part.get("type") == "image_url" and current is not None:
            ids.append(current)
        else:
            return None
    return ids or None


def omit_tool_result_images(messages: list[Message]) -> list[Message]:
    """Fork #188, text-only routes: tool-result images become a placeholder.

    The adapter carries a tool_result image in a user message after the tool
    messages (vision routes see it). A text route would answer that with the
    #65 400 on every later turn of the session, so instead the image message
    is dropped and each of its images appends
    :data:`TOOL_RESULT_IMAGE_PLACEHOLDER` to its tool message. Top-level user
    images are untouched (they keep the #65 400).
    """
    out: list[Message] = []
    changed = False
    for msg in messages:
        ids = _tool_result_image_ids(msg)
        if ids is None:
            out.append(msg)
            continue
        changed = True
        for tool_id in ids:
            for index in range(len(out) - 1, -1, -1):
                prior = out[index]
                if prior.role == "tool" and (prior.tool_call_id or "") == tool_id:
                    text = prior.content if isinstance(prior.content, str) else ""
                    text = f"{text}\n" if text else ""
                    out[index] = prior.model_copy(
                        update={"content": text + TOOL_RESULT_IMAGE_PLACEHOLDER}
                    )
                    break
    return out if changed else messages


def _convert_message(msg: AnthropicMessage) -> list[Message]:
    """
    Convert an Anthropic message to one or more OpenAI messages.

    Anthropic tool_result blocks (sent as user messages) need to be
    split into separate OpenAI tool messages.

    Args:
        msg: Anthropic message

    Returns:
        List of OpenAI messages
    """
    # Simple string content
    if isinstance(msg.content, str):
        return [Message(role=msg.role, content=msg.content)]

    # Content is a list of blocks
    messages = []
    text_parts = []
    tool_calls_for_assistant = []
    tool_results = []
    # Fork #188: images found inside tool_result.content, carried to the model
    # as a user message right after the tool messages (see below).
    tool_result_images: list[dict] = []
    # Ordered multimodal parts, built in parallel with text_parts. Only used when
    # the message actually carries media, so the text-only path is byte-identical
    # to before -- important because that path is the hot one.
    content_parts: list[dict] = []
    has_media = False

    for block in msg.content:
        if block.type not in _MESSAGE_BLOCK_TYPES:
            raise unsupported_part(block.type, "/v1/messages", _MESSAGE_BLOCK_TYPES)

        if block.type == "text":
            if not block.text:
                continue  # Empty text blocks are skipped (upstream #646).
            text_parts.append(block.text)
            content_parts.append({"type": "text", "text": block.text})

        elif block.type == "document":
            text = _document_block_to_text(block.source, block.title)
            text_parts.append(text)
            content_parts.append({"type": "text", "text": text})

        elif block.type in ("thinking", "redacted_thinking"):
            # Earlier turns' reasoning in history: deliberately not replayed
            # (chat templates drop prior reasoning too). Not a silent loss.
            continue

        elif block.type == "image":
            # Anthropic image block -> OpenAI image_url part.
            #
            # Without this branch the block was parsed (AnthropicContentBlock
            # carries `source`) and then silently DROPPED, so a vision request
            # returned HTTP 200 with a confident text-only answer -- the model
            # never saw the picture. vLLM's own Anthropic surface converts
            # image blocks, so this was also a parity gap.
            content_parts.append(_image_block_to_part(block.source))
            has_media = True

        elif block.type == "tool_use":
            # Assistant message with tool calls
            tool_input = block.input or {}
            tool_calls_for_assistant.append(
                {
                    "id": block.id or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": block.name or "",
                        "arguments": json.dumps(tool_input),
                    },
                }
            )

        elif block.type == "tool_result":
            # Tool result → OpenAI tool message
            result_content = block.content
            if isinstance(result_content, list):
                # Extract text from content blocks
                parts = []
                images_here: list[dict] = []
                for item in result_content:
                    item_type = item.get("type") if isinstance(item, dict) else None
                    if item_type == "text":
                        parts.append(item.get("text", ""))
                    elif isinstance(item, str):
                        parts.append(item)
                    elif item_type == "document":
                        try:
                            parts.append(
                                _document_block_to_text(
                                    item.get("source"), item.get("title")
                                )
                            )
                        except ContentPartRejected as exc:
                            if exc.code != "file_type_not_supported":
                                raise
                            # A non-text file (e.g. a PDF a tool read) would
                            # 400 every later turn of the session: placeholder.
                            parts.append(_document_placeholder(item.get("source")))
                    elif item_type == "tool_reference":
                        # Claude Code tool-search marker, no content for the
                        # model; dropped as before #188.
                        logger.debug("dropping tool_reference in tool_result")
                    elif item_type == "image":
                        # Fork #188: was dropped. A tool message is text-only
                        # in the chat templates, so the image travels in a user
                        # message right after the tool messages instead.
                        images_here.append(_image_block_to_part(item.get("source")))
                    else:
                        raise unsupported_part(
                            item_type,
                            "/v1/messages tool_result content",
                            _TOOL_RESULT_BLOCK_TYPES,
                        )
                if images_here:
                    label = _TOOL_RESULT_IMAGE_LABEL.format(block.tool_use_id or "")
                    tool_result_images.append({"type": "text", "text": label})
                    tool_result_images.extend(images_here)
                result_content = "\n".join(parts)
            elif result_content is None:
                result_content = ""

            tool_results.append(
                Message(
                    role="tool",
                    content=str(result_content),
                    tool_call_id=block.tool_use_id or "",
                )
            )

    # Build the messages
    if msg.role == "assistant":
        combined_text = "\n".join(text_parts) if text_parts else None
        if tool_calls_for_assistant:
            # An assistant turn can carry an image alongside a tool call; the
            # media extraction downstream is role-agnostic, so preserve the
            # full part list rather than flattening to text and dropping it.
            messages.append(
                Message(
                    role="assistant",
                    content=content_parts if has_media else (combined_text or ""),
                    tool_calls=tool_calls_for_assistant,
                )
            )
        elif has_media:
            messages.append(Message(role="assistant", content=content_parts))
        elif combined_text is not None:
            messages.append(Message(role="assistant", content=combined_text))
        else:
            messages.append(Message(role="assistant", content=""))
    elif msg.role == "user":
        # User messages: collect text parts, then add tool results separately
        if has_media:
            # Preserve the author's text/image interleaving: for document work the
            # order of "here is the page" vs "now answer this" changes the task.
            messages.append(Message(role="user", content=content_parts))
        elif text_parts:
            combined_text = "\n".join(text_parts)
            messages.append(Message(role="user", content=combined_text))

        # Tool results become separate tool messages
        messages.extend(tool_results)
        if tool_result_images:
            messages.append(Message(role="user", content=tool_result_images))

        # If no text, no media and no tool results, add empty user message.
        # has_media matters: an image-only message has no text_parts, and without
        # this guard it emitted the image AND a stray empty user message.
        if not text_parts and not tool_results and not has_media:
            messages.append(Message(role="user", content=""))
    else:
        # Other roles
        if has_media:
            messages.append(Message(role=msg.role, content=content_parts))
        else:
            combined_text = "\n".join(text_parts) if text_parts else ""
            messages.append(Message(role=msg.role, content=combined_text))

    return messages


def _convert_tool(tool: AnthropicToolDef) -> ToolDefinition:
    """
    Convert an Anthropic tool definition to OpenAI format.

    Anthropic: {"name": "...", "description": "...", "input_schema": {...}}
    OpenAI: {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    return ToolDefinition(
        type="function",
        function={
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema or {"type": "object", "properties": {}},
        },
    )


def _convert_tool_choice(tool_choice: dict) -> str | dict | None:
    """
    Convert Anthropic tool_choice to OpenAI format.

    Anthropic: {"type": "auto"} | {"type": "any"} | {"type": "tool", "name": "..."}
    OpenAI: "auto" | "none" | "required" | {"type": "function", "function": {"name": "..."}}
    """
    choice_type = tool_choice.get("type", "auto")

    if choice_type == "auto":
        return "auto"
    elif choice_type == "any":
        return "required"
    elif choice_type == "tool":
        return {
            "type": "function",
            "function": {"name": tool_choice.get("name", "")},
        }
    elif choice_type == "none":
        return "none"

    return "auto"


def _convert_stop_reason(openai_reason: str | None) -> str:
    """
    Convert OpenAI finish_reason to Anthropic stop_reason.

    OpenAI: "stop" | "tool_calls" | "length" | "content_filter"
    Anthropic: "end_turn" | "tool_use" | "max_tokens" | "stop_sequence"
    """
    if openai_reason is None:
        return "end_turn"

    mapping = {
        "stop": "end_turn",
        "tool_calls": "tool_use",
        "length": "max_tokens",
        "content_filter": "end_turn",
    }
    return mapping.get(openai_reason, "end_turn")
