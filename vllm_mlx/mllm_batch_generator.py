# SPDX-License-Identifier: Apache-2.0
"""
MLLM Batch Generator for multimodal continuous batching.

This module implements continuous batching for Multimodal Language Models (MLLMs)
like Qwen3-VL, following the same architecture as LLM continuous batching but
adapted for vision models.

Key insight: VLM models have a `model.language_model` which is a standard LLM.
After the initial forward pass with vision encoding, text generation uses only
the language model - which CAN be batched using the same BatchKVCache pattern.

Architecture:
1. Vision inputs are processed per-request (not batched)
2. Initial VLM forward pass extracts cross-attention states / encoder outputs
3. Language model generation is batched using BatchKVCache (like LLM batching)
"""

import inspect
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .cache_state_compat import from_legacy_state, legacy_meta_state, legacy_state
from .memory_cache import (
    MemoryAwarePrefixCache,
    MemoryCacheConfig,
    is_text_only_prefix_cache_request,
)
from .memory_pressure import PressureManager
from .mllm_media_key import media_prefix_key
from .multimodal_processor import MultimodalProcessor
from .mllm_specprefill import (
    SpecPrefillOutcome,
    SpecPrefillRequestConfig,
    capability_reason,
    model_identity,
    request_eligibility_reason,
    run_media_specprefill,
)
from .vision_embedding_cache import VisionEmbeddingCache

logger = logging.getLogger(__name__)


def _processors_can_retire(processors: Optional[List[Callable]]) -> bool:
    """True when any processor advertises a retire-to-content transition."""
    if os.getenv("VLLM_MLX_ENABLE_THINKING_RETIREMENT_RESUME") != "1":
        return False
    return bool(processors) and any(
        isinstance(getattr(p, "is_retired", None), bool) for p in processors
    )


def _mark_mtp_attempts_on_primary_responses(
    responses: List["MLLMBatchResponse"],
    attempted_drafts_by_uid: Dict[int, int],
) -> None:
    """Mark only responses from steps that actually attempted MTP drafts."""
    for response in responses:
        draft_count = attempted_drafts_by_uid.pop(response.uid, 0)
        if draft_count <= 0 or response.finish_reason is not None:
            continue
        response.mtp_attempted = True
        response.mtp_attempted_count = draft_count
    attempted_drafts_by_uid.clear()


def _drop_retired_processors(
    processors: Optional[List[Callable]],
) -> tuple[Optional[List[Callable]], int]:
    """Drop retire-capable processors that have completed their work."""
    if not processors:
        return processors, 0

    remaining = []
    retired_count = 0
    for processor in processors:
        if getattr(processor, "is_retired", False) is True:
            retired_count += 1
            continue
        remaining.append(processor)
    return (remaining or None), retired_count


def _request_uses_stochastic_sampling(request: Any) -> bool:
    """Return whether a request needs sampler-aware speculative verification.

    Any positive temperature samples even when top-p, top-k, and min-p are at
    their unrestricted defaults. Temperature zero remains greedy regardless of
    the filter settings.
    """
    temperature = getattr(request, "temperature", 0.0)
    return temperature not in (0, 0.0)


def _detached_last_row(logits: mx.array) -> mx.array:
    """The last position's logits as their own buffer (#105).

    ``logits[:, -1, :]`` is a view: while it lives it pins the whole
    ``(B, T, vocab)`` forward output (~1 GB per 2K-token chunk on a 248K
    vocab). Callers rebind ``logits = None`` after taking this row.
    """
    return mx.contiguous(logits[:, -1, :])


def _sampling_logprobs(logits: mx.array, request: Any) -> mx.array:
    """Match mlx-lm's request sampler in log-probability space.

    Speculative decoding compares the post-filter distributions, not the raw
    target and draft logits. Keep this transformation here rather than reusing
    a greedy verifier for sampled requests.
    """
    from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p

    temperature = getattr(request, "temperature", 0.0)
    top_p = getattr(request, "top_p", 1.0)
    top_k = getattr(request, "top_k", 0)
    min_p = getattr(request, "min_p", 0.0)

    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    if temperature in (0, 0.0):
        token = mx.argmax(logprobs, axis=-1)
        result = mx.full(logprobs.shape, -float("inf"))
        return mx.put_along_axis(result, token[:, None], 0.0, axis=-1)

    if 0.0 < top_p < 1.0:
        logprobs = apply_top_p(logprobs, top_p)
    if min_p != 0.0:
        logprobs = apply_min_p(logprobs, min_p)
    if top_k > 0:
        logprobs = apply_top_k(logprobs, top_k)

    logprobs = logprobs * (1.0 / temperature)
    return logprobs - mx.logsumexp(logprobs, axis=-1, keepdims=True)


def _residual_logprobs(
    target_logprobs: mx.array,
    draft_logprobs: mx.array,
) -> mx.array:
    """Return the normalized residual max(target - draft, 0) distribution."""
    residual = mx.maximum(mx.exp(target_logprobs) - mx.exp(draft_logprobs), 0.0)
    mass = mx.sum(residual, axis=-1, keepdims=True)
    fallback = target_logprobs
    normalized = mx.where(
        residual > 0,
        mx.log(residual) - mx.log(mass),
        -float("inf"),
    )
    return mx.where(mass > 1e-12, normalized, fallback)


def _accept_sampled_draft(
    target_logprob: float,
    draft_logprob: float,
    uniform_draw: float,
) -> bool:
    """Apply the exact min(1, p/q) stochastic speculative acceptance rule."""
    log_acceptance = target_logprob - draft_logprob
    return log_acceptance >= 0.0 or math.log(max(uniform_draw, 1e-35)) < log_acceptance


class PrefillAbortedError(Exception):
    """Raised when a prefill is aborted due to client disconnect."""

    def __init__(self, request_id: str):
        self.request_id = request_id
        super().__init__(f"Prefill aborted for request {request_id}")


def _first_subsequence(tokens: List[int], seq: Tuple[int, ...]) -> Optional[int]:
    """Index of the first occurrence of ``seq`` in ``tokens`` (#183)."""
    if not seq:
        return None
    first, m = seq[0], len(seq)
    i = 0
    while True:
        try:
            i = tokens.index(first, i)
        except ValueError:
            return None
        if m == 1 or tuple(tokens[i : i + m]) == seq:
            return i
        i += 1


def _cache_eval_tensors(cache: List[Any]) -> List[Any]:
    """Return realized tensors that break lazy cache graphs between chunks."""
    tensors: List[Any] = []
    for c in cache:
        keys = getattr(c, "keys", None)
        values = getattr(c, "values", None)
        if keys is not None or values is not None:
            if keys is not None:
                tensors.append(keys)
            if values is not None:
                tensors.append(values)
            continue

        try:
            state = getattr(c, "state", None)
        except AttributeError:
            state = None
        if state is None:
            continue
        if isinstance(state, (list, tuple)):
            tensors.extend(s for s in state if s is not None)
        else:
            tensors.append(state)
    return tensors


def _eval_prompt_cache(cache: List[Any]) -> None:
    """Evaluate all cache tensors used by hybrid chunked prefill."""
    tensors = _cache_eval_tensors(cache)
    if tensors:
        mx.eval(*tensors)


# (#142) Arches whose image requests may use the content-keyed prefix cache.
# Each was checked on the Studio 2026-10-14: no cross-image aliasing, and a
# restored follow-up equals a cold one at T=0 (glm4v 8/8, gemma4 8/8,
# mistral3 7/7, qwen3_5 exact re-asks 7/7, qwen3_vl_moe 6/8). qwen3_vl_moe
# was opt-in at first (its text-only control was 8/8), enabled 2026-10-14 by
# Tim once the same kind of T=0 flip showed up between cold and prefix-hit
# answers with no media caching involved (GLM, 2/3): near-ties across
# equally valid compute paths, not wrong KV. qwen3_5_moe - untested.
# Override: VLLM_MLX_MLLM_MEDIA_PREFIX_ARCHS (comma list of config model_type).
_MEDIA_PREFIX_DEFAULT_ARCHS = "glm4v,gemma4,mistral3,qwen3_5,qwen3_vl_moe"


@dataclass
class MLLMBatchRequest:
    """
    Request data for MLLM batch processing.

    Contains all information needed to process a multimodal request
    within the batch generator.
    """

    uid: int  # Unique identifier within the batch generator
    request_id: str  # External request ID
    prompt: str  # Text prompt
    images: Optional[List[str]] = None  # Image paths/URLs/base64
    videos: Optional[List[str]] = None  # Video inputs
    audio: Optional[List[str]] = None  # Audio inputs
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    mllm_draft: bool = False
    # Extra logits processors (e.g. JSON schema constrained decoding).
    # Merged with built-in repetition/presence penalty processors in
    # ``_prefill_batch``.
    logits_processors: Optional[List[Callable]] = None
    specprefill_config: Optional[SpecPrefillRequestConfig] = None
    specprefill_outcome: Optional[SpecPrefillOutcome] = None
    decode_rope_delta: Optional[mx.array] = None

    # Processed inputs (set after vision preprocessing)
    input_ids: Optional[mx.array] = None
    pixel_values: Optional[mx.array] = None
    attention_mask: Optional[mx.array] = None
    image_grid_thw: Optional[mx.array] = None
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Text-only flag (no images/videos — eligible for prefix cache)
    is_text_only: bool = False
    # Prompt tokens served from the prefix cache (usage cached_tokens, #119).
    cached_tokens: int = 0

    # Generation state
    num_tokens: int = 0  # Tokens generated so far
    output_tokens: List[int] = field(default_factory=list)

    # Request-local Qwen mRoPE continuation state. The language model also
    # keeps a process-global copy, but continuous batching cannot safely use
    # one request's value for another request or for a restored prefix.
    rope_deltas: Optional[mx.array] = None
    prompt_position_ids: Optional[mx.array] = None

    # Vision state (populated after initial VLM forward pass)
    vision_encoded: bool = False
    cross_attention_states: Optional[Any] = None  # For models that use cross-attention
    encoder_outputs: Optional[Any] = None  # For encoder-decoder models

    @property
    def has_media(self) -> bool:
        """True when the request carries any media input (images/videos/audio).

        Audio counts as media: an audio-bearing request must take the full
        VLM path — the language-model-only extend/interleave paths would
        silently drop the audio.
        """
        return bool(self.images or self.videos or self.audio)


@dataclass
class MLLMBatchResponse:
    """
    Response from a batch generation step.

    Contains the generated token and metadata for a single request.
    """

    uid: int  # Batch generator UID
    request_id: str  # External request ID
    token: int  # Generated token
    logprobs: mx.array  # Log probabilities
    finish_reason: Optional[str] = None  # "stop", "length", or None
    prompt_cache: Optional[Callable[[], List[Any]]] = None  # Cache extraction function
    from_draft: bool = False  # True when this response is an accepted MTP draft
    mtp_attempted: bool = False  # True when the primary step attempted MTP
    mtp_attempted_count: int = 0  # Number of draft tokens attempted
    specprefill_outcome: Optional[SpecPrefillOutcome] = None
    # Machine-readable cause when finish_reason == "error" (e.g.
    # "prompt_too_long") — lets the scheduler translate into typed errors.
    error_kind: Optional[str] = None
    # Processor-expanded prompt length (text + vision tokens), stamped in
    # next(); the scheduler's add-time count is a text-only estimate (#115).
    prompt_tokens: Optional[int] = None
    # Prompt tokens restored from the prefix cache, stamped in next() (#119).
    cached_tokens: Optional[int] = None


def _error_kind_for(exc: BaseException) -> Optional[str]:
    """Map an exception from the prefill/preprocess paths to the
    machine-readable ``error_kind`` carried on error responses."""
    from .engine.base import PromptTooLong

    if isinstance(exc, PromptTooLong):
        return "prompt_too_long"
    return None


@dataclass
class MLLMBatch:
    """
    Represents an active batch of MLLM requests.

    Manages the batch state including tokens, caches, and metadata
    for all requests being processed together.
    """

    uids: List[int]
    request_ids: List[str]
    y: mx.array  # Current token(s) for each request [batch_size]
    logprobs: List[mx.array]  # Log probs for each request
    max_tokens: List[int]  # Max tokens per request
    num_tokens: List[int]  # Tokens generated per request
    cache: List[Any]  # BatchKVCache for language model
    requests: List[MLLMBatchRequest]  # Full request data
    logits_processors: Optional[List[Optional[List[Callable]]]] = None
    samplers: Optional[List[Optional[Callable]]] = None
    decode_rope_deltas: Optional[mx.array] = None

    def __len__(self) -> int:
        return len(self.uids)

    def filter(self, keep_idx: List[int]) -> None:
        """
        Filter batch to keep only requests at specified indices.

        Args:
            keep_idx: Indices of requests to keep
        """
        self.uids = [self.uids[k] for k in keep_idx]
        self.request_ids = [self.request_ids[k] for k in keep_idx]
        self.logprobs = [self.logprobs[k] for k in keep_idx]
        self.max_tokens = [self.max_tokens[k] for k in keep_idx]
        self.num_tokens = [self.num_tokens[k] for k in keep_idx]
        self.requests = [self.requests[k] for k in keep_idx]
        if self.logits_processors is not None:
            self.logits_processors = [self.logits_processors[k] for k in keep_idx]
        if self.samplers is not None:
            self.samplers = [self.samplers[k] for k in keep_idx]
        keep_idx_array = mx.array(keep_idx, mx.int32)
        if self.decode_rope_deltas is not None:
            self.decode_rope_deltas = self.decode_rope_deltas[keep_idx_array]
        self.y = self.y[keep_idx_array]

        # Filter cache entries
        for c in self.cache:
            if hasattr(c, "filter"):
                c.filter(keep_idx_array)

        self._sync_reshuffle_metadata()

    def _sync_reshuffle_metadata(self) -> None:
        """Materialize per-layer cache metadata after a membership change.

        The decode loop only evaluates ``y``/``logprobs`` and their
        ancestors. ``BatchKVCache.offset`` is written every step and rebuilt
        on every filter/extend but never read by the decode-time forward
        graph (``make_mask`` passes the Python-int ``_idx`` as the mask
        offset), so it stays lazy and transitively retains the pre-reshuffle
        graph -- and every buffer feeding it -- for the lifetime of the
        batch. Under continuous traffic the batch never drains, so the
        retained Metal buffer handles accumulate per membership change until
        the per-process resource limit (499000) aborts the server.
        ``left_padding`` is consumed by ``make_mask`` and forced by
        ``filter()`` itself, so it usually self-materializes; it and
        ``lengths`` are swept anyway because ``ArraysCache`` metadata has no
        decode-time reader on hybrid models and evaluating an
        already-materialized array is free. ``BatchRotatingKVCache`` guards
        itself against the same hazard upstream via ``mx.depends`` on
        ``(left_padding, offset)``; plain ``BatchKVCache`` has no such
        guard. Recurses into ``CacheList`` containers so hybrid models that
        wrap per-layer caches get the same protection.
        """
        sync = []
        stack = list(self.cache)
        while stack:
            c = stack.pop()
            if c is None:
                continue
            children = getattr(c, "caches", None)
            if children is not None:
                stack.extend(children)
            for name in ("offset", "left_padding", "lengths"):
                a = getattr(c, name, None)
                if isinstance(a, mx.array):
                    sync.append(a)
        if sync:
            mx.eval(*sync)

    def extend(self, other: "MLLMBatch") -> None:
        """
        Extend this batch with another batch.

        Args:
            other: Batch to merge into this one
        """
        self.uids.extend(other.uids)
        self.request_ids.extend(other.request_ids)
        self.y = mx.concatenate([self.y, other.y])
        self.logprobs.extend(other.logprobs)
        self.num_tokens.extend(other.num_tokens)
        self.max_tokens.extend(other.max_tokens)
        self.requests.extend(other.requests)

        # Extend logits_processors
        if self.logits_processors is not None or other.logits_processors is not None:
            # At this point self.uids already includes other.uids from extend above
            self_len = len(self.uids) - len(other.uids)
            self_lp = self.logits_processors or [None] * self_len
            other_lp = other.logits_processors or [None] * len(other.uids)
            self.logits_processors = list(self_lp) + list(other_lp)

        # Extend samplers
        if self.samplers is not None or other.samplers is not None:
            self_len = len(self.uids) - len(other.uids)
            self_s = self.samplers or [None] * self_len
            other_s = other.samplers or [None] * len(other.uids)
            self.samplers = list(self_s) + list(other_s)

        if self.decode_rope_deltas is not None or other.decode_rope_deltas is not None:
            template = (
                self.decode_rope_deltas
                if self.decode_rope_deltas is not None
                else other.decode_rope_deltas
            )
            self_len = len(self.uids) - len(other.uids)
            left = self.decode_rope_deltas
            right = other.decode_rope_deltas
            if left is None:
                left = mx.zeros((self_len, 1), dtype=template.dtype)
            if right is None:
                right = mx.zeros((len(other.uids), 1), dtype=template.dtype)
            self.decode_rope_deltas = mx.concatenate([left, right], axis=0)

        # Extend cache - handle both BatchKVCache (.keys/.values) and
        # ArraysCache (.cache list) from hybrid models like Qwen3.5. Some
        # cache integrations, such as quantized SDPA caches, expose state only
        # through empty()/extend() and do not publish .keys.
        for c, o in zip(self.cache, other.cache):
            if c is not None and o is not None and hasattr(c, "extend"):
                try:
                    has_kv = hasattr(c, "keys") and c.keys is not None
                    has_arrays = hasattr(c, "cache")
                    has_extendable_state = hasattr(c, "empty") and not c.empty()
                    if has_kv or has_arrays or has_extendable_state:
                        c.extend(o)
                except Exception as e:
                    logger.warning(f"Failed to extend cache: {e}")

        self._sync_reshuffle_metadata()

    def extract_cache(self, idx: int) -> List[Any]:
        """
        Extract cache for a single request (for prefix caching).

        Handles BatchRotatingKVCache negative left_padding bug:
        during generation with rotation, left_padding becomes negative,
        causing extract() to use Python negative indexing and truncate
        the buffer to only generation tokens instead of the full window.
        """
        from mlx_lm.models.cache import (
            BatchRotatingKVCache,
            RotatingKVCache,
        )

        result = []
        for c in self.cache:
            if not hasattr(c, "extract"):
                result.append(None)
            elif isinstance(c, BatchRotatingKVCache):
                # Custom extraction: clamp left_padding to >= 0
                cache = RotatingKVCache(c.max_size)
                padding = max(0, c.left_padding[idx].item())
                offset = c.offset[idx].item()
                cache.keys = c.keys[idx : idx + 1]
                cache.values = c.values[idx : idx + 1]
                cache._idx = c._idx
                if c.rotated:
                    cache.keys = mx.roll(cache.keys, -c._idx, axis=2)
                    cache.values = mx.roll(cache.values, -c._idx, axis=2)
                    cache._idx = c.max_size
                cache.keys = mx.contiguous(cache.keys[:, :, padding : cache._idx])
                cache.values = mx.contiguous(cache.values[:, :, padding : cache._idx])
                cache.offset = offset
                cache._idx = cache.keys.shape[2]
                cache.step = getattr(c, "step", c.max_size)
                cache.keep = getattr(c, "keep", 0)
                result.append(cache)
            else:
                result.append(c.extract(idx))
        return result


class MLLMBatchStats:
    """Statistics for MLLM batch generation."""

    def __init__(self):
        self.prompt_tokens: int = 0
        self.prompt_time: float = 0
        self.generation_tokens: int = 0
        self.generation_time: float = 0
        self.vision_encoding_time: float = 0
        self.num_images_processed: int = 0
        self.peak_memory: float = 0

    @property
    def prompt_tps(self) -> float:
        if self.prompt_time == 0:
            return 0
        return self.prompt_tokens / self.prompt_time

    @property
    def generation_tps(self) -> float:
        if self.generation_time == 0:
            return 0
        return self.generation_tokens / self.generation_time

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "prompt_time": self.prompt_time,
            "prompt_tps": self.prompt_tps,
            "generation_tokens": self.generation_tokens,
            "generation_time": self.generation_time,
            "generation_tps": self.generation_tps,
            "vision_encoding_time": self.vision_encoding_time,
            "num_images_processed": self.num_images_processed,
            "peak_memory": self.peak_memory,
        }


def _left_pad_prompts(
    prompts: List[List[int]], max_length: Optional[int] = None
) -> mx.array:
    """
    Left-pad prompts to uniform length.

    Args:
        prompts: List of token lists
        max_length: Target length (computed if not provided)

    Returns:
        Padded prompts as mx.array [batch_size, seq_len]
    """
    if max_length is None:
        max_length = max(len(p) for p in prompts)
    return mx.array([[0] * (max_length - len(p)) + list(p) for p in prompts])


class MLLMBatchGenerator:
    """
    Batch generator for Vision Language Models.

    This class manages continuous batching for MLLM requests:

    1. Vision Encoding Phase:
       - Process images/videos through vision encoder (per-request)
       - Extract vision features and merge with text embeddings
       - Store cross-attention states for language model

    2. Language Generation Phase:
       - Use language model with BatchKVCache for batched generation
       - Generate tokens for all requests simultaneously
       - Same pattern as LLM BatchGenerator

    Example:
        >>> generator = MLLMBatchGenerator(model, processor)
        >>> uids = generator.insert([request1, request2])
        >>> while responses := generator.next():
        ...     for resp in responses:
        ...         print(f"Request {resp.request_id}: token={resp.token}")
    """

    # Generation stream for async eval
    _stream = None

    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        mm_processor: Optional[MultimodalProcessor] = None,
        max_tokens: int = 256,
        stop_tokens: Optional[set] = None,
        sampler: Optional[Callable[[mx.array], mx.array]] = None,
        prefill_batch_size: int = 4,  # Smaller for MLLM due to vision overhead
        completion_batch_size: int = 16,  # Can be larger for text generation
        prefill_step_size: int = 1024,
        enable_vision_cache: bool = True,
        vision_cache_size: int = 100,
        prefix_cache_config: Optional[MemoryCacheConfig] = None,
        max_kv_size: int = 0,
        specprefill_draft_model: Optional[Any] = None,
        specprefill_enabled: bool = False,
        specprefill_threshold: int = 8192,
        specprefill_keep_pct: float = 0.3,
        specprefill_backbone_pct: float = 0.0,
        specprefill_runtime_reason: Optional[str] = None,
        default_video_fps: float = 0.0,
        max_video_frames: int = 0,
    ):
        """
        Initialize MLLM batch generator.

        Args:
            model: The VLM model (must have model.language_model)
            processor: The VLM processor for tokenization and image processing
            mm_processor: Optional MultimodalProcessor for input preparation
            max_tokens: Default max tokens per request
            stop_tokens: Set of stop token IDs
            sampler: Sampling function (default: argmax)
            prefill_batch_size: Max requests to prefill together
            completion_batch_size: Max requests for completion batching
            prefill_step_size: Tokens to process per prefill step
            enable_vision_cache: Enable vision embedding caching
            vision_cache_size: Max entries in vision cache
            prefix_cache_config: Config for KV prefix cache (text-only requests)
            max_kv_size: Maximum KV cache size per sequence (0 = unbounded)
        """
        self.model = model
        self.processor = processor
        self.mm_processor = mm_processor
        self.max_kv_size = max_kv_size
        self.specprefill_draft_model = specprefill_draft_model
        self.specprefill_enabled = specprefill_enabled
        self.specprefill_threshold = specprefill_threshold
        self.specprefill_keep_pct = specprefill_keep_pct
        self.specprefill_backbone_pct = specprefill_backbone_pct
        self.specprefill_runtime_reason = specprefill_runtime_reason
        self._mtp_runtime_implementation: Optional[str] = None
        self._specprefill_stats = {
            "decisions": 0,
            "engaged": 0,
            "fallbacks": 0,
            "original_tokens": 0,
            "selected_tokens": 0,
            "bypass_counts": {},
        }

        # Get language model for text generation
        self.language_model = getattr(model, "language_model", model)

        # mlx-vlm arch quirk (mistral3): Model.__call__ declares ``mask`` as
        # a required positional (unused in the body) where every other arch
        # makes it Optional — calling without it raises TypeError before the
        # first vision token. Detect once; the encode call passes mask=None
        # only when the parameter exists.
        try:
            self._model_call_takes_mask = "mask" in inspect.signature(
                type(model).__call__
            ).parameters
        except (TypeError, ValueError):
            self._model_call_takes_mask = False

        # Check if this is actually a VLM with separate language model
        self.is_vlm = hasattr(model, "language_model")
        if self.is_vlm:
            logger.info(
                "MLLMBatchGenerator: Using VLM's language_model for batched generation"
            )
        else:
            logger.warning(
                "MLLMBatchGenerator: Model does not have language_model, using model directly"
            )

        # Patch attention for BatchKVCache compatibility. (The old
        # glm4v_moe patch was retired 2026-07-29: mlx-vlm 0.6.2's outer
        # LanguageModel.__call__ always passes position_ids down on our
        # call paths, so the patched inner fallback was unreachable —
        # verified live by the #58 suite + 14/14 server e2e on
        # GLM-4.6V-Flash.)
        from .patches.qwen3_5_mllm import patch_qwen35_attention_for_batching
        from .patches.gemma4_mllm import patch_gemma4_attention_for_batching

        patch_qwen35_attention_for_batching()
        patch_gemma4_attention_for_batching()
        from .patches.qwen3_vl_moe_mllm import patch_qwen3_vl_moe_attention

        patch_qwen3_vl_moe_attention()  # (#168) no host sync per layer

        self.max_tokens = max_tokens
        self.stop_tokens = stop_tokens or set()
        self.sampler = sampler or (lambda x: mx.argmax(x, axis=-1))

        self.prefill_batch_size = prefill_batch_size
        self.completion_batch_size = max(completion_batch_size, prefill_batch_size)
        # Video sampling knobs (0 = fall back to models/mllm defaults).
        # Previously declared on MLLMSchedulerConfig but never plumbed —
        # the preprocess hardcoded DEFAULT_FPS/MAX_FRAMES.
        self.default_video_fps = default_video_fps
        self.max_video_frames = max_video_frames
        self.prefill_step_size = prefill_step_size

        # Request management
        self.unprocessed_requests: List[MLLMBatchRequest] = []
        self.active_batch: Optional[MLLMBatch] = None
        self.uid_counter = 0
        self._require_uniform_mllm_draft = False
        self._allow_mid_batch_extend = True

        # Statistics
        self._stats = MLLMBatchStats()

        # Error responses for requests that failed during preprocessing
        self._pending_error_responses: List[MLLMBatchResponse] = []

        # Per-request prefill progress: request_id → (processed_tokens, total_tokens)
        self._prefill_progress: Dict[str, Tuple[int, int]] = {}

        # Aborted request IDs — checked between prefill chunks to allow
        # early termination when a client disconnects during long prefill.
        # Set operations are GIL-protected, safe across event-loop and
        # executor threads.
        self._aborted_request_ids: set = set()
        # Metadata-only synchronization between checkpoint publication and
        # cancellation. The lock is never held across MLX evaluation.
        self._prefix_checkpoint_lock = threading.Lock()
        self._request_prefix_checkpoints: Dict[str, Dict[str, Any]] = {}

        # Deferred removal queue — UIDs scheduled for removal from another
        # thread (typically the event loop on client disconnect).  The
        # actual removal, which mutates `active_batch` and touches MLX
        # arrays, must happen on the scheduler thread to avoid a race with
        # an in-flight forward pass.  Metal asserts ("encodeSignalEvent
        # with uncommitted encoder") if two threads submit GPU work on the
        # same stream concurrently.  See `schedule_removal` /
        # `process_pending_removals`.
        self._pending_removal_uids: set = set()
        self._pending_removal_lock = threading.Lock()

        # Vision embedding cache for repeated images
        self.vision_cache = VisionEmbeddingCache(
            max_pixel_entries=vision_cache_size,
            max_encoding_entries=vision_cache_size // 2,
            enabled=enable_vision_cache,
        )
        if enable_vision_cache:
            logger.info(
                f"MLLMBatchGenerator: Vision cache enabled (size={vision_cache_size})"
            )

        # KV prefix cache for text-only requests
        self.prefix_cache: Optional[MemoryAwarePrefixCache] = None
        if prefix_cache_config is not None:
            self.prefix_cache = MemoryAwarePrefixCache(
                model=self.language_model,
                config=prefix_cache_config,
            )
            logger.info("MLLMBatchGenerator: KV prefix cache enabled")

        # (#142) vision phase B: image requests get a content-keyed prefix
        # key (vllm_mlx/mllm_media_key.py). Per-arch allowlist: an arch is on
        # only once a real-model check showed cached == uncached output.
        model_config = getattr(self.model, "config", None)
        self._media_model_type = str(getattr(model_config, "model_type", "") or "")
        archs = os.environ.get(
            "VLLM_MLX_MLLM_MEDIA_PREFIX_ARCHS", _MEDIA_PREFIX_DEFAULT_ARCHS
        )
        self._media_prefix_enabled = (
            self.prefix_cache is not None
            and os.environ.get("VLLM_MLX_MLLM_MEDIA_PREFIX_CACHE", "1").lower()
            not in ("0", "false", "no")
            and self._media_model_type in {a.strip() for a in archs.split(",")}
        )
        self._media_placeholder_ids = tuple(
            tok
            for tok in (
                getattr(model_config, "image_token_index", None),
                getattr(model_config, "image_token_id", None),
            )
            if isinstance(tok, int)
        )
        self._media_prefix_hits = 0
        self._media_prefix_stores = 0
        if self._media_prefix_enabled:
            logger.info(
                "MLLMBatchGenerator: media prefix cache ON for %s (#142)",
                self._media_model_type,
            )

        # Normalize chat template for prefix-cache stability.
        # Qwen3.5 chat template retroactively changes formatting of earlier
        # assistant messages based on last_query_index (position of last
        # non-tool user message).  When a user text message is appended,
        # last_query_index jumps forward, removing <think> blocks from
        # earlier assistant turns — shifting tokens mid-sequence and
        # breaking prefix match.  Fix: always use plain format for
        # historical assistant turns (thinking is still added by the
        # generation prompt at the end).
        self._normalize_chat_template_for_prefix_cache()

        # Compute think-suffix length for prefix cache key stripping.
        # Models with enable_thinking=True add <think>\n to the generation
        # prompt.  This breaks prefix cache (stored key ends with <think>
        # but next request has actual response at that position).
        # Stripping the suffix from cache keys enables clean PREFIX match.
        self._think_suffix_len = self._compute_think_suffix_len()

        # Generation stream
        if MLLMBatchGenerator._stream is None:
            MLLMBatchGenerator._stream = mx.new_stream(mx.default_device())

        # Memory-pressure relief (#48/#53 discipline via the #59 seam).
        # Same watermark env as the LLM branch; inert when unset.
        watermark_pct = 0
        try:
            watermark_pct = int(
                os.environ.get("VLLM_MLX_BATCHED_MEM_WATERMARK_PCT", "0") or 0
            )
        except ValueError:
            pass
        self._pressure = PressureManager(watermark_pct)
        self.pressure_cache_clears = 0
        self.pressure_evictions = 0
        self.vision_encodes_deferred = 0  # bumped by the admission gate

        # Prompt ceiling (#50-parity), measured on the TRUE post-processor
        # input_ids — vision placeholder tokens included, which for
        # multi-image prompts dominate the text-only estimate the
        # scheduler's add_request gate sees.
        try:
            self.max_prompt_tokens = int(
                os.environ.get("VLLM_MLX_MAX_PROMPT_TOKENS", "0") or 0
            )
        except ValueError:
            self.max_prompt_tokens = 0
        self.prompt_rejections = 0

        # Memory management. Wire LESS than the full recommended working
        # set (#53 lesson: a full wired limit keeps freed transients as
        # wired memory, defeating relief's clear_cache). 100 restores the
        # old behavior.
        self._old_wired_limit = None
        if mx.metal.is_available():
            try:
                wired_pct = int(
                    os.environ.get("VLLM_MLX_MLLM_WIRED_LIMIT_PCT", "90") or 90
                )
            except ValueError:
                wired_pct = 90
            wired_pct = min(max(wired_pct, 1), 100)
            self._old_wired_limit = mx.set_wired_limit(
                int(
                    mx.device_info()["max_recommended_working_set_size"]
                    * wired_pct
                    / 100
                )
            )

    def _normalize_chat_template_for_prefix_cache(self) -> None:
        """Patch chat template so historical assistant turns are prefix-stable.

        Qwen3.5's chat template computes ``last_query_index`` — the position
        of the last non-tool-response user message — and conditionally wraps
        assistant turns after that index in ``<think>...\\n</think>\\n\\n``.
        When a new user text message is appended, ``last_query_index`` jumps
        forward, retroactively removing these ``<think>`` wrappers from
        earlier assistant turns.  This shifts tokens mid-sequence and breaks
        prefix cache.

        Fix: replace the conditional with the plain (ELSE) branch so ALL
        historical assistant messages use ``<|im_start|>assistant\\ncontent``
        without any injected ``<think>`` block.  The generation prompt still
        adds ``<think>\\n`` at the very end, so the model generates thinking.
        """
        if self.prefix_cache is None:
            return  # No prefix cache — no need to normalize

        # Find the chat template.  VLM processors (e.g. Qwen3VLProcessor)
        # keep a SEPARATE copy of chat_template from their tokenizer — both
        # must be patched.  The processor's copy is used by
        # BatchedEngine._apply_chat_template() (text rendering), while the
        # tokenizer's copy is used by _compute_think_suffix_len().
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        # Prefer the processor's own template (it's the one used for rendering)
        template = getattr(self.processor, "chat_template", None)
        if not template:
            template = getattr(tokenizer, "chat_template", None)
        if not template or "last_query_index" not in template:
            return  # Not affected

        import re

        # The pattern in Qwen3.5 template:
        #   {%- if loop.index0 > ns.last_query_index %}
        #       {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        #   {%- else %}
        #       {{- '<|im_start|>' + message.role + '\n' + content }}
        #   {%- endif %}
        #
        # Replace with just the ELSE branch (always plain format).
        pattern = (
            r"\{%-\s*if\s+loop\.index0\s*>\s*ns\.last_query_index\s*%\}"
            r".*?"
            r"\{%-\s*else\s*%\}"
            r"\s*(\{\{-.*?content.*?\}\})"
            r"\s*\{%-\s*endif\s*%\}"
        )
        new_template = re.sub(pattern, r"\1", template, flags=re.DOTALL)
        if new_template != template:
            # Patch ALL copies: processor, tokenizer, and any dict variants.
            if hasattr(self.processor, "chat_template"):
                self.processor.chat_template = new_template
            tokenizer.chat_template = new_template
            logger.info(
                "[prefix_cache] Normalized chat template: removed "
                "last_query_index conditional for prefix-stable assistant turns"
            )
        else:
            logger.debug(
                "[prefix_cache] Chat template has last_query_index but "
                "regex did not match — template may use a different pattern"
            )

    def _compute_think_suffix_len(self) -> int:
        """Compute how many extra tokens enable_thinking=True adds at the END.

        Compares the generation prompt suffix with and without
        ``enable_thinking`` to find the think-tag suffix length
        (typically ``<think>\\n`` = 2 tokens for Qwen3/Qwen3.5).

        Returns 0 if the template doesn't support ``enable_thinking``.
        """
        try:
            # Find something with apply_chat_template
            applicator = None
            for candidate in [
                getattr(self.processor, "tokenizer", None),
                self.processor,
            ]:
                if candidate is not None and hasattr(candidate, "apply_chat_template"):
                    applicator = candidate
                    break

            if applicator is None:
                return 0

            dummy = [{"role": "user", "content": "x"}]

            try:
                text_with = applicator.apply_chat_template(
                    dummy,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                text_without = applicator.apply_chat_template(
                    dummy,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return 0

            # Check if enable_thinking adds a known think tag at the end.
            # enable_thinking may also change the system prompt, so we can't
            # simply compare lengths — we look at the ending instead.
            for tag in ["<think>\n", "<think>"]:
                if text_with.endswith(tag) and not text_without.endswith(tag):
                    tokenizer = getattr(self.processor, "tokenizer", self.processor)
                    suffix_tokens = tokenizer.encode(tag)
                    base_tokens = tokenizer.encode("")
                    suffix_len = len(suffix_tokens) - len(base_tokens)
                    if suffix_len > 0:
                        logger.info(
                            f"[think_suffix] Detected think tag "
                            f"'{tag.strip()}' = {suffix_len} token(s)"
                        )
                    return max(0, suffix_len)

            return 0
        except Exception:
            return 0

    def close(self) -> None:
        """Release resources and reset wired limit."""
        if self._old_wired_limit is not None:
            mx.synchronize(MLLMBatchGenerator._stream)
            mx.set_wired_limit(self._old_wired_limit)
            self._old_wired_limit = None

    def abort_prefill(self, request_id: str) -> None:
        """Signal that a request's prefill should be aborted.

        Called from the event loop thread when a client disconnects.
        The prefill loop checks this set between chunks and raises
        PrefillAbortedError to exit early. An abort that wins the checkpoint
        commit lock prevents publication. Once the complete prompt boundary
        has been committed successfully, the entry is valid independent of
        the request and may remain reusable after a later disconnect.
        """
        with self._prefix_checkpoint_lock:
            self._aborted_request_ids.add(request_id)
            state = self._request_prefix_checkpoints.pop(request_id, None)
            if state is not None:
                state["cancelled"] = True
        logger.info(f"[abort_prefill] Marked {request_id} for prefill abort")

    def _discard_prefill_checkpoint(self, request_id: str) -> None:
        """Forget request-local checkpoint publication state."""
        with self._prefix_checkpoint_lock:
            self._request_prefix_checkpoints.pop(request_id, None)

    def schedule_removal(self, uids: List[int]) -> None:
        """Thread-safe deferred removal of UIDs from the batch.

        Safe to call from any thread (typically the event loop during
        client-disconnect cleanup).  The actual `remove()`, which creates
        ``mx.array`` instances and filters the KV cache, runs on the
        scheduler thread via :meth:`process_pending_removals` at the next
        batch boundary.  This avoids the Metal ``encodeSignalEvent:
        uncommitted encoder`` crash that occurs when two threads submit
        GPU work on the same stream concurrently.
        """
        with self._pending_removal_lock:
            self._pending_removal_uids.update(uids)

    def process_pending_removals(self) -> None:
        """Remove any UIDs enqueued via :meth:`schedule_removal`.

        MUST be called from the scheduler thread only, at a safe point
        (e.g. the start of :meth:`MLLMScheduler.step` before any forward
        pass has been issued).  Safe to call even when the queue is
        empty (no-op).
        """
        # Swap the pending set under a lock so enqueues from other threads
        # cannot be dropped between snapshot and clear.
        with self._pending_removal_lock:
            if not self._pending_removal_uids:
                return
            pending = self._pending_removal_uids
            self._pending_removal_uids = set()

        uids = list(pending)
        self.remove(uids)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def insert(
        self,
        requests: List[MLLMBatchRequest],
    ) -> List[int]:
        """
        Insert requests for batch processing.

        Args:
            requests: List of MLLMBatchRequest to process

        Returns:
            List of UIDs assigned to requests
        """
        uids = []
        for req in requests:
            req.uid = self.uid_counter
            self.uid_counter += 1
            self.unprocessed_requests.append(req)
            uids.append(req.uid)

        # Sort by estimated complexity (no images = simpler)
        self.unprocessed_requests = sorted(
            self.unprocessed_requests,
            key=lambda x: (
                0 if not x.images and not x.videos and not x.audio else 1,
                len(x.images or []) + len(x.videos or []) + len(x.audio or []),
            ),
        )

        logger.debug(f"Inserted {len(requests)} requests, UIDs: {uids}")
        return uids

    def remove(self, uids: List[int]) -> None:
        """
        Remove requests from processing.

        Args:
            uids: List of UIDs to remove
        """
        uid_set = set(uids)

        # Remove from active batch
        if self.active_batch is not None:
            keep_idx = [
                i for i, uid in enumerate(self.active_batch.uids) if uid not in uid_set
            ]
            if keep_idx:
                self.active_batch.filter(keep_idx)
            else:
                self.active_batch = None

        # Remove from unprocessed
        self.unprocessed_requests = [
            r for r in self.unprocessed_requests if r.uid not in uid_set
        ]

    def _compatible_pending_requests(
        self,
        requests: List[MLLMBatchRequest],
        limit: int,
        reference: Optional[MLLMBatchRequest] = None,
    ) -> List[MLLMBatchRequest]:
        """Select requests that can safely share an assistant-drafter batch."""
        if not requests or not getattr(self, "_require_uniform_mllm_draft", False):
            return requests[:limit]

        if reference is None and self.active_batch is not None:
            reference = self.active_batch.requests[0]
        if reference is None:
            reference = requests[0]

        draft_requested = reference.mllm_draft
        return [r for r in requests if r.mllm_draft == draft_requested][:limit]

    def _preprocess_request(self, request: MLLMBatchRequest) -> None:
        """
        Preprocess a single MLLM request (vision encoding).

        This prepares the inputs by:
        1. Processing images/videos through the processor
        2. Tokenizing the prompt with image tokens
        3. Running vision encoder to get features

        Uses vision cache to skip processing for repeated images.
        Idempotent: if input_ids is already set, returns immediately.

        Args:
            request: Request to preprocess
        """
        # Classify from the original payload, not successfully processed media.
        # A failed image/audio conversion must never make the request eligible
        # for the token-only prefix cache.
        request.is_text_only = not bool(
            request.images or request.videos or request.audio
        )

        # Already preprocessed (e.g. by early executor offloading in
        # _process_loop or chunked prefill interleaving).  Only skip for
        # text-only requests; media requests need pixel/audio cache lookup
        # even if input_ids was set.
        if (
            request.input_ids is not None
            and not request.images
            and not request.videos
            and not request.audio
        ):
            return

        from mlx_vlm.utils import prepare_inputs

        tic = time.perf_counter()

        # Collect all images (including video frames) and audio inputs
        all_images = []
        all_audio = []

        if request.images:
            from .models.mllm import process_image_input

            for img in request.images:
                all_images.append(process_image_input(img))

        if request.videos:
            from .models.mllm import (
                process_video_input,
                extract_video_frames_smart,
                save_frames_to_temp,
                DEFAULT_FPS,
                MAX_FRAMES,
            )

            fps = self.default_video_fps or DEFAULT_FPS
            max_frames = self.max_video_frames or MAX_FRAMES
            for video in request.videos:
                video_path = process_video_input(video)
                frames = extract_video_frames_smart(
                    video_path,
                    fps=fps,
                    max_frames=max_frames,
                )
                frame_paths = save_frames_to_temp(frames)
                all_images.extend(frame_paths)

        if request.audio:
            from .models.mllm import process_audio_input

            for audio in request.audio:
                all_audio.append(process_audio_input(audio))

        # Check pixel cache first
        cached_pixels = None
        if not all_audio:
            cached_pixels = self.vision_cache.get_pixel_cache(
                all_images, request.prompt
            )
        if cached_pixels is not None:
            # Cache hit - use cached pixel values
            request.input_ids = cached_pixels.input_ids
            request.pixel_values = cached_pixels.pixel_values
            request.attention_mask = cached_pixels.attention_mask
            request.image_grid_thw = cached_pixels.image_grid_thw
            request.extra_kwargs = dict(cached_pixels.extra_kwargs)

            logger.debug(
                f"Pixel cache HIT for request {request.request_id}: "
                f"saved {cached_pixels.processing_time:.2f}s"
            )
            self._check_prompt_ceiling(request)
            return

        # Cache miss - process images
        # Get model config
        model_config = getattr(self.model, "config", None)
        image_token_index = (
            getattr(model_config, "image_token_index", None) if model_config else None
        )

        # Prepare inputs using mlx_vlm
        inputs = prepare_inputs(
            self.processor,
            images=all_images if all_images else None,
            audio=all_audio if all_audio else None,
            prompts=request.prompt,
            image_token_index=image_token_index,
        )

        request.input_ids = inputs.get("input_ids")
        request.pixel_values = inputs.get("pixel_values")
        request.attention_mask = inputs.get("attention_mask")

        # Extract extra kwargs
        request.extra_kwargs = {
            k: v
            for k, v in inputs.items()
            if k not in ["input_ids", "pixel_values", "attention_mask"]
        }
        request.image_grid_thw = request.extra_kwargs.pop("image_grid_thw", None)

        processing_time = time.perf_counter() - tic

        # Store in pixel cache for future reuse
        if all_images and not all_audio and request.pixel_values is not None:
            self.vision_cache.set_pixel_cache(
                images=all_images,
                prompt=request.prompt,
                pixel_values=request.pixel_values,
                input_ids=request.input_ids,
                attention_mask=request.attention_mask,
                image_grid_thw=request.image_grid_thw,
                extra_kwargs=request.extra_kwargs,
                processing_time=processing_time,
            )

        self._stats.num_images_processed += len(all_images)
        self._stats.vision_encoding_time += processing_time

        logger.debug(
            f"Preprocessed request {request.request_id}: "
            f"{len(all_images)} images, {len(all_audio)} audio clips, "
            f"{request.input_ids.size if request.input_ids is not None else 0} tokens "
            f"({processing_time:.2f}s)"
        )

        self._check_prompt_ceiling(request)

    def _check_prompt_ceiling(self, request: MLLMBatchRequest) -> None:
        """#50-parity gate on the true (media-aware) token count.

        Runs at preprocess end — the only point where the actual vision
        token count exists. Raises PromptTooLong; the preprocess error
        paths mark the response ``error_kind="prompt_too_long"`` so
        non-stream callers get a real 400.
        """
        if self.max_prompt_tokens <= 0 or request.input_ids is None:
            return
        n = int(request.input_ids.size)
        if n > self.max_prompt_tokens:
            from .engine.base import PromptTooLong

            self.prompt_rejections += 1
            raise PromptTooLong(
                f"prompt is {n} tokens (media-aware) > "
                f"{self.max_prompt_tokens} (VLLM_MLX_MAX_PROMPT_TOKENS)"
            )

    @staticmethod
    def _copy_cache_state(value):
        """Copy mutable state containers while sharing immutable MLX arrays."""
        if isinstance(value, list):
            return [MLLMBatchGenerator._copy_cache_state(v) for v in value]
        if isinstance(value, tuple):
            return tuple(MLLMBatchGenerator._copy_cache_state(v) for v in value)
        if isinstance(value, dict):
            return {
                k: MLLMBatchGenerator._copy_cache_state(v) for k, v in value.items()
            }
        return value

    @staticmethod
    def _cache_class_families():
        """Return cache classes shared by the mlx-lm and mlx-vlm families."""
        from mlx_lm.models import cache as mlx_lm_cache
        from mlx_vlm.models import cache as mlx_vlm_cache

        return (
            (mlx_lm_cache.CacheList, mlx_vlm_cache.CacheList),
            (mlx_lm_cache.KVCache, mlx_vlm_cache.KVCache),
            (mlx_lm_cache.RotatingKVCache, mlx_vlm_cache.RotatingKVCache),
        )

    @classmethod
    def _copy_cache_layer(cls, cache):
        """Clone one cache wrapper without copying its immutable MLX arrays."""
        cache_lists, kv_caches, rotating_caches = cls._cache_class_families()

        if isinstance(cache, cache_lists):
            return type(cache)(*(cls._copy_cache_layer(c) for c in cache.caches))
        if type(cache) in rotating_caches:
            copied = type(cache)(cache.max_size, cache.keep)
            copied.step = cache.step
            copied.keys = cache.keys
            copied.values = cache.values
            copied.offset = cache.offset
            copied._idx = cache._idx
            return copied
        if type(cache) in kv_caches:
            copied = type(cache)()
            copied.step = cache.step
            copied.keys = cache.keys
            copied.values = cache.values
            copied.offset = cache.offset
            return copied

        from_state = getattr(type(cache), "from_state", None)
        if not callable(from_state):
            raise TypeError(f"Unsupported prefix cache layer: {type(cache).__name__}")
        state = cls._copy_cache_state(legacy_state(cache))
        meta_state = cls._copy_cache_state(legacy_meta_state(cache))
        copied = from_legacy_state(type(cache), state, meta_state)
        if "step" in getattr(cache, "__dict__", {}):
            copied.step = cache.step
        return copied

    @classmethod
    def _copy_prefix_cache(cls, cache_list):
        """Clone cache wrappers recursively so reuse cannot mutate storage."""
        try:
            return [cls._copy_cache_layer(c) for c in cache_list]
        except (AttributeError, TypeError, ValueError) as exc:
            logger.warning("Prefix cache copy rejected: %s", exc)
            return None

    def _clone_prefix_for_replay(self, cache_list):
        """Clone cached backing so replay cannot mutate the stored entry."""
        clone = getattr(self.prefix_cache, "clone_for_replay", None)
        if callable(clone):
            return clone(cache_list)
        return self._copy_prefix_cache(cache_list)

    @classmethod
    def _cache_leaves(cls, cache_list) -> Iterator[Any]:
        """Yield cache leaves from a possibly nested CacheList topology."""
        cache_lists, _, _ = cls._cache_class_families()

        for cache in cache_list:
            if isinstance(cache, cache_lists):
                yield from cls._cache_leaves(cache.caches)
            else:
                yield cache

    @classmethod
    def _has_empty_rotating_cache(cls, cache_list):
        """Check if any RotatingKVCache layer has no data (keys=None).

        This happens when prefix cache stores a long response where all
        sliding-window entries were trimmed (entries_to_keep=0).
        Using such a cache produces garbage — fall through to full prefill.
        """
        _, _, rotating_caches = cls._cache_class_families()

        for c in cls._cache_leaves(cache_list):
            if isinstance(c, rotating_caches) and c.keys is None:
                return True
        return False

    @classmethod
    def _prepare_rotating_caches(cls, cache_list) -> bool:
        """Normalize oversized rotating buffers without changing positions.

        A saturated cache legitimately has ``offset > max_size``: offset is the
        absolute sequence position and must not be clamped to the window size.
        Oversized prefill buffers are reduced to the configured window while
        preserving that offset. Inconsistent undersized buffers fail closed.
        """
        _, _, rotating_caches = cls._cache_class_families()

        for layer_cache in cls._cache_leaves(cache_list):
            # Buffered subclasses deliberately retain rollback slack beyond the
            # attention window; only normalize the two plain implementations.
            if type(layer_cache) not in rotating_caches:
                continue
            if layer_cache.keys is None:
                if layer_cache.offset == 0:
                    continue
                return False
            buf_len = layer_cache.keys.shape[2]
            if buf_len > layer_cache.max_size:
                trim_size = buf_len - layer_cache.max_size
                layer_cache.keys = layer_cache._trim(trim_size, layer_cache.keys)
                layer_cache.values = layer_cache._trim(trim_size, layer_cache.values)
                layer_cache._idx = layer_cache.max_size
            buf_len = layer_cache.keys.shape[2]
            required = min(layer_cache.offset, layer_cache.max_size)
            if required > buf_len:
                logger.warning(
                    "Prefix cache has inconsistent RotatingKVCache state: "
                    "offset=%s max_size=%s buffer=%s",
                    layer_cache.offset,
                    layer_cache.max_size,
                    buf_len,
                )
                return False
        return True

    @classmethod
    def _can_rewind_prefix_cache(cls, cache_list, trim_by: int) -> bool:
        """Return whether every cache leaf retains the positions to rewind."""
        if trim_by <= 0:
            return True
        for cache in cls._cache_leaves(cache_list):
            keys = getattr(cache, "keys", None)
            offset = getattr(cache, "offset", None)
            if keys is None or offset is None or offset < trim_by:
                return False
            if isinstance(keys, (list, tuple)):
                return False
            is_trimmable = getattr(cache, "is_trimmable", None)
            if not callable(is_trimmable) or not is_trimmable():
                return False
        return True

    @classmethod
    def _rewind_prefix_cache(cls, cache_list, trim_by: int):
        """Clone and safely rewind every leaf, or return None to fail closed."""
        if not cls._can_rewind_prefix_cache(cache_list, trim_by):
            return None
        copied = cls._copy_prefix_cache(cache_list)
        if copied is None or trim_by <= 0:
            return copied

        # Use each cache implementation's own trim contract after cloning.
        # This preserves type-specific metadata such as ChunkedKVCache's
        # chunk_size/start_position instead of reconstructing a generic KV
        # wrapper. Verify the full rewind so a partially retained window cannot
        # be stored under a longer token key.
        for cache in cls._cache_leaves(copied):
            trim = getattr(cache, "trim", None)
            if not callable(trim) or trim(trim_by) != trim_by:
                return None
        return copied

    @classmethod
    def _needs_prefill_checkpoint(cls, cache_list) -> bool:
        """Return whether any cache leaf cannot be rewound after generation.

        Hybrid models such as Qwen3.5 mix ordinary KV caches with recurrent
        ``ArraysCache`` state.  The recurrent state is safe to snapshot and
        resume, but it cannot be rewound after output tokens have advanced it.
        Such models must therefore store their reusable prompt state while
        prefill is still at the cache-key boundary.
        """
        for cache in cls._cache_leaves(cache_list):
            is_trimmable = getattr(cache, "is_trimmable", None)
            if not callable(is_trimmable) or not is_trimmable():
                return True
        return False

    def _derive_request_rope_deltas(
        self, request: MLLMBatchRequest
    ) -> Optional[mx.array]:
        """Derive request-local mRoPE continuation state from the full prompt."""
        get_rope_index = getattr(type(self.language_model), "get_rope_index", None)
        if not callable(get_rope_index):
            return None
        input_ids = request.input_ids
        if input_ids is None:
            raise RuntimeError("cannot derive rope_deltas without input_ids")
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
        video_grid_thw = request.extra_kwargs.get("video_grid_thw")
        position_ids, rope_deltas = get_rope_index(
            self.language_model,
            input_ids,
            request.image_grid_thw,
            video_grid_thw,
            request.attention_mask,
        )
        if position_ids.ndim not in (2, 3):
            raise RuntimeError(
                f"position_ids must be rank 2 or 3, got rank {position_ids.ndim}"
            )
        if rope_deltas is None:
            return mx.zeros((input_ids.shape[0], 1), dtype=mx.int32)
        if rope_deltas.ndim == 0:
            rope_deltas = rope_deltas.reshape(1, 1)
        elif rope_deltas.ndim == 1:
            rope_deltas = rope_deltas[:, None]
        if rope_deltas.shape[0] != input_ids.shape[0]:
            raise RuntimeError(
                f"rope_deltas batch {rope_deltas.shape[0]} does not match "
                f"request batch {input_ids.shape[0]}"
            )
        request.prompt_position_ids = position_ids
        return rope_deltas

    @staticmethod
    def _language_model_kwargs(
        request: MLLMBatchRequest,
        position_start: Optional[int] = None,
        position_end: Optional[int] = None,
    ) -> Dict[str, Any]:
        rope_deltas = getattr(request, "rope_deltas", None)
        kwargs = {} if rope_deltas is None else {"rope_deltas": rope_deltas}
        position_ids = getattr(request, "prompt_position_ids", None)
        if (
            position_ids is not None
            and position_start is not None
            and position_end is not None
        ):
            if position_ids.ndim == 2:
                kwargs["position_ids"] = position_ids[:, position_start:position_end]
            else:
                kwargs["position_ids"] = position_ids[:, :, position_start:position_end]
        return kwargs

    @staticmethod
    def _batch_rope_deltas(
        requests: List[MLLMBatchRequest],
    ) -> Optional[mx.array]:
        # Sparse media prefill derives a continuation delta from the selected
        # tokens. Dense and text-only requests retain their full-prompt delta.
        deltas = []
        for request in requests:
            delta = getattr(request, "decode_rope_delta", None)
            if delta is None:
                delta = getattr(request, "rope_deltas", None)
            deltas.append(delta)
        if not deltas or all(delta is None for delta in deltas):
            return None
        if any(delta is None for delta in deltas):
            raise RuntimeError("Cannot batch mixed mRoPE and non-mRoPE requests")
        return mx.concatenate(deltas, axis=0)

    def _prefill_checkpoint_plan(self, input_ids, cache_list):
        """Return ``(token_count, key)`` for a non-rewindable prompt cache.

        (#183) The checkpoint sits at the end of the system prefix: the start
        of the first user turn, the prefix every new conversation on the same
        system prompt and tools shares. A non-rewindable entry (recurrent
        state, a wrapped sliding window) cannot be trimmed back to it, so
        without this cut a second session with a different first question
        reuses nothing (Inkling 2: every layer carries short-conv state).

        The cold request continues from a clone of the stored checkpoint, so
        a later hit replays exactly the computation the cold request ran.
        The full prompt state and its final logits are still stored after
        prefill, for exact re-sends and follow-up turns.
        """
        if self.prefix_cache is None or not self._needs_prefill_checkpoint(cache_list):
            return None, None
        token_ids = input_ids.reshape(-1).tolist()
        boundary = self._system_prefix_boundary(token_ids)
        if boundary is None or boundary >= len(token_ids):
            return None, None
        config = getattr(self.prefix_cache, "_config", None)
        if boundary < getattr(config, "min_prefix_tokens", 1):
            return None, None
        key = token_ids[:boundary]
        try:
            if key in self.prefix_cache:
                return None, None
        except TypeError:
            pass
        return boundary, key

    def _publish_prompt_after_hit(self, req, request_cache, last_logits) -> bool:
        """(#183) Store a hybrid prompt that resumed from a prefix hit.

        Same publication as the cold-miss branch (full prompt + raw last
        logits, cancellation-guarded); a no-op for rewindable caches, whose
        completion store already trims back to the prompt."""
        key = self._prefix_cache_key(req) if self.prefix_cache is not None else None
        if (
            key is None
            or not self._needs_prefill_checkpoint(request_cache)
            or not callable(getattr(self.prefix_cache, "prepare_store", None))
        ):
            return False
        entry = self.prefix_cache.prepare_store(
            key, request_cache, auxiliary={"last_logits": last_logits}
        )
        if entry is None:
            return False
        return self._publish_prefill_checkpoint(req.request_id, entry)

    def _system_prefix_boundary(self, token_ids: List[int]) -> Optional[int]:
        """(#183) Token index where the first user turn starts, or None.

        Families are tried in ``TEMPLATE_MARKERS`` order (the text path's
        collision-safety order); the first family with a marker past token 0
        wins, and its earliest marker hit ends the system prefix."""
        families = getattr(self, "_user_marker_ids", None)
        if families is None:
            families = self._user_marker_ids = self._encode_user_markers()
        for seqs in families:
            hits = [h for h in (_first_subsequence(token_ids, q) for q in seqs) if h]
            if hits:
                return min(hits)
        return None

    def _encode_user_markers(self) -> Tuple[Tuple[Tuple[int, ...], ...], ...]:
        """Token ids of each template family's turn markers (#183)."""
        from .system_kv import TEMPLATE_MARKERS

        processor = getattr(self, "processor", None)
        tokenizer = getattr(processor, "tokenizer", processor)
        # A marker that encodes as ordinary text (another family's marker on
        # this vocabulary) could match prose inside a system prompt; keep only
        # encodings that start with a special/added token when those are known.
        special: set = set()
        try:
            special.update(int(i) for i in getattr(tokenizer, "all_special_ids", ()))
            added = getattr(tokenizer, "get_added_vocab", None)
            if callable(added):
                special.update(int(i) for i in added().values())
        except Exception:
            special = set()
        families = []
        for _family, markers, _gen in TEMPLATE_MARKERS:
            seqs = []
            for marker in markers:
                try:
                    try:
                        ids = tokenizer.encode(marker, add_special_tokens=False)
                    except TypeError:
                        ids = tokenizer.encode(marker)
                except Exception:
                    continue
                if ids and (not special or int(ids[0]) in special):
                    seqs.append(tuple(int(i) for i in ids))
            if seqs:
                families.append(tuple(seqs))
        return tuple(families)

    def _publish_prefill_checkpoint(
        self, request_id: str, checkpoint_entry: Any
    ) -> bool:
        """Publish one checkpoint without racing cancellation ownership."""
        if checkpoint_entry is None:
            return False
        checkpoint_key = list(checkpoint_entry.tokens)
        checkpoint_state: Dict[str, Any] = {
            "key": checkpoint_key,
            "cancelled": False,
        }
        with self._prefix_checkpoint_lock:
            if request_id in self._aborted_request_ids:
                self._aborted_request_ids.discard(request_id)
                raise PrefillAbortedError(request_id)
            self._request_prefix_checkpoints[request_id] = checkpoint_state

        def _commit_allowed() -> bool:
            return (
                self._request_prefix_checkpoints.get(request_id) is checkpoint_state
                and not checkpoint_state["cancelled"]
            )

        stored = self.prefix_cache.commit_prepared(
            checkpoint_entry,
            evict_prefixes=False,
            commit_lock=self._prefix_checkpoint_lock,
            commit_guard=_commit_allowed,
        )

        with self._prefix_checkpoint_lock:
            current = self._request_prefix_checkpoints.get(request_id)
            if current is checkpoint_state:
                self._request_prefix_checkpoints.pop(request_id, None)
        if checkpoint_state["cancelled"]:
            self._aborted_request_ids.discard(request_id)
            raise PrefillAbortedError(request_id)
        return stored

    def _run_chunked_text_prefill(
        self, request: MLLMBatchRequest, cache: List[Any]
    ) -> mx.array:
        """
        Run prefill in chunks for text-only requests, reporting real progress.

        Processes input_ids in prefill_step_size chunks through the language
        model, updating ``_prefill_progress`` after each chunk so the status
        endpoint can report accurate prefill percentage.

        Returns:
            Logits from the last chunk (same contract as _run_vision_encoding).
        """
        input_ids = request.input_ids
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]

        total = input_ids.shape[1]
        step = self.prefill_step_size

        checkpoint_at, checkpoint_key = self._prefill_checkpoint_plan(input_ids, cache)

        # Short prompts without a required hybrid checkpoint can avoid the
        # chunk loop while retaining request-local mRoPE inputs.
        if total <= step and checkpoint_at is None:
            self._prefill_progress[request.request_id] = (total, total)
            output = self.language_model(
                input_ids,
                cache=cache,
                **self._language_model_kwargs(request, 0, total),
            )
            if request.request_id in self._aborted_request_ids:
                self._aborted_request_ids.discard(request.request_id)
                raise PrefillAbortedError(request.request_id)
            request.vision_encoded = True
            # Release preprocessed inputs after encoding (issue #442)
            self._release_preprocessed_inputs(request)
            if hasattr(output, "logits"):
                return output.logits
            return output

        if total > step or checkpoint_at is not None:
            logger.info(
                f"[chunked_prefill] Starting {request.request_id[:12]}: "
                f"{total} tokens, step={step}"
            )

        processed = 0
        chunk_count = 0
        output = None
        checkpoint_entry = None
        while processed < total:
            # Check for abort between chunks (client disconnect)
            if request.request_id in self._aborted_request_ids:
                self._aborted_request_ids.discard(request.request_id)
                logger.info(
                    f"[chunked_prefill] Aborted {request.request_id} at "
                    f"{processed}/{total} tokens"
                )
                raise PrefillAbortedError(request.request_id)

            end = min(processed + step, total)
            if checkpoint_at is not None and processed < checkpoint_at < end:
                end = checkpoint_at

            chunk = input_ids[:, processed:end]
            output = self.language_model(
                chunk,
                cache=cache,
                **self._language_model_kwargs(request, processed, end),
            )
            processed = end
            chunk_count += 1

            if checkpoint_at is not None and processed == checkpoint_at:
                # KVCache writes suffix tokens into preallocated arrays in
                # place. Materialize the active state before detaching it so
                # the cold continuation and the restored continuation start
                # from the same realized recurrent/KV state. Publish only
                # after the remaining prefill succeeds.
                _eval_prompt_cache(cache)
                checkpoint_snapshot = self._rewind_prefix_cache(cache, 0)
                if checkpoint_snapshot is not None:
                    checkpoint_entry = self.prefix_cache.prepare_store(
                        checkpoint_key, checkpoint_snapshot
                    )
                    if checkpoint_entry is not None:
                        continuation = self._clone_prefix_for_replay(
                            checkpoint_entry.cache
                        )
                        if continuation is None or not self._prepare_rotating_caches(
                            continuation
                        ):
                            checkpoint_entry = None
                        else:
                            cache[:] = continuation

            if processed == total:
                break

            # Eval ALL cache types to break the lazy graph between chunks.
            # ArraysCache (e.g. GatedDeltaNet) has .state; KVCache (full
            # attention) has .keys/.values. Hybrid models like Qwen3.5 use
            # both. Skipping either type lets the computation graph grow
            # across chunks → OOM on long prompts.
            _eval_prompt_cache(cache)
            self._prefill_progress[request.request_id] = (processed, total)

            # Log progress every 10 chunks so operators can see prefill
            # is progressing (not hanging) during long prompts.
            if chunk_count % 10 == 0:
                logger.info(
                    f"[chunked_prefill] {request.request_id[:12]}: "
                    f"chunk {chunk_count}, {processed}/{total} tokens"
                )

            # Release Metal buffer pool periodically.  Full-attention layers
            # produce attention score buffers that grow each chunk (1024 ×
            # growing_context).  Old smaller buffers can't be reused, so the
            # pool accumulates O(N²) memory without clearing.
            if chunk_count % 4 == 0:
                mx.clear_cache()
                # #48 mid-prefill relief: the whole batch prefill runs
                # inside ONE scheduler step, so a step-level hook alone is
                # blind exactly while the ramp builds.
                self.maybe_relieve_pressure()

        final_output = output.logits if hasattr(output, "logits") else output

        # A disconnect may arrive while the final suffix is executing.  Do
        # not let an aborted or failed prefill populate or evict shared cache
        # state merely because its checkpoint was reached.
        if checkpoint_entry is not None:
            # The final suffix forward is lazy. Complete both its logits and
            # cache-state writes before the publication guard can declare the
            # prompt checkpoint valid. Ordinary rewindable prefill retains its
            # existing lazy sampling path.
            _eval_prompt_cache(cache)
            mx.eval(final_output)
            self._publish_prefill_checkpoint(request.request_id, checkpoint_entry)
        elif request.request_id in self._aborted_request_ids:
            self._aborted_request_ids.discard(request.request_id)
            raise PrefillAbortedError(request.request_id)

        request.vision_encoded = True
        # Release preprocessed inputs after encoding (issue #442)
        self._release_preprocessed_inputs(request)
        self._prefill_progress[request.request_id] = (total, total)

        if chunk_count > 1:
            logger.info(
                f"[chunked_prefill] Completed {request.request_id[:12]}: "
                f"{total} tokens in {chunk_count} chunks"
            )

        return final_output

    def _run_vision_encoding(
        self, request: MLLMBatchRequest, cache: Optional[List[Any]] = None
    ) -> mx.array:
        """
        Run the initial VLM forward pass to encode vision and get first logits.

        This runs the full VLM model (vision + language) on the prompt,
        which encodes the images and fills the provided KV cache.

        Args:
            request: Preprocessed request with input_ids and pixel_values
            cache: KV cache list for the language model. If provided, the
                   language model writes its KV state directly into this cache
                   during the forward pass.

        Returns:
            Logits from the forward pass
        """
        # Build model call kwargs
        kwargs = dict(request.extra_kwargs)

        if request.pixel_values is not None:
            kwargs["pixel_values"] = request.pixel_values
        if request.attention_mask is not None:
            kwargs["attention_mask"] = request.attention_mask
        if request.image_grid_thw is not None:
            kwargs["image_grid_thw"] = request.image_grid_thw

        # Run full VLM forward pass with cache.
        # The VLM passes cache= through to self.language_model(),
        # so the language model writes KV state directly into our cache.
        input_ids = request.input_ids
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]

        # #48 bracket: the vision encode is ATOMIC (vision tower + full-
        # length language transients in one forward, no chunk boundary for
        # a hook to fire on) — the only control point is before it starts.
        # Don't launch the ramp into an allocator already near the
        # watermark; drop what relief can drop first.
        self.maybe_relieve_pressure()

        if self._model_call_takes_mask:
            kwargs.setdefault("mask", None)
        output = self.model(input_ids, cache=cache, **kwargs)
        request.vision_encoded = True

        # Release preprocessed vision inputs now that they have been encoded
        # into the KV cache.  pixel_values can be hundreds of MB for multi-
        # image requests; holding them pins Metal buffers for the entire
        # generation duration (issue #442).
        self._release_preprocessed_inputs(request)

        # Post-encode: return the ramp's transient buffers to Metal before
        # the next row's encode stacks on top of them.
        mx.clear_cache()

        # Handle LanguageModelOutput or plain tensor
        if hasattr(output, "logits"):
            return output.logits
        return output

    @staticmethod
    def _release_preprocessed_inputs(request: MLLMBatchRequest) -> None:
        """Release request-local media tensors after prefill has consumed them."""
        request.pixel_values = None
        request.attention_mask = None
        request.image_grid_thw = None
        request.extra_kwargs.clear()

    def _record_specprefill_outcome(
        self,
        request: MLLMBatchRequest,
        *,
        requested: bool,
        engaged: bool,
        reason: str,
        original_tokens: int,
        selected_tokens: int = 0,
    ) -> None:
        """Attach stable diagnostics and update aggregate SpecPrefill counters."""
        identity = model_identity(self.model)
        request.specprefill_outcome = SpecPrefillOutcome(
            requested=requested,
            engaged=engaged,
            reason=reason,
            model_module=identity.model_module,
            language_module=identity.language_module,
            model_type=identity.model_type,
            original_tokens=original_tokens,
            selected_tokens=selected_tokens,
        )
        self._specprefill_stats["decisions"] += 1
        if engaged:
            self._specprefill_stats["engaged"] += 1
            self._specprefill_stats["original_tokens"] += original_tokens
            self._specprefill_stats["selected_tokens"] += selected_tokens
        else:
            self._specprefill_stats["fallbacks"] += 1
            bypass_counts = self._specprefill_stats["bypass_counts"]
            bypass_counts[reason] = bypass_counts.get(reason, 0) + 1

    def _resolved_specprefill_config(
        self, request: MLLMBatchRequest
    ) -> tuple[SpecPrefillRequestConfig, bool]:
        """Resolve request overrides without losing threshold semantics."""
        overrides = request.specprefill_config or SpecPrefillRequestConfig()
        requested = (
            overrides.enabled
            if overrides.enabled is not None
            else self.specprefill_enabled
        )
        return (
            SpecPrefillRequestConfig(
                enabled=overrides.enabled,
                keep_pct=(
                    overrides.keep_pct
                    if overrides.keep_pct is not None
                    else self.specprefill_keep_pct
                ),
                backbone_pct=(
                    overrides.backbone_pct
                    if overrides.backbone_pct is not None
                    else self.specprefill_backbone_pct
                ),
            ),
            requested,
        )

    def _specprefill_eligibility_reason(
        self,
        request: MLLMBatchRequest,
        config: SpecPrefillRequestConfig,
        requested: bool,
    ) -> Optional[str]:
        if not requested:
            return (
                "disabled_by_request"
                if config.enabled is False
                else "disabled_by_server"
            )
        if self.specprefill_runtime_reason is not None:
            return self.specprefill_runtime_reason
        if self._mtp_runtime_implementation == "native_target_head":
            return "mtp_incompatible"
        if (
            self._mtp_runtime_implementation == "external_assistant"
            and request.mllm_draft
        ):
            return "mtp_incompatible"
        return request_eligibility_reason(
            self.model,
            self.specprefill_draft_model,
            request,
            config,
            threshold=self.specprefill_threshold,
        )

    def _try_media_specprefill(
        self,
        request: MLLMBatchRequest,
        cache: List[Any],
    ) -> Tuple[Optional[mx.array], bool]:
        """Return sparse logits and whether dense fallback needs a fresh cache."""
        config, requested = self._resolved_specprefill_config(request)
        original_tokens = (
            int(request.input_ids.size) if request.input_ids is not None else 0
        )
        reason = self._specprefill_eligibility_reason(request, config, requested)
        if reason is not None:
            self._record_specprefill_outcome(
                request,
                requested=requested,
                engaged=False,
                reason=reason,
                original_tokens=original_tokens,
            )
            return None, False

        def _cancel_check() -> None:
            if request.request_id in self._aborted_request_ids:
                self._aborted_request_ids.discard(request.request_id)
                raise PrefillAbortedError(request.request_id)

        try:
            logits, decode_rope_delta, selected_tokens = run_media_specprefill(
                self.model,
                self.language_model,
                self.specprefill_draft_model,
                request,
                cache,
                keep_pct=config.keep_pct,
                backbone_pct=config.backbone_pct,
                step_size=self.prefill_step_size,
                cancel_check=_cancel_check,
            )
            if selected_tokens >= original_tokens:
                self._record_specprefill_outcome(
                    request,
                    requested=requested,
                    engaged=False,
                    reason="selection_not_sparse",
                    original_tokens=original_tokens,
                    selected_tokens=selected_tokens,
                )
                return None, False
        except PrefillAbortedError:
            raise
        except Exception as exc:
            logger.warning(
                "Media SpecPrefill failed for %s; using dense VLM prefill: %s: %s",
                request.request_id,
                type(exc).__name__,
                exc,
            )
            self._record_specprefill_outcome(
                request,
                requested=requested,
                engaged=False,
                reason="sparse_prefill_failed",
                original_tokens=original_tokens,
            )
            return None, True

        request.decode_rope_delta = decode_rope_delta
        request.vision_encoded = True
        self._release_preprocessed_inputs(request)
        self._prefill_progress[request.request_id] = (
            original_tokens,
            original_tokens,
        )
        self._record_specprefill_outcome(
            request,
            requested=requested,
            engaged=True,
            reason="engaged",
            original_tokens=original_tokens,
            selected_tokens=selected_tokens,
        )
        logger.info(
            "Media SpecPrefill engaged for %s: selected=%d/%d",
            request.request_id,
            selected_tokens,
            original_tokens,
        )
        return logits, False

    def _capture_dense_rope_delta(self, request: MLLMBatchRequest) -> None:
        """Capture request-local Qwen MRoPE state before another prefill mutates it."""
        if capability_reason(self.model) is None:
            request.decode_rope_delta = getattr(
                self.language_model, "_rope_deltas", None
            )

    def _process_prompts(self, requests: List[MLLMBatchRequest]) -> MLLMBatch:
        """
        Process a batch of requests through vision encoding and initial prefill.

        For MLLM, this is more complex than LLM:
        1. Preprocess each request (tokenize, process images)
        2. Run vision encoding per-request with individual KVCache objects
        3. Merge individual caches into a BatchKVCache for generation

        Args:
            requests: Requests to process

        Returns:
            MLLMBatch ready for generation
        """
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        tic = time.perf_counter()

        # Preprocess all requests (per-request error handling)
        failed_requests = []
        for req in requests:
            try:
                self._preprocess_request(req)
                req.rope_deltas = self._derive_request_rope_deltas(req)
            except Exception as e:
                logger.error(
                    f"Failed to preprocess request {req.request_id}: "
                    f"{type(e).__name__}: {e}"
                )
                failed_requests.append((req, _error_kind_for(e)))

        # Remove failed requests from batch and create error responses
        if failed_requests:
            for req, kind in failed_requests:
                requests.remove(req)
                self._pending_error_responses.append(
                    MLLMBatchResponse(
                        uid=req.uid,
                        request_id=req.request_id,
                        token=0,
                        logprobs=mx.zeros(1),
                        finish_reason="error",
                        specprefill_outcome=req.specprefill_outcome,
                        error_kind=kind,
                    )
                )

        if not requests:
            # All requests failed
            return None

        logits_processors_by_request: dict[str, Optional[List[Callable]]] = {}
        samplers_by_request: dict[str, Optional[Callable]] = {}
        for req in requests:
            need_rep = req.repetition_penalty and req.repetition_penalty != 1.0
            need_pres = req.presence_penalty and req.presence_penalty != 0.0
            combined: List[Callable] = []
            if need_rep or need_pres:
                lp_kwargs = {}
                if need_rep:
                    lp_kwargs["repetition_penalty"] = req.repetition_penalty
                if need_pres:
                    lp_kwargs["presence_penalty"] = req.presence_penalty
                combined.extend(make_logits_processors(**lp_kwargs))
                logger.info(
                    f"[sampling] request={req.request_id[:12]} "
                    f"rep_penalty={req.repetition_penalty} "
                    f"pres_penalty={req.presence_penalty}"
                )
            if req.logits_processors:
                combined.extend(req.logits_processors)
                logger.info(
                    f"[sampling] request={req.request_id[:12]} "
                    f"extra_logits_processors={len(req.logits_processors)}"
                )
            logits_processors_by_request[req.request_id] = combined or None

            samplers_by_request[req.request_id] = make_sampler(
                temp=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                min_p=req.min_p,
            )
            logger.info(
                f"[sampling] request={req.request_id[:12]} "
                f"temp={req.temperature} top_p={req.top_p} "
                f"top_k={req.top_k} min_p={req.min_p}"
            )

        def _sample_first_token(req: MLLMBatchRequest, logits: mx.array):
            sample_logits = logits
            processors = logits_processors_by_request.get(req.request_id)
            if processors:
                # Processors may mutate their input; preserve reusable prompt logits.
                sample_logits = logits + 0
                empty_tokens = mx.array([], dtype=mx.uint32)
                for processor in processors:
                    sample_logits = processor(empty_tokens, sample_logits)

            logprobs = sample_logits - mx.logsumexp(
                sample_logits, axis=-1, keepdims=True
            )
            sampler = samplers_by_request.get(req.request_id) or self.sampler
            sampled = sampler(logprobs)
            mx.eval(sampled, logprobs)
            return sampled, logprobs

        total_prompt_tokens = sum(
            req.input_ids.size if req.input_ids is not None else 1 for req in requests
        )
        self._stats.prompt_tokens += total_prompt_tokens

        # Log large prompts for monitoring (was previously a hard check that
        # caused infinite retry loops when requests exceeded the limit).
        max_batch_tokens = self.prefill_step_size * len(requests)
        if total_prompt_tokens > max_batch_tokens:
            logger.warning(
                f"Large batch prefill: {total_prompt_tokens} tokens "
                f"(step_size={self.prefill_step_size}, requests={len(requests)}). "
                f"Processing may be slow."
            )

        # Run vision encoding for each request with its own KVCache.
        # Vision encoding cannot be batched because each request may have
        # different images/pixel values. We pass a per-request KVCache to
        # the VLM so the language model writes its KV state directly into it.
        #
        # For text-only requests, we check the prefix cache first. If there's
        # a hit, we skip the full VLM forward and run only the language model
        # on the remaining (uncached) tokens.
        first_tokens = []
        all_logprobs = []
        per_request_caches = []

        aborted_requests = []
        for req in requests:
            try:
                # Check abort before starting prefill
                if req.request_id in self._aborted_request_ids:
                    self._aborted_request_ids.discard(req.request_id)
                    raise PrefillAbortedError(req.request_id)

                # Media state is not represented in the token-only cache key,
                # and supported Qwen routes also need request-local MRoPE
                # deltas. Shared prefix state is text-only (see the helper).
                cached_kv, remaining_ids, cached_last_logits = (
                    self._prefix_cache_lookup(req)
                )

                prepared_cache = None
                if cached_kv is not None and cached_last_logits is not None:
                    prepared_cache = self._clone_prefix_for_replay(cached_kv)
                    if prepared_cache is None or not self._prepare_rotating_caches(
                        prepared_cache
                    ):
                        cached_kv = None
                        cached_last_logits = None
                        prepared_cache = None
                elif cached_kv is not None and remaining_ids:
                    prepared_cache = self._clone_prefix_for_replay(cached_kv)
                    if prepared_cache is None or not self._prepare_rotating_caches(
                        prepared_cache
                    ):
                        logger.warning(
                            "Prefix cache hit for %s has unsupported or inconsistent "
                            "cache state — falling through to full prefill",
                            req.request_id,
                        )
                        cached_kv = None
                        remaining_ids = None
                        prepared_cache = None
                elif cached_kv is not None and not remaining_ids:
                    isolated_cache = self._clone_prefix_for_replay(cached_kv)
                    prepared_cache = (
                        None
                        if isolated_cache is None
                        else self._rewind_prefix_cache(isolated_cache, 1)
                    )
                    if prepared_cache is None:
                        logger.debug(
                            "Prefix cache exact hit for %s cannot be rewound "
                            "safely — falling through to full prefill",
                            req.request_id,
                        )
                        cached_kv = None

                if cached_kv is not None and cached_last_logits is not None:
                    request_cache = prepared_cache
                    last_logits = cached_last_logits
                    sampled, logprobs = _sample_first_token(req, last_logits)
                    first_tokens.append(sampled.item())
                    all_logprobs.append(logprobs.squeeze(0))
                    per_request_caches.append(request_cache)
                    req.vision_encoded = True
                    prompt_len = int(req.input_ids.size)
                    req.cached_tokens = prompt_len
                    self._prefill_progress[req.request_id] = (
                        prompt_len,
                        prompt_len,
                    )
                elif cached_kv is not None and remaining_ids:
                    # Prefix/LCP match — run language model on remaining tokens.
                    # The prepared cache is an isolated recursive copy.
                    request_cache = prepared_cache
                    remaining = mx.array(remaining_ids)[None, :]
                    cached_count = req.input_ids.size - len(remaining_ids)
                    req.cached_tokens = int(cached_count)
                    total_tokens = req.input_ids.size
                    remaining_count = len(remaining_ids)

                    with mx.stream(MLLMBatchGenerator._stream):
                        step = self.prefill_step_size
                        if remaining_count <= step:
                            # Short remaining — process in one shot
                            self._prefill_progress[req.request_id] = (
                                total_tokens,
                                total_tokens,
                            )
                            logits = self.language_model(
                                remaining,
                                cache=request_cache,
                                **self._language_model_kwargs(
                                    req, cached_count, total_tokens
                                ),
                            )
                        else:
                            # Chunked prefill on remaining tokens
                            self._prefill_progress[req.request_id] = (
                                cached_count,
                                total_tokens,
                            )
                            processed = 0
                            chunk_count = 0
                            while processed + step < remaining_count:
                                # Check for abort between chunks
                                if req.request_id in self._aborted_request_ids:
                                    self._aborted_request_ids.discard(req.request_id)
                                    logger.info(
                                        f"[chunked_prefill] Aborted {req.request_id} "
                                        f"at {cached_count + processed}/{total_tokens} tokens"
                                    )
                                    raise PrefillAbortedError(req.request_id)

                                chunk = remaining[:, processed : processed + step]
                                self.language_model(
                                    chunk,
                                    cache=request_cache,
                                    **self._language_model_kwargs(
                                        req,
                                        cached_count + processed,
                                        cached_count + processed + chunk.shape[1],
                                    ),
                                )
                                # Eval ALL cache types (see _run_chunked_text_prefill)
                                _eval_prompt_cache(request_cache)
                                processed += step
                                chunk_count += 1
                                self._prefill_progress[req.request_id] = (
                                    cached_count + processed,
                                    total_tokens,
                                )
                                if chunk_count % 4 == 0:
                                    mx.clear_cache()
                                    # #48 mid-prefill relief (see
                                    # _run_chunked_text_prefill).
                                    self.maybe_relieve_pressure()
                            # Last chunk — return logits
                            remaining = remaining[:, processed:]
                            logits = self.language_model(
                                remaining,
                                cache=request_cache,
                                **self._language_model_kwargs(
                                    req,
                                    cached_count + processed,
                                    total_tokens,
                                ),
                            )
                            self._prefill_progress[req.request_id] = (
                                total_tokens,
                                total_tokens,
                            )

                        if hasattr(logits, "logits"):
                            logits = logits.logits

                        last_logits = _detached_last_row(logits)
                        logits = None  # (#105) not held across the next row's prefill

                        sampled, logprobs = _sample_first_token(req, last_logits)

                        # (#183) A hybrid cache cannot be rewound after
                        # generation, so the completion store skips it: store
                        # the extended prompt now, as the miss branch does, or
                        # the next turn falls back to the entry restored here.
                        self._publish_prompt_after_hit(req, request_cache, last_logits)

                        first_tokens.append(sampled.item())
                        all_logprobs.append(logprobs.squeeze(0))

                    per_request_caches.append(request_cache)
                    req.vision_encoded = True
                    logger.debug(
                        f"Prefix cache hit for {req.request_id}: "
                        f"cached={cached_count}, "
                        f"remaining={remaining_count}"
                    )

                elif cached_kv is not None and not remaining_ids:
                    # Exact/supersequence match — cache has all prompt tokens,
                    # but we still need logits for the last position.
                    # Trim by 1 so re-running the last token produces correct
                    # logits for the next-token prediction.
                    # The prepared cache is a safe recursive one-token rewind.
                    request_cache = prepared_cache
                    last_token = req.input_ids[:, -1:]
                    total_tokens = req.input_ids.size
                    req.cached_tokens = int(total_tokens) - 1
                    self._prefill_progress[req.request_id] = (
                        total_tokens,
                        total_tokens,
                    )

                    with mx.stream(MLLMBatchGenerator._stream):
                        logits = self.language_model(
                            last_token,
                            cache=request_cache,
                            **self._language_model_kwargs(
                                req, total_tokens - 1, total_tokens
                            ),
                        )
                        if hasattr(logits, "logits"):
                            logits = logits.logits

                        last_logits = logits[:, -1, :]

                        sampled, logprobs = _sample_first_token(req, last_logits)

                        first_tokens.append(sampled.item())
                        all_logprobs.append(logprobs.squeeze(0))

                    per_request_caches.append(request_cache)
                    req.vision_encoded = True
                    logger.debug(
                        f"Prefix cache exact hit for {req.request_id}: "
                        f"all {total_tokens} tokens cached"
                    )

                else:
                    # Cache miss — full forward pass
                    request_cache = make_prompt_cache(
                        self.language_model,
                        max_kv_size=self.max_kv_size or None,
                    )

                    with mx.stream(MLLMBatchGenerator._stream):
                        # Text-only: chunked prefill with real progress tracking
                        # Multimodal: atomic VLM forward (vision encoder needs full input)
                        if req.is_text_only:
                            logits = self._run_chunked_text_prefill(
                                req, cache=request_cache
                            )
                        else:
                            _, specprefill_requested = (
                                self._resolved_specprefill_config(req)
                            )
                            logits = None
                            needs_fresh_cache = False
                            if specprefill_requested:
                                logits, needs_fresh_cache = self._try_media_specprefill(
                                    req, request_cache
                                )
                            if logits is None:
                                # Only a failed sparse target execution may
                                # have advanced this cache. Ineligible and
                                # non-sparse decisions reuse the untouched one.
                                if needs_fresh_cache:
                                    request_cache = make_prompt_cache(
                                        self.language_model,
                                        max_kv_size=self.max_kv_size or None,
                                    )
                                logits = self._run_vision_encoding(
                                    req, cache=request_cache
                                )
                                self._capture_dense_rope_delta(req)

                        # Extract last token logits
                        last_logits = _detached_last_row(logits)
                        # (#105) The full forward output must not stay referenced through
                        # cache admission below or the next row's prefill.
                        logits = None

                        # Keep the cold request's first-token path identical
                        # whether or not a prompt snapshot will be published.
                        # prepare_store() materializes a detached cache-wide
                        # copy, so sampling must complete before that barrier.
                        sampled, logprobs = _sample_first_token(req, last_logits)

                        checkpoint_key = (
                            self._prefix_cache_key(req)
                            if self.prefix_cache is not None
                            else None
                        )
                        if (
                            checkpoint_key is not None
                            and self._needs_prefill_checkpoint(request_cache)
                            and callable(
                                getattr(self.prefix_cache, "prepare_store", None)
                            )
                        ):
                            entry = self.prefix_cache.prepare_store(
                                checkpoint_key,
                                request_cache,
                                auxiliary={"last_logits": last_logits},
                            )
                            if entry is not None:
                                self._publish_prefill_checkpoint(req.request_id, entry)

                        first_tokens.append(sampled.item())
                        all_logprobs.append(logprobs.squeeze(0))

                    per_request_caches.append(request_cache)

            except PrefillAbortedError:
                aborted_requests.append(req)
                self._discard_prefill_checkpoint(req.request_id)
                self._prefill_progress.pop(req.request_id, None)
                self._pending_error_responses.append(
                    MLLMBatchResponse(
                        uid=req.uid,
                        request_id=req.request_id,
                        token=0,
                        logprobs=mx.zeros(1),
                        finish_reason="abort",
                        specprefill_outcome=req.specprefill_outcome,
                    )
                )

        # Remove aborted requests — they have no entries in the parallel
        # lists (first_tokens, all_logprobs, per_request_caches)
        if aborted_requests:
            for req in aborted_requests:
                requests.remove(req)
            mx.clear_cache()
            if not requests:
                return None

        # Merge per-request caches into batched caches.
        # Both KVCache.merge() and ArraysCache.merge() produce batch-aware
        # caches that support filter/extend/extract for continuous batching.
        #
        # Fix: RotatingKVCache._update_concat does NOT trim on first call —
        # if prompt length > max_size, the buffer grows beyond max_size.
        # BatchRotatingKVCache.merge() then hits a shape mismatch when
        # copying via _temporal_order (full buffer) into a max_size slice.
        # Trim buffer to max_size before merging.
        from mlx_lm.models.cache import RotatingKVCache

        for rc in per_request_caches:
            if not self._prepare_rotating_caches(rc):
                raise RuntimeError("Cannot merge inconsistent rotating cache state")
            for layer_cache in rc:
                if isinstance(layer_cache, RotatingKVCache):
                    if layer_cache.keys is not None:
                        # Normalize wrapped rotating cache for merge:
                        # after rotation _idx wraps around but merge()
                        # expects _idx == actual buffer size.
                        # Use keys.shape[2] (actual entries) NOT size()
                        # which can be inconsistent after prefix cache trim
                        # (size() = min(offset, max_size) but buffer may
                        # have fewer entries when trimmed).
                        actual_buf = layer_cache.keys.shape[2]
                        if layer_cache._idx != actual_buf and actual_buf > 0:
                            layer_cache.keys = layer_cache._temporal_order(
                                layer_cache.keys
                            )
                            layer_cache.values = layer_cache._temporal_order(
                                layer_cache.values
                            )
                            layer_cache._idx = actual_buf

        try:
            batch_cache = [
                per_request_caches[0][layer_idx].merge(
                    [c[layer_idx] for c in per_request_caches]
                )
                for layer_idx in range(len(per_request_caches[0]))
            ]
        except Exception as e:
            sample_type = type(per_request_caches[0][0]).__name__
            logger.error(
                f"Failed to merge per-request caches ({sample_type}): "
                f"{type(e).__name__}: {e}"
            )
            raise

        # Create initial y (first generated tokens)
        y = mx.array(first_tokens)

        batch_logits_processors = [
            logits_processors_by_request.get(req.request_id) for req in requests
        ]
        has_any_lp = any(batch_logits_processors)
        batch_samplers = [samplers_by_request.get(req.request_id) for req in requests]
        has_any_sampler = any(batch_samplers)
        decode_rope_deltas = None
        if any(req.decode_rope_delta is not None for req in requests):
            template = next(
                req.decode_rope_delta
                for req in requests
                if req.decode_rope_delta is not None
            )
            decode_rope_deltas = mx.concatenate(
                [
                    (
                        req.decode_rope_delta
                        if req.decode_rope_delta is not None
                        else mx.zeros((1, 1), dtype=template.dtype)
                    )
                    for req in requests
                ],
                axis=0,
            )

        self._stats.prompt_time += time.perf_counter() - tic

        # Release preprocessed vision inputs for all requests now that
        # they have been encoded into the batch KV cache.  pixel_values,
        # input_ids, etc. can be hundreds of MB per request; holding them
        # for the entire generation duration pins Metal buffers (issue #442).
        for req in requests:
            self._release_preprocessed_inputs(req)
            req.prompt_position_ids = None

        return MLLMBatch(
            uids=[req.uid for req in requests],
            request_ids=[req.request_id for req in requests],
            y=y,
            logprobs=all_logprobs,
            max_tokens=[req.max_tokens for req in requests],
            num_tokens=[0] * len(requests),
            cache=batch_cache,
            requests=requests,
            logits_processors=batch_logits_processors if has_any_lp else None,
            samplers=batch_samplers if has_any_sampler else None,
            decode_rope_deltas=decode_rope_deltas,
        )

    # ------------------------------------------------------------------
    # Memory-pressure relief (#48/#53 discipline on the MLLM branch)
    # ------------------------------------------------------------------

    def _pressure_drop_lru(self) -> bool:
        """Drop one cache entry under pressure; False when nothing left.

        Order: prefix-cache LRU entries first (an attached SSD tier spills
        them instead of discarding), then the vision embedding cache in
        one shot. Both are pure caches — dropping costs a re-prefill /
        re-encode, against the uncatchable Metal SIGABRT relief prevents.
        """
        prefix_cache = self.prefix_cache
        if prefix_cache is not None:
            entries = getattr(prefix_cache, "_entries", None)
            if entries:
                before = len(entries)
                prefix_cache._evict_lru()
                if len(entries) < before:
                    return True
        vision_cache = getattr(self, "vision_cache", None)
        if vision_cache is not None:
            caches = (
                getattr(vision_cache, "_pixel_cache", None),
                getattr(vision_cache, "_pixel_only_cache", None),
                getattr(vision_cache, "_encoding_cache", None),
            )
            if any(caches):
                vision_cache.clear()
                return True
        return False

    def _select_prefill_batch(
        self, candidates: List[MLLMBatchRequest]
    ) -> Tuple[List[MLLMBatchRequest], int]:
        """Admission for a new prefill batch; returns ``(selected,
        deferred_hot_count)``.

        FCFS with two constraints on media rows (each one is an ATOMIC
        vision encode — full VLM forward, unbounded transients):

        - at most ``prefill_batch_size`` media rows per batch start
          (previously dead config: all 16 queue slots could stack
          back-to-back atomic encodes in one step);
        - none co-admitted while the allocator sits over the watermark
          (``should_defer_cobatch`` spirit; inert when the env is unset).

        The head of the queue is ALWAYS admitted — pressure or budget can
        never starve the queue (the LLM branch's "solo requests are never
        deferred" rule). Text rows are unconstrained. Deferred rows stay
        queued in place for the next step.
        """
        if not candidates:
            return [], 0
        # getattr: upstream's guard tests build generators via __new__ and
        # set only the attributes they exercise, so the fork's
        # pressure/budget state can legitimately be absent.
        pressure = getattr(self, "_pressure", None)
        hot = pressure.under_pressure() if pressure is not None else False
        media_budget = max(1, int(getattr(self, "prefill_batch_size", 0) or 1))
        selected: List[MLLMBatchRequest] = []
        media_taken = 0
        deferred_hot = 0
        for i, req in enumerate(candidates):
            if not req.has_media:
                selected.append(req)
                continue
            if i == 0:
                # Progress guarantee: the head request always runs.
                selected.append(req)
                media_taken += 1
                continue
            if hot:
                deferred_hot += 1
                continue
            if media_taken >= media_budget:
                continue
            selected.append(req)
            media_taken += 1
        return selected, deferred_hot

    def maybe_relieve_pressure(self) -> int:
        """#48-style relief pass; returns entries evicted. Inert when the
        watermark env is unset. Called at the scheduler step head, on the
        chunked-prefill clear cadence, and before each atomic vision
        encode (the unchunkable ramp — the only control point is before
        it starts)."""

        def _count_clear() -> None:
            self.pressure_cache_clears += 1

        _, evicted = self._pressure.relieve(
            self._pressure_drop_lru,
            log_label="mllm_batch_generator",
            on_cache_clear=_count_clear,
        )
        self.pressure_evictions += evicted
        return evicted

    def _step(
        self,
        input_tokens: mx.array,
        cache: List[Any],
        logits_processors: Optional[List[Optional[List[Callable]]]] = None,
        output_tokens: Optional[List[List[int]]] = None,
        samplers: Optional[List[Optional[Callable]]] = None,
        rope_deltas: Optional[mx.array] = None,
    ) -> Tuple[mx.array, List[mx.array]]:
        """
        Run one generation step through the language model.

        Args:
            input_tokens: Input tokens [batch_size, 1] or [batch_size]
            cache: BatchKVCache for the language model
            logits_processors: Per-request logits processors (e.g. repetition penalty)
            output_tokens: Per-request generated tokens so far (needed by processors)
            samplers: Per-request sampler functions (for top_k/min_p)

        Returns:
            Tuple of (sampled tokens, logprobs list)
        """
        # Ensure correct shape
        if input_tokens.ndim == 1:
            input_tokens = input_tokens[:, None]

        # Run language model only (not full VLM). Supported Qwen media models
        # require request-local MRoPE deltas during every decode step.
        model_kwargs = {}
        if rope_deltas is not None:
            model_kwargs["rope_deltas"] = rope_deltas
        elif (
            self.active_batch is not None
            and self.active_batch.decode_rope_deltas is not None
            and len(self.active_batch) == int(input_tokens.shape[0])
        ):
            model_kwargs["rope_deltas"] = self.active_batch.decode_rope_deltas
        output = self.language_model(input_tokens, cache=cache, **model_kwargs)

        # Handle LanguageModelOutput or plain tensor
        if hasattr(output, "logits"):
            logits = output.logits
        else:
            logits = output

        logits = logits[:, -1, :]

        # Apply per-request logits processors (repetition penalty etc.)
        if logits_processors and output_tokens and any(logits_processors):
            processed_logits = []
            for e in range(logits.shape[0]):
                sample_logits = logits[e : e + 1]
                if logits_processors[e]:
                    # ``output_tokens[e]`` already contains all generated
                    # tokens including the current step's input token (built
                    # by the caller as ``req.output_tokens + [token]``).
                    full_context = output_tokens[e]
                    for processor in logits_processors[e]:
                        sample_logits = processor(mx.array(full_context), sample_logits)
                processed_logits.append(sample_logits)
            logits = mx.concatenate(processed_logits, axis=0)

        # Sample — per-request samplers for top_k/min_p support
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        if samplers and any(samplers):
            sampled_list = []
            for e in range(logprobs.shape[0]):
                s = samplers[e] if samplers[e] else self.sampler
                sampled_list.append(s(logprobs[e : e + 1]))
            sampled = mx.concatenate(sampled_list, axis=0)
        else:
            sampled = self.sampler(logprobs)

        return sampled, list(logprobs)

    def _next(self) -> List[MLLMBatchResponse]:
        """
        Internal next() implementation.

        Returns:
            List of MLLMBatchResponse for this step
        """
        tic = time.perf_counter()

        prompt_processing = False
        batch = self.active_batch
        num_active = len(batch) if batch else 0

        # Only start a new batch when there is no active batch generating.
        # Per-request KV caches are created during vision encoding and then
        # merged into a single BatchKVCache. Merging into an active batch
        # mid-generation would cause shape mismatches in attention layers,
        # so queued requests wait until the current batch finishes.
        # Exception: text-only requests can be extended into an active batch
        # via the elif branch below (they skip vision encoding entirely).
        if num_active == 0:
            # Two complementary filters, composed: upstream's compatibility
            # filter (media shape) first, then the fork's admission-seat gate
            # (#952dca5), which also defers hot-vision rows.
            candidates = self._compatible_pending_requests(
                self.unprocessed_requests, self.completion_batch_size
            )
            requests, deferred_hot = self._select_prefill_batch(candidates)
            if deferred_hot:
                self.vision_encodes_deferred += deferred_hot

            if len(requests) == 0:
                self.active_batch = None
                return []

            # Consume by uid, not by count — deferred media rows stay
            # queued in place for the next step.
            selected_uids = {r.uid for r in requests}
            try:
                # selected_uids is captured above, before _process_prompts
                # mutates `requests` in place via .remove() for failed items —
                # same guarantee upstream's local requested_uids provided.
                new_batch = self._process_prompts(requests)
                self.unprocessed_requests = [
                    r for r in self.unprocessed_requests if r.uid not in selected_uids
                ]
                self.active_batch = new_batch
                prompt_processing = True
            except Exception as e:
                logger.error(
                    f"Failed to process batch of {len(requests)} prompts: "
                    f"{type(e).__name__}: {e}",
                    exc_info=True,
                )
                # Remove failed requests to avoid infinite retry loop
                self.unprocessed_requests = [
                    r for r in self.unprocessed_requests if r.uid not in selected_uids
                ]
                for req in requests:
                    self._discard_prefill_checkpoint(req.request_id)
                    self._pending_error_responses.append(
                        MLLMBatchResponse(
                            uid=req.uid,
                            request_id=req.request_id,
                            token=0,
                            logprobs=mx.zeros(1),
                            finish_reason="error",
                            specprefill_outcome=req.specprefill_outcome,
                        )
                    )

        # Mid-batch extend: text-only requests can join an active batch
        # without vision encoding (no shape mismatch risk).
        elif self.unprocessed_requests and getattr(
            self, "_allow_mid_batch_extend", True
        ):
            # `has_media` (not images/videos) — audio counts as media, else an
            # audio-only request joins the batch without encoding.
            text_only = self._compatible_pending_requests(
                [r for r in self.unprocessed_requests if not r.has_media],
                self.completion_batch_size,
            )

            if text_only:
                try:
                    # Capture UIDs before _process_prompts modifies
                    # text_only in-place via .remove() for failed items.
                    all_uids = {r.uid for r in text_only}
                    new_batch = self._process_prompts(text_only)
                    # Remove ALL requested (both successful and failed)
                    self.unprocessed_requests = [
                        r for r in self.unprocessed_requests if r.uid not in all_uids
                    ]
                    if new_batch is not None:
                        batch.extend(new_batch)
                    prompt_processing = True
                except Exception as e:
                    logger.warning(
                        f"Failed to extend batch with text-only requests: "
                        f"{type(e).__name__}: {e}"
                    )
                    # Remove failed requests to avoid infinite retry loop
                    processed_uids = {r.uid for r in text_only}
                    self.unprocessed_requests = [
                        r
                        for r in self.unprocessed_requests
                        if r.uid not in processed_uids
                    ]
                    for req in text_only:
                        self._discard_prefill_checkpoint(req.request_id)
                        self._pending_error_responses.append(
                            MLLMBatchResponse(
                                uid=req.uid,
                                request_id=req.request_id,
                                token=0,
                                logprobs=mx.zeros(1),
                                finish_reason="error",
                                specprefill_outcome=req.specprefill_outcome,
                            )
                        )

        # Collect any pending error responses (from failed preprocessing)
        error_responses = []
        if self._pending_error_responses:
            error_responses = list(self._pending_error_responses)
            self._pending_error_responses.clear()

        # Generate next token for active batch
        batch = self.active_batch
        if batch is None:
            return error_responses

        y, logprobs = batch.y, batch.logprobs
        output_tokens = None
        if batch.logits_processors:
            y_list = y.tolist()
            output_tokens = [
                list(req.output_tokens) + [token]
                for req, token in zip(batch.requests, y_list)
            ]
        rope_deltas = self._batch_rope_deltas(batch.requests)
        step_kwargs = {"rope_deltas": rope_deltas} if rope_deltas is not None else {}
        batch.y, batch.logprobs = self._step(
            y[:, None],
            batch.cache,
            batch.logits_processors,
            output_tokens,
            batch.samplers,
            **step_kwargs,
        )
        mx.async_eval(batch.y, batch.logprobs)

        y = y.tolist()
        toc = time.perf_counter()

        if prompt_processing and num_active == 0:
            # Pure prompt processing (new batch, no prior generation)
            self._stats.prompt_time += toc - tic
        else:
            # Generation step — even if a new request was extended into the
            # batch, the dominant cost is generating for all existing requests.
            self._stats.generation_time += toc - tic

        # Build responses and track finished
        keep_idx = []
        end_idx = []
        responses = []

        for i, (token, uid, request_id, num_tok, max_tok, req) in enumerate(
            zip(
                y,
                batch.uids,
                batch.request_ids,
                batch.num_tokens,
                batch.max_tokens,
                batch.requests,
            )
        ):
            num_tok += 1
            batch.num_tokens[i] = num_tok
            req.num_tokens = num_tok
            req.output_tokens.append(token)

            if batch.logits_processors and _processors_can_retire(
                batch.logits_processors[i]
            ):
                remaining_processors, retired_count = _drop_retired_processors(
                    batch.logits_processors[i]
                )
                if retired_count > 0:
                    # Keep the per-request slot but replace an empty processor
                    # stack with None. The next `_mtp_step` uses any([None]) ==
                    # False, so a fully retired request becomes MTP-eligible
                    # without changing batch alignment.
                    batch.logits_processors[i] = remaining_processors
                    logger.info(
                        "[MTP-MLLM] request=%s retired %d processor(s); "
                        "mtp_eligible_next_step=%s",
                        request_id[:12],
                        retired_count,
                        remaining_processors is None,
                    )

            finish_reason = None
            cache_fn = None

            if token in self.stop_tokens:
                finish_reason = "stop"
                end_idx.append(i)
            elif num_tok >= max_tok:
                finish_reason = "length"
                end_idx.append(i)
            else:
                keep_idx.append(i)

            if finish_reason is not None:
                # Extract cache for this request
                cache_fn = lambda idx=i: batch.extract_cache(idx)
                # Cleanup prefill progress tracking
                self._prefill_progress.pop(request_id, None)

            responses.append(
                MLLMBatchResponse(
                    uid=uid,
                    request_id=request_id,
                    token=token,
                    logprobs=logprobs[i],
                    finish_reason=finish_reason,
                    prompt_cache=cache_fn,
                    specprefill_outcome=req.specprefill_outcome,
                )
            )

        # Store caches for finished text-only requests BEFORE filtering
        self._maybe_store_prefix_cache(batch, end_idx)

        # Remove finished requests from batch
        if end_idx:
            if keep_idx:
                batch.filter(keep_idx)
            else:
                self.active_batch = None

        self._stats.generation_tokens += len(responses)
        return error_responses + responses

    def next(self) -> List[MLLMBatchResponse]:
        """
        Generate next token for all requests in the batch.

        Returns:
            List of MLLMBatchResponse, one per active request
        """
        with mx.stream(MLLMBatchGenerator._stream):
            before = self.active_batch
            responses = self._next()
        self._stamp_prompt_tokens(responses, before)
        return responses

    def _stamp_prompt_tokens(
        self, responses: List[MLLMBatchResponse], before: Optional["MLLMBatch"]
    ) -> None:
        """Fill ``prompt_tokens`` from each row's expanded ``input_ids``.

        One choke point for every ``_next`` variant (MTP and chunked prefill
        replace it). Rows can join (prefill) or leave the batch during the
        step, so look in the batch from before and after it.
        """
        sizes = {}
        cached = {}
        for batch in (before, self.active_batch):
            if batch is None:
                continue
            for uid, req in zip(batch.uids, batch.requests):
                ids = getattr(req, "input_ids", None)
                if ids is not None:
                    sizes[uid] = int(ids.size)
                cached[uid] = int(getattr(req, "cached_tokens", 0) or 0)
        for r in responses:
            if r.prompt_tokens is None:
                r.prompt_tokens = sizes.get(r.uid)
            if r.cached_tokens is None:
                r.cached_tokens = cached.get(r.uid)

    def stats(self) -> MLLMBatchStats:
        """
        Get generation statistics.

        Returns:
            MLLMBatchStats with timing and token counts
        """
        self._stats.peak_memory = mx.get_peak_memory() / 1e9
        return self._stats

    def _store_prefix_snapshot(
        self,
        cache_key: List[int],
        cache: List[Any],
        trim_by: int,
        request_id: str,
        source: str,
        *,
        evict_prefixes: bool = True,
    ) -> bool:
        """Store an isolated, key-aligned cache snapshot when rewind is safe."""
        if self.prefix_cache is None:
            return False
        snapshot = self._rewind_prefix_cache(cache, trim_by)
        if snapshot is None:
            logger.debug(
                "Skipping %s prefix cache store for %s: cache cannot be "
                "rewound safely by %s token(s)",
                source,
                request_id,
                trim_by,
            )
            return False
        return bool(
            self.prefix_cache.store(
                cache_key,
                snapshot,
                evict_prefixes=evict_prefixes,
            )
        )

    def _prefix_cache_lookup(
        self, req: MLLMBatchRequest
    ) -> Tuple[Optional[Any], Optional[List[int]], Optional[Any]]:
        """Fetch a prefix-cache entry for a text-only request.

        Returns ``(cached_kv, remaining_ids, cached_last_logits)``;
        ``(None, None, None)`` on miss or when the hit is unusable.
        ``cached_last_logits`` is set only on an exact hit that stored the
        prompt's last logits (upstream #744's owned exact replay).

        Media-bearing requests never touch the token-keyed cache: their KV
        depends on pixel/audio content the placeholder token ids don't
        encode, so a token match is not a content match. (Skipping the fetch
        entirely also closes the exact-match hole where the remaining-ids
        placeholder guard below never runs.)
        """
        key = self._prefix_cache_key(req)
        if self.prefix_cache is None or key is None:
            return None, None, None

        input_ids_list = req.input_ids.reshape(-1).tolist()
        cached_last_logits = None
        fetch_auxiliary = getattr(self.prefix_cache, "fetch_exact_auxiliary", None)
        exact_aux = fetch_auxiliary(key) if callable(fetch_auxiliary) else None
        if exact_aux is not None and "last_logits" in exact_aux:
            lookup_ids = key
            cached_kv, remaining_key = self.prefix_cache.fetch(key)
            cached_last_logits = exact_aux["last_logits"]
        else:
            # Ordinary rewindable caches retain historical prefix matching by
            # stripping the think suffix from the lookup key (stored entries
            # are also stripped); the model still sees the full generation
            # prompt (<think>\n) because remaining comes from the real ids.
            S = self._think_suffix_len
            lookup_ids = key[:-S] if S > 0 else key
            cached_kv, remaining_key = self.prefix_cache.fetch(lookup_ids)
        # (#142) fetch answers in KEY space; positions map 1:1 onto the real
        # ids (an image's fingerprint covers exactly its placeholders), so the
        # model always runs on real tokens.
        remaining_ids = (
            input_ids_list[len(lookup_ids) - len(remaining_key) :]
            if cached_kv is not None
            else None
        )

        # Defense in depth: if remaining tokens contain media placeholders
        # (a text-classified request should never carry them), the
        # language-model-only path cannot handle them — clear the hit so we
        # fall through to VLM forward.
        if cached_kv is not None and remaining_ids:
            model_config = getattr(self.model, "config", None)
            for attr in (
                "image_token_index",
                "image_token_id",
                "video_token_index",
                "video_token_id",
            ):
                media_tok = getattr(model_config, attr, None)
                if media_tok is not None and media_tok in remaining_ids:
                    return None, None, None

        # Detect empty RotatingKVCache in cached entry — if any sliding-window
        # layer has keys=None (all entries trimmed), the cache is unusable.
        # Fall through to full prefill instead of producing garbage.
        if cached_kv is not None and self._has_empty_rotating_cache(cached_kv):
            logger.warning(
                f"Prefix cache hit for {req.request_id} has empty "
                f"RotatingKVCache layers — falling through to full prefill"
            )
            return None, None, None

        if cached_kv is not None and getattr(req, "has_media", False):
            self._media_prefix_hits = getattr(self, "_media_prefix_hits", 0) + 1
        return cached_kv, remaining_ids, cached_last_logits

    def _prefix_cache_key(self, req: MLLMBatchRequest) -> Optional[List[int]]:
        """The token-space key a request may store/fetch under, or ``None``.

        Text-only requests: their own ids (unchanged). Image requests (#142):
        placeholders replaced by content fingerprints, only for allowlisted
        arches and only for images with a trustworthy content digest. Video
        and audio stay out (frame sampling / audio features are not in the key).
        """
        if is_text_only_prefix_cache_request(req):
            return req.input_ids.reshape(-1).tolist()
        if (
            # getattr: partially built generators (tests, __new__) fail closed
            not getattr(self, "_media_prefix_enabled", False)
            or req.input_ids is None
            or not req.images
            or req.videos
            or req.audio
        ):
            return None
        return media_prefix_key(
            req.input_ids.reshape(-1).tolist(),
            getattr(self, "_media_placeholder_ids", ()),
            req.images,
        )

    def _maybe_store_prefix_cache(
        self, batch: MLLMBatch, end_indices: List[int]
    ) -> None:
        """Store KV caches for finished text-only requests into prefix cache.

        Must be called BEFORE batch.filter() so that indices are still valid.

        Media-bearing requests are never stored: the prefix cache is keyed on
        token ids alone, and a media prompt's KV depends on pixel/audio
        content the placeholder tokens don't encode — two different images
        that tokenize identically would alias each other's KV.
        """
        if self.prefix_cache is None or not end_indices:
            return
        for i in end_indices:
            req = batch.requests[i]
            key = self._prefix_cache_key(req)
            if key is not None:
                self._discard_prefill_checkpoint(req.request_id)
                try:
                    extracted = batch.extract_cache(i)
                    input_ids_list = key  # (#142) == real ids for text
                    # Store prompt-only KV: trim generated tokens (+ think
                    # suffix) so the stored offset equals key length exactly.
                    # The exact-match path trims by 1 at fetch time to
                    # re-derive logits for the last prompt token.
                    output_count = batch.num_tokens[i]
                    S = self._think_suffix_len
                    total_trim = output_count + S
                    cache_key = input_ids_list[:-S] if S > 0 else input_ids_list
                    stored = self._store_prefix_snapshot(
                        cache_key,
                        extracted,
                        total_trim,
                        req.request_id,
                        "completion",
                    )
                    if stored and getattr(req, "has_media", False):
                        self._media_prefix_stores = (
                            getattr(self, "_media_prefix_stores", 0) + 1
                        )
                except Exception as e:
                    logger.warning(
                        f"Failed to store prefix cache for {req.request_id}: {type(e).__name__}: {e}"
                    )

    # ------------------------------------------------------------------
    # (#193) SSD read-back: RAM miss -> SSD lookup -> off-loop read ->
    # rebuild + publish into RAM, before the step that fetches it. The
    # scheduler drives it (mllm_scheduler._promote_ssd_candidates); the
    # ordinary fetch path then hits the promoted entry like any other.
    # ------------------------------------------------------------------

    def ssd_promotion_candidate(self, req: MLLMBatchRequest) -> Optional[dict]:
        """The SSD entry worth promoting for ``req``, or ``None``. Cheap:
        SQLite and the resident key index only, no data read.

        Text-only keys only: a media request's key exists only after its
        vision preprocessing, inside the step, so its entries are never
        spilled (``ssd_spill_filter``). The candidate must serve more tokens
        than resident entries do, be no longer than the lookup key unless
        it is the exact key (a hybrid replays its stored logits; a longer
        prefix would need trimming a recurrent layer cannot do), and fit
        the RAM budget at all."""
        pc = self.prefix_cache
        tier = getattr(pc, "_ssd_tier", None)
        if tier is None or not is_text_only_prefix_cache_request(req):
            return None
        key = self._prefix_cache_key(req)
        if not key:
            return None
        S = getattr(self, "_think_suffix_len", 0)
        lookup_ids = key[:-S] if S > 0 else key
        resident = max(
            pc.resident_match_length(lookup_ids),
            len(key) if key in pc else 0,
        )
        cand = tier.lookup_ssd(tuple(key))
        if cand is not None:
            cand = dict(cand, match_type="exact", matched_key=tuple(key))
        else:
            cand = pc.check_ssd(lookup_ids)
        if cand is None:
            return None
        matched = len(cand["matched_key"])
        if matched <= resident or matched < pc._config.min_prefix_tokens:
            return None
        if cand["memory_bytes"] > pc._max_memory:
            logger.info(
                "[ssd_promote] request=%s entry of %.1fMB exceeds the cache "
                "budget %.1fMB; not promoted",
                req.request_id[:12],
                cand["memory_bytes"] / 2**20,
                pc._max_memory / 2**20,
            )
            return None
        return cand

    def ssd_promotion_allowed(self, nbytes: int) -> bool:
        """Memory gate for one promotion: refused while over the #48
        watermark, or when the read (host copy, then its MLX copy) would
        take active memory past the watermark threshold (or the device's
        recommended working set when no watermark is armed)."""
        pressure = getattr(self, "_pressure", None)
        if pressure is None:
            return True
        if pressure.under_pressure():
            return False
        limit = pressure.threshold_bytes() or pressure.ceiling_bytes()
        if not limit:
            return True
        try:
            active = mx.get_active_memory()
        except Exception:
            return True
        return active + 2 * nbytes <= limit

    def promote_ssd_entry(
        self,
        req: MLLMBatchRequest,
        cand: dict,
        layer_dicts: list,
        aux_np: dict,
    ) -> bool:
        """MLX-thread half of a promotion: rebuild the spilled classes and
        publish them under the entry's key. False (logged) when the entry
        cannot be rebuilt exactly or the cache refuses it."""
        from .ssd_cache import rebuild_fork_legacy_layers

        matched_key = list(cand["matched_key"])
        try:
            cache = rebuild_fork_legacy_layers(layer_dicts)
            auxiliary = {}
            for name, (arr, dt) in aux_np.items():
                value = mx.array(arr)
                if dt:
                    value = value.astype(getattr(mx, dt))
                auxiliary[name] = value
        except Exception as exc:
            logger.warning(
                "[ssd_promote] request=%s rebuild failed: %s: %s",
                req.request_id[:12],
                type(exc).__name__,
                exc,
            )
            return False
        if self._has_empty_rotating_cache(cache):
            return False
        return bool(self.prefix_cache.promote_entry(matched_key, cache, auxiliary))

    def get_prefill_progress(self, request_id: str) -> Optional[Tuple[int, int]]:
        """Return (processed_tokens, total_tokens) or None."""
        return self._prefill_progress.get(request_id)

    def get_vision_cache_stats(self) -> Dict[str, Any]:
        """Get vision cache statistics."""
        return self.vision_cache.get_stats()

    def get_prefix_cache_stats(self) -> Dict[str, Any]:
        """Get KV prefix cache statistics."""
        if self.prefix_cache is not None:
            stats = dict(self.prefix_cache.get_stats())
            stats["media_prefix_enabled"] = getattr(
                self, "_media_prefix_enabled", False
            )
            stats["media_hits"] = getattr(self, "_media_prefix_hits", 0)
            stats["media_stores"] = getattr(self, "_media_prefix_stores", 0)
            return stats
        return {
            "hits": 0,
            "misses": 0,
            "hit_rate": 0.0,
            "evictions": 0,
            "tokens_saved": 0,
            "current_memory_mb": 0.0,
            "max_memory_mb": 0.0,
            "memory_utilization": 0.0,
            "entry_count": 0,
        }

    def get_specprefill_stats(self) -> Dict[str, Any]:
        """Return aggregate media SpecPrefill decisions and compression."""
        stats = dict(self._specprefill_stats)
        stats["bypass_counts"] = dict(stats["bypass_counts"])
        stats.update(
            {
                "enabled": self.specprefill_enabled,
                "threshold": self.specprefill_threshold,
                "keep_pct": self.specprefill_keep_pct,
                "backbone_pct": self.specprefill_backbone_pct,
                "draft_loaded": self.specprefill_draft_model is not None,
                "runtime_reason": self.specprefill_runtime_reason,
                "mtp_implementation": self._mtp_runtime_implementation,
            }
        )
        original = stats["original_tokens"]
        selected = stats["selected_tokens"]
        stats["selection_rate"] = selected / original if original else 0.0
        return stats

    def has_pending(self) -> bool:
        """Check if there are pending or active requests."""
        return bool(self.unprocessed_requests or self.active_batch)


def _draft_external_mtp_active_batch(
    draft_model: Any,
    primary_tokens: mx.array,
    hidden_states: mx.array,
    positions: List[int],
    sampler: Callable,
) -> mx.array:
    """Draft one token per row without conflating mixed KV positions."""
    from mlx_vlm.speculative.mtp import _mtp_draft_block_active

    return _mtp_draft_block_active(
        draft_model,
        primary_tokens.tolist(),
        hidden_states[:, -1:, :],
        2,
        sampler,
        primary_tokens.dtype,
        positions,
        greedy_sampling=True,
    )[:, 0]


# (#159) Consecutive draft/verify failures before the drafter is switched off.
_MTP_DISABLE_AFTER_ERRORS = 8


def install_mtp_mllm(
    batch_gen: "MLLMBatchGenerator",
    language_model: Any,
    num_draft_tokens: int = 1,
    draft_model: Any = None,
    draft_block_size: Optional[int] = None,
) -> None:
    """Install MTP (Multi-Token Prediction) on an MLLMBatchGenerator.

    Adapts the always-advance MTP strategy from scheduler._install_mtp
    for the MLLM batched generation path. Handles hybrid model caches
    (BatchKVCache for attention + ArraysCache for recurrent layers).

    Flow per generation step:
    1. Use skip_state logits/hidden OR run model forward -> sample primary
    2. MTP head drafts one token
    3. Verify [primary, draft] in one model call (always advances cache)
    4. Accept: skip_state from pos 1, defer draft for next step emission
       Reject: trim KV by 2 + restore RNN state + re-advance with primary
    5. Draft is emitted in the NEXT generation step after primary
    """
    from .scheduler import make_sampler

    _orig_step = batch_gen._step
    _draft_sampler = make_sampler(temp=0.0)
    external_drafter = draft_model is not None
    if external_drafter:
        batch_gen._require_uniform_mllm_draft = True
        batch_gen._allow_mid_batch_extend = False
        draft_model.reset(batch_gen.model)

    def _model_parts(output: Any) -> Tuple[mx.array, Optional[mx.array]]:
        if isinstance(output, tuple):
            return output[0], output[1]
        logits = getattr(output, "logits", output)
        hidden = getattr(output, "hidden_states", None)
        if isinstance(hidden, list):
            hidden = hidden[-1] if hidden else None
        return logits, hidden

    # (#159) mlx-vlm keys the shared-KV payload by ``layer.layer_type``, which
    # only Gemma-style targets define. Qwen3.5 layers have none (mlx-vlm feeds
    # that drafter an empty dict through ``speculative_verify_hidden``, and the
    # drafter discards the payload), so the helper raised AttributeError on
    # every decode step and the drafter never ran.
    _target_layers = getattr(getattr(language_model, "model", None), "layers", None)
    _target_has_shared_kv = not isinstance(_target_layers, (list, tuple)) or any(
        hasattr(layer, "layer_type") for layer in _target_layers
    )

    def _shared_kv(cache: List[Any]) -> Dict[str, Any]:
        if not _target_has_shared_kv:
            return {}
        from mlx_vlm.speculative.mtp import _mtp_shared_kv_from_prompt_cache

        return _mtp_shared_kv_from_prompt_cache(language_model, cache)

    def _cache_positions(cache: List[Any], batch_size: int) -> Tuple[int, List[int]]:
        from mlx_vlm.speculative.mtp import _mtp_cache_positions

        return _mtp_cache_positions(cache, batch_size)

    # Skip state belongs to a request, not a batch position. Text-only work
    # may join/leave a continuous batch between decode steps; positional state
    # would then reuse one request's verified logits for another request.
    _skip_state_by_uid: Dict[int, dict] = {}

    # Deferred drafts keyed by UID
    _deferred_drafts: Dict[int, dict] = {}
    _attempted_drafts_by_uid: Dict[int, int] = {}

    # MTP stats. These are intentionally exposed through get_mtp_stats() so
    # /v1/status can distinguish "weights injected" from useful draft work.
    _mtp_stats_lock = threading.Lock()
    _mtp_stats = {"attempted": 0, "accepted": 0, "rejected": 0, "errors": 0}
    _bypass_counts = {
        "prefill": 0,
        "no_active_batch": 0,
        "concurrent_batch": 0,
        "logits_processors": 0,
        "assistant_not_requested": 0,
    }
    # (#159) A drafter that fails on every step used to cost a WARNING per
    # token and nothing else. After this many consecutive draft/verify
    # failures it is switched off for the process, with one ERROR line.
    _failure_state: Dict[str, Any] = {"consecutive": 0, "disabled_reason": None}

    def _get_mtp_stats() -> Dict[str, Any]:
        with _mtp_stats_lock:
            attempted = _mtp_stats["attempted"]
            accepted = _mtp_stats["accepted"]
            rejected = _mtp_stats["rejected"]
            errors = _mtp_stats["errors"]
            bypass_counts = dict(_bypass_counts)
        verified = accepted + rejected
        acceptance_rate = accepted / verified if verified > 0 else 0.0
        return {
            "enabled": True,
            "requested_draft_tokens": num_draft_tokens,
            "effective_draft_tokens": 1,
            "implementation": (
                "external_assistant" if external_drafter else "native_target_head"
            ),
            "mode": "request_local_sampler_aware_verified",
            "attempted": attempted,
            "accepted": accepted,
            "rejected": rejected,
            "errors": errors,
            "acceptance_rate": acceptance_rate,
            "bypass_counts": bypass_counts,
            "bypass_counts_semantics": "per_condition_overlapping_not_total_steps",
            "disabled": _failure_state["disabled_reason"] is not None,
            "disabled_reason": _failure_state["disabled_reason"],
        }

    batch_gen.get_mtp_stats = _get_mtp_stats

    def _speculation_aware(processors: List[Callable]) -> bool:
        # Looked up on the type: an object that answers any attribute (a
        # proxy, a mock) must not be mistaken for a declared capability.
        return all(
            callable(getattr(type(p), "speculation_mask_ids", None)) for p in processors
        )

    def _mtp_step(
        input_tokens: mx.array,
        cache: List[Any],
        logits_processors: Optional[List[Optional[List[Callable]]]] = None,
        output_tokens: Optional[List[List[int]]] = None,
        samplers: Optional[List[Optional[Callable]]] = None,
        rope_deltas: Optional[mx.array] = None,
    ) -> Tuple[mx.array, List[mx.array]]:
        """Extended _step with MTP always-advance strategy."""
        batch_size = input_tokens.shape[0]
        model_kwargs = {"rope_deltas": rope_deltas} if rope_deltas is not None else {}
        active_requests = (
            list(batch_gen.active_batch.requests)
            if batch_gen.active_batch is not None
            else []
        )
        # Prefill and request-local logits processors remain non-speculative.
        # Sampling and concurrent batches are supported below with per-request
        # distributions and UID-keyed verified state.
        prefill_bypass = input_tokens.shape[1] > 1
        no_active_batch_bypass = batch_gen.active_batch is None
        # (#159) Processors that can say what they do to the next position
        # (the thinking budget) no longer switch speculation off; any other
        # processor on any row still does.
        logits_processors_bypass = logits_processors is not None and any(
            row and not _speculation_aware(row) for row in logits_processors
        )
        disabled_bypass = _failure_state["disabled_reason"] is not None
        mrope_media_bypass = external_drafter and any(
            getattr(request, "images", None) or getattr(request, "videos", None)
            for request in active_requests
        )
        assistant_not_requested_bypass = external_drafter and (
            not active_requests
            or not all(request.mllm_draft for request in active_requests)
            or mrope_media_bypass
        )
        if (
            prefill_bypass
            or no_active_batch_bypass
            or logits_processors_bypass
            or assistant_not_requested_bypass
            or disabled_bypass
        ):
            # Keep the descriptions near the guards so operator-facing
            # telemetry stays dynamic instead of duplicating code predicates:
            # prefill=input_tokens.shape[1] > 1
            # no_active_batch=active_batch is None
            # logits_processors=request-local processors are active
            # assistant_not_requested=not every active request opted in
            with _mtp_stats_lock:
                if prefill_bypass:
                    _bypass_counts["prefill"] += 1
                if no_active_batch_bypass:
                    _bypass_counts["no_active_batch"] += 1
                if logits_processors_bypass:
                    _bypass_counts["logits_processors"] += 1
                if assistant_not_requested_bypass:
                    _bypass_counts["assistant_not_requested"] += 1
            _skip_state_by_uid.clear()
            original_step_kwargs = (
                {"rope_deltas": rope_deltas} if rope_deltas is not None else {}
            )
            return _orig_step(
                input_tokens,
                cache,
                logits_processors,
                output_tokens,
                samplers,
                **original_step_kwargs,
            )

        current_uids = list(batch_gen.active_batch.uids)
        skip_entries = [_skip_state_by_uid.pop(uid, None) for uid in current_uids]
        if any(skip_entries) and not all(skip_entries):
            # Batch membership changed since skip state was last populated
            # (e.g. a chunked-prefill request finalizing mid-batch). Skip
            # state cannot be partially reused, so discard it and fall back
            # to a full forward for the whole batch this step -- the same
            # tradeoff the concurrent-rejection path below makes (lose this
            # step's acceleration, keep cache/state correct) rather than
            # crash the batch.
            logger.debug(
                "[MTP-MLLM] batch membership changed since last verified "
                "step; discarding stale skip state and forcing a full forward"
            )
            skip_entries = []

        pending_tokens: List[Optional[int]] = [None] * batch_size
        if skip_entries and all(skip_entries):
            pending_tokens = [entry.get("pending_token") for entry in skip_entries]
            logits = mx.concatenate([entry["logits"] for entry in skip_entries], axis=0)
            hidden_states = mx.concatenate(
                [entry["hidden"] for entry in skip_entries], axis=0
            )
        else:
            # Normal forward with return_hidden
            model_output = language_model(
                input_tokens, cache=cache, return_hidden=True, **model_kwargs
            )
            logits, hidden_states = _model_parts(model_output)
            if hidden_states is None:
                original_step_kwargs = (
                    {"rope_deltas": rope_deltas} if rope_deltas is not None else {}
                )
                return _orig_step(
                    input_tokens,
                    cache,
                    logits_processors,
                    output_tokens,
                    samplers,
                    **original_step_kwargs,
                )
            logits = logits[:, -1, :]

        # Apply logits processors before sampling
        if logits_processors and output_tokens and any(logits_processors):
            processed_logits = []
            for e in range(batch_size):
                sample_logits = logits[e : e + 1]
                if logits_processors[e]:
                    # (#159) Skip-state logits sit one position past the
                    # token the previous step verified into the cache; the
                    # caller's context does not have that token yet.
                    context = list(output_tokens[e])
                    if pending_tokens[e] is not None:
                        context.append(pending_tokens[e])
                    for processor in logits_processors[e]:
                        sample_logits = processor(mx.array(context), sample_logits)
                processed_logits.append(sample_logits)
            logits = mx.concatenate(processed_logits, axis=0)

        # Sample primary (use per-request sampler if available)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        if samplers and any(samplers):
            sampled_list = []
            for e in range(logprobs.shape[0]):
                s = samplers[e] if samplers[e] else batch_gen.sampler
                sampled_list.append(s(logprobs[e : e + 1]))
            primary_tokens = mx.concatenate(sampled_list, axis=0)
        else:
            primary_tokens = batch_gen.sampler(logprobs)

        # (#159) Ask each row's processors what they would do to the drafted
        # position. Any "cannot say" keeps this step non-speculative.
        row_mask_ids: List[Tuple[int, ...]] = [()] * batch_size
        if logits_processors and any(logits_processors):
            mx.eval(primary_tokens)
            primary_list = primary_tokens.tolist()
            unknown = False
            for e in range(batch_size):
                ids: Tuple[int, ...] = ()
                for processor in logits_processors[e] or ():
                    view = processor.speculation_mask_ids(int(primary_list[e]))
                    if view is None:
                        unknown = True
                        break
                    ids = ids + tuple(view)
                row_mask_ids[e] = ids
            if unknown:
                with _mtp_stats_lock:
                    _bypass_counts["logits_processors"] += 1
                return primary_tokens, list(logprobs)

        # MTP draft + always-advance verify
        try:
            with _mtp_stats_lock:
                _mtp_stats["attempted"] += 1
            sampled_rows = [
                _request_uses_stochastic_sampling(request)
                for request in active_requests
            ]
            uses_stochastic_sampling = any(sampled_rows)
            if external_drafter:
                from mlx_vlm.speculative.common import _batch_cache_left_padding
                from mlx_vlm.speculative.mtp import _mtp_draft_position

                shared_kv = _shared_kv(cache)
                if not shared_kv and _target_has_shared_kv:
                    raise RuntimeError(
                        "Assistant MTP requires target shared-KV state from the batch cache"
                    )
                max_position, positions = _cache_positions(cache, batch_size)
                draft_model.set_shared_kv(
                    shared_kv,
                    kv_offset=max_position,
                    position=_mtp_draft_position(mx.array(positions)),
                    kv_valid_len=mx.array(positions),
                    left_padding=_batch_cache_left_padding(cache),
                )
                # Sample-and-compare preserves the target distribution here only
                # because the external draft is a point mass. Changing greedy=True
                # requires a rejection-sampling verifier that accounts for q(x).
                # Mixed-position batches cannot share one assistant-drafter
                # decode position. A request that joins an active batch has a
                # shorter valid KV length than the rows already decoding; the
                # mlx-vlm helper drafts those rows independently and restores
                # the batched shared-KV view afterwards.
                draft_tokens = _draft_external_mtp_active_batch(
                    draft_model,
                    primary_tokens,
                    hidden_states,
                    positions,
                    _draft_sampler,
                )
                draft_distribution = None
            else:
                draft_logits = language_model.mtp_forward(
                    hidden_states[:, -1:, :],
                    primary_tokens[:, None],
                    mtp_cache=None,
                )
                draft_logits = draft_logits[:, -1, :]

            if uses_stochastic_sampling and not external_drafter:
                draft_distribution = mx.concatenate(
                    [
                        _sampling_logprobs(draft_logits[row : row + 1], request)
                        for row, request in enumerate(active_requests)
                    ],
                    axis=0,
                )
                draft_tokens = mx.random.categorical(draft_distribution)
            elif not external_drafter:
                draft_logprobs = draft_logits - mx.logsumexp(
                    draft_logits, axis=-1, keepdims=True
                )
                draft_tokens = _draft_sampler(draft_logprobs)
            for uid in current_uids:
                # Current MLLM MTP drafts one token per primary step. Keep this
                # as a count so future multi-token drafters can report >1.
                _attempted_drafts_by_uid[uid] = 1

            # Snapshot RNN state for hybrid models
            _rnn_snapshots = {}
            for _ci, _c in enumerate(cache):
                if not (hasattr(_c, "is_trimmable") and _c.is_trimmable()):
                    if hasattr(_c, "state"):
                        _rnn_snapshots[_ci] = [
                            mx.array(s) if s is not None else None for s in _c.state
                        ]

            # Verify [primary, draft]
            verify_input = mx.concatenate(
                [primary_tokens[:, None], draft_tokens[:, None]], axis=1
            )
            verify_output = language_model(
                verify_input, cache=cache, return_hidden=True, **model_kwargs
            )
            verify_logits, verify_hidden = _model_parts(verify_output)
            verify_pos0 = verify_logits[:, 0, :]
            if any(row_mask_ids):
                verify_pos0 = mx.array(verify_pos0)
                for row, ids in enumerate(row_mask_ids):
                    for token_id in ids:
                        verify_pos0[row, token_id] = float("-inf")

            # Verify in each request's sampler space. The old argmax equality
            # check was valid only for greedy decoding and silently bypassed
            # Qwen's normal temperature/top-p/top-k requests.
            draft_list = draft_tokens.tolist()
            residual_tokens_by_uid: Dict[int, int] = {}
            residual_logprobs_by_uid: Dict[int, mx.array] = {}
            if uses_stochastic_sampling and external_drafter:
                verify_distribution = mx.concatenate(
                    [
                        _sampling_logprobs(verify_pos0[row : row + 1], request)
                        for row, request in enumerate(active_requests)
                    ],
                    axis=0,
                )
                # _sampling_logprobs already applies each request's sampler
                # transforms. Draw directly from that distribution so
                # temperature and top-k/top-p/min-p are not applied twice.
                sampled_target = mx.random.categorical(verify_distribution)
                mx.eval(sampled_target, draft_tokens)
                all_accepted = sampled_target.tolist() == draft_list
                if not all_accepted:
                    sampled_target_list = sampled_target.tolist()
                    for row, uid in enumerate(current_uids):
                        residual_tokens_by_uid[uid] = int(sampled_target_list[row])
                        residual_logprobs_by_uid[uid] = verify_distribution[row]
            elif uses_stochastic_sampling:
                verify_distribution = mx.concatenate(
                    [
                        _sampling_logprobs(verify_pos0[row : row + 1], request)
                        for row, request in enumerate(active_requests)
                    ],
                    axis=0,
                )
                draws = mx.random.uniform(shape=(batch_size,))
                mx.eval(draft_tokens, verify_distribution, draft_distribution, draws)
                all_accepted = True
                for row, uid in enumerate(current_uids):
                    draft_token = int(draft_list[row])
                    accepted = _accept_sampled_draft(
                        float(verify_distribution[row, draft_token].item()),
                        float(draft_distribution[row, draft_token].item()),
                        float(draws[row].item()),
                    )
                    all_accepted = all_accepted and accepted
                    if not accepted and batch_size == 1:
                        residual = _residual_logprobs(
                            verify_distribution[row : row + 1],
                            draft_distribution[row : row + 1],
                        )
                        residual_token = mx.random.categorical(residual)
                        mx.eval(residual_token)
                        residual_tokens_by_uid[uid] = int(residual_token.item())
                        residual_logprobs_by_uid[uid] = residual[0]
            else:
                verify_pred = mx.argmax(verify_pos0, axis=-1)
                mx.eval(verify_pred, draft_tokens)
                all_accepted = verify_pred.tolist() == draft_list

            if all_accepted and verify_hidden is not None:
                # ACCEPT
                mx.async_eval(verify_logits[:, 1, :], verify_hidden[:, -1:, :])
                verify_lp = verify_pos0 - mx.logsumexp(
                    verify_pos0, axis=-1, keepdims=True
                )
                accepted_logprobs = (
                    verify_distribution if uses_stochastic_sampling else verify_lp
                )
                for e in range(batch_size):
                    uid = current_uids[e]
                    _skip_state_by_uid[uid] = {
                        "logits": verify_logits[e : e + 1, 1, :],
                        "hidden": verify_hidden[e : e + 1, -1:, :],
                        "pending_token": int(draft_list[e]),
                    }
                    _deferred_drafts[uid] = {
                        "token": draft_list[e],
                        "logprobs": accepted_logprobs[e],
                        "from_draft": True,
                    }
                with _mtp_stats_lock:
                    _mtp_stats["accepted"] += 1
                if external_drafter:
                    draft_model.accept_lens.append(1)
                    draft_model.draft_lens.append(1)

            else:
                # A batch cache cannot roll back an individual row. On a mixed
                # concurrent rejection, replay the same suffix for every row.
                # External assistant verification retains the already sampled
                # target token instead of sampling it twice. Native sampled MTP
                # only retains a residual for a single-row rejection.
                sampled_reject = uses_stochastic_sampling and bool(
                    residual_tokens_by_uid
                )
                replay_tokens = primary_tokens
                if sampled_reject:
                    residual_tokens = mx.array(
                        [residual_tokens_by_uid[uid] for uid in current_uids]
                    )
                    replay_tokens = mx.concatenate(
                        [primary_tokens[:, None], residual_tokens[:, None]],
                        axis=1,
                    )

                if _rnn_snapshots:
                    # Hybrid model: undo verify then replay the actual emitted
                    # suffix (primary only, or primary + sampled residual).
                    for c in cache:
                        if (
                            hasattr(c, "is_trimmable")
                            and c.is_trimmable()
                            and hasattr(c, "trim")
                        ):
                            c.trim(2)
                    for _ci, _snap in _rnn_snapshots.items():
                        cache[_ci].state = _snap
                    rerun_out = language_model(
                        (replay_tokens if sampled_reject else primary_tokens[:, None]),
                        cache=cache,
                        return_hidden=True,
                        **model_kwargs,
                    )
                    rerun_logits, rerun_hidden = _model_parts(rerun_out)
                    if rerun_hidden is not None:
                        mx.async_eval(rerun_logits[:, -1, :], rerun_hidden[:, -1:, :])
                        for row, uid in enumerate(current_uids):
                            _skip_state_by_uid[uid] = {
                                "logits": rerun_logits[row : row + 1, -1, :],
                                "hidden": rerun_hidden[row : row + 1, -1:, :],
                                "pending_token": (
                                    residual_tokens_by_uid.get(uid)
                                    if sampled_reject
                                    else None
                                ),
                            }
                    else:
                        _skip_state_by_uid.clear()
                else:
                    # Pure attention caches retain primary after trimming the
                    # speculative draft. A sampled residual is then advanced
                    # explicitly; greedy and concurrent fallbacks reuse the
                    # verified primary state.
                    for c in cache:
                        if (
                            hasattr(c, "is_trimmable")
                            and c.is_trimmable()
                            and hasattr(c, "trim")
                        ):
                            c.trim(1)
                    if sampled_reject:
                        residual_tokens = mx.array(
                            [residual_tokens_by_uid[uid] for uid in current_uids]
                        )
                        rerun_out = language_model(
                            residual_tokens[:, None],
                            cache=cache,
                            return_hidden=True,
                            **model_kwargs,
                        )
                        if isinstance(rerun_out, tuple) or hasattr(rerun_out, "logits"):
                            rerun_logits, rerun_hidden = _model_parts(rerun_out)
                            # language_model(...) returns (batch, seq, vocab)/
                            # (batch, seq, hidden); reduce logits to the same
                            # 2-D (batch, vocab) convention every other
                            # _skip_state_by_uid write in this function uses.
                            rerun_logits = rerun_logits[:, -1, :]
                            rerun_hidden = rerun_hidden[:, -1:, :]
                        else:
                            rerun_logits, rerun_hidden = rerun_out[:, -1, :], None
                    else:
                        rerun_logits, rerun_hidden = verify_logits[:, 0, :], (
                            verify_hidden[:, 0:1, :]
                            if verify_hidden is not None
                            else None
                        )

                    if rerun_hidden is not None:
                        mx.async_eval(rerun_logits, rerun_hidden)
                        for row, uid in enumerate(current_uids):
                            _skip_state_by_uid[uid] = {
                                "logits": rerun_logits[row : row + 1],
                                "hidden": rerun_hidden[row : row + 1],
                                "pending_token": (
                                    residual_tokens_by_uid.get(uid)
                                    if sampled_reject
                                    else None
                                ),
                            }
                    else:
                        _skip_state_by_uid.clear()
                for row, uid in enumerate(current_uids):
                    _deferred_drafts.pop(uid, None)
                    if sampled_reject:
                        # Report the logprob from the residual distribution the
                        # token was actually drawn from, not the raw unfiltered
                        # target distribution at this position.
                        _deferred_drafts[uid] = {
                            "token": residual_tokens_by_uid[uid],
                            "logprobs": residual_logprobs_by_uid[uid],
                            "from_draft": False,
                        }
                with _mtp_stats_lock:
                    _mtp_stats["rejected"] += 1
                if external_drafter:
                    draft_model.accept_lens.append(0)
                    draft_model.draft_lens.append(1)

            _failure_state["consecutive"] = 0
        except Exception as e:
            logger.warning(f"[MTP-MLLM] draft/verify failed: {e}")
            _skip_state_by_uid.clear()
            with _mtp_stats_lock:
                _mtp_stats["errors"] += 1
            _failure_state["consecutive"] += 1
            if (
                _failure_state["consecutive"] >= _MTP_DISABLE_AFTER_ERRORS
                and _failure_state["disabled_reason"] is None
            ):
                _failure_state["disabled_reason"] = f"{type(e).__name__}: {e}"
                logger.error(
                    "[MTP-MLLM] DISABLED for this process after %d consecutive "
                    "draft/verify failures; decoding continues without "
                    "speculation. Last error: %s",
                    _failure_state["consecutive"],
                    _failure_state["disabled_reason"],
                    exc_info=True,
                )

        # Log MTP stats every 50 steps
        with _mtp_stats_lock:
            acc = _mtp_stats["accepted"]
            rej = _mtp_stats["rejected"]
            err = _mtp_stats["errors"]
        total = acc + rej + err
        if total > 0 and total % 50 == 0:
            rate = acc / (acc + rej) * 100 if (acc + rej) > 0 else 0
            logger.info(
                f"[MTP-MLLM] stats: accepted={acc} rejected={rej} "
                f"errors={err} acceptance={rate:.0f}%"
            )

        return primary_tokens, list(logprobs)

    # Wrap _next to emit deferred MTP drafts
    batch_gen._inner_next = batch_gen._next

    def _mtp_next() -> List[MLLMBatchResponse]:
        """Wrapper around _next that emits deferred MTP draft tokens."""
        if batch_gen.active_batch is None:
            _skip_state_by_uid.clear()
            _deferred_drafts.clear()
            _attempted_drafts_by_uid.clear()

        # `_inner_next` may extend a text-only request into an active batch
        # before the next `_mtp_step` call. That's fine: `_mtp_step` itself
        # tolerates a batch whose UIDs only partially match verified skip
        # state (it discards the stale entries and forces a full forward for
        # that step), so no request needs to be held back here.

        # Save deferred drafts from previous step. The base generator emits
        # its pending input token on this turn, so the verified suffix follows
        # that token in the response stream.
        prev_deferred: Dict[int, dict] = {}
        if batch_gen.active_batch is not None:
            for uid in batch_gen.active_batch.uids:
                if uid in _deferred_drafts:
                    prev_deferred[uid] = _deferred_drafts.pop(uid)

        responses = batch_gen._inner_next()

        if responses:
            _mark_mtp_attempts_on_primary_responses(responses, _attempted_drafts_by_uid)

        # Augment responses with deferred drafts. When there's nothing to
        # augment, `augmented` is just `responses` -- but the trailing
        # skip-state eviction sweep below still needs to run unconditionally
        # so a request that finishes on a step with no pending deferred draft
        # doesn't leave its skip-state entry lingering.
        augmented: List[MLLMBatchResponse] = responses
        draft_end_uids: set = set()

        if prev_deferred and responses:
            augmented = []
            for r in responses:
                uid = r.uid
                augmented.append(r)

                if r.finish_reason is not None:
                    _skip_state_by_uid.pop(uid, None)
                    _deferred_drafts.pop(uid, None)
                    prev_deferred.pop(uid, None)
                    continue

                if uid in prev_deferred:
                    draft_info = prev_deferred.pop(uid)
                    draft_t = draft_info["token"]
                    draft_lp = draft_info["logprobs"]
                    from_draft = draft_info.get("from_draft", True)

                    if draft_t in batch_gen.stop_tokens:
                        augmented.append(
                            MLLMBatchResponse(
                                uid=uid,
                                request_id=r.request_id,
                                token=draft_t,
                                logprobs=draft_lp,
                                finish_reason="stop",
                                from_draft=from_draft,
                                specprefill_outcome=r.specprefill_outcome,
                            )
                        )
                        draft_end_uids.add(uid)
                    else:
                        draft_finish = None
                        batch = batch_gen.active_batch
                        if batch is not None:
                            for e, bu in enumerate(batch.uids):
                                if bu == uid:
                                    batch.num_tokens[e] += 1
                                    batch.requests[e].output_tokens.append(draft_t)
                                    if batch.num_tokens[e] >= batch.max_tokens[e]:
                                        draft_finish = "length"
                                        draft_end_uids.add(uid)
                                    break

                        augmented.append(
                            MLLMBatchResponse(
                                uid=uid,
                                request_id=r.request_id,
                                token=draft_t,
                                logprobs=draft_lp,
                                finish_reason=draft_finish,
                                from_draft=from_draft,
                                specprefill_outcome=r.specprefill_outcome,
                            )
                        )

            # Store prefix caches for draft-ended sequences BEFORE filtering
            if draft_end_uids and batch_gen.active_batch is not None:
                end_indices = [
                    e
                    for e, u in enumerate(batch_gen.active_batch.uids)
                    if u in draft_end_uids
                ]
                batch_gen._maybe_store_prefix_cache(batch_gen.active_batch, end_indices)

                keep = [
                    e
                    for e, u in enumerate(batch_gen.active_batch.uids)
                    if u not in draft_end_uids
                ]
                if keep:
                    batch_gen.active_batch.filter(keep)
                else:
                    batch_gen.active_batch = None

        active_uids = (
            set(batch_gen.active_batch.uids)
            if batch_gen.active_batch is not None
            else set()
        )
        for uid in list(_skip_state_by_uid):
            if uid not in active_uids:
                _skip_state_by_uid.pop(uid, None)

        return augmented

    batch_gen._step = _mtp_step
    batch_gen._next = _mtp_next
    batch_gen._mtp_runtime_implementation = (
        "external_assistant" if external_drafter else "native_target_head"
    )

    if num_draft_tokens != 1:
        logger.warning(
            "[MTP-MLLM] num_draft_tokens=%d requested, but the current batched "
            "MLLM MTP path drafts exactly one token per verify step",
            num_draft_tokens,
        )
    logger.info(
        f"[MTP-MLLM] installed with num_draft_tokens={num_draft_tokens}, "
        "effective_draft_tokens=1, request-local sampler-aware verified mode"
    )


def install_chunked_prefill_mllm(
    batch_gen: "MLLMBatchGenerator",
    budget: int = 1024,
) -> None:
    """Install interleaved prefill/decode on an MLLMBatchGenerator.

    When a long text-only request arrives, instead of blocking the entire
    event loop for 20-60+ seconds during prefill, this processes ONE chunk
    of the new request's prefill per ``step()`` call.  Between steps the
    scheduler yields to the event loop (``await asyncio.sleep(0)``), so
    health/status/metrics endpoints remain responsive.

    When an active batch is generating, prefill chunks are interleaved with
    generation steps to keep throughput for existing requests at 30-50 tok/s.

    Args:
        batch_gen: The MLLMBatchGenerator to patch.
        budget: Max tokens to prefill per step (chunk size).
    """
    from mlx_lm.models.cache import make_prompt_cache

    _orig_next = batch_gen._next
    batch_gen._partial = None
    batch_gen._chunked_prefill_budget = budget

    logger.info(
        f"[chunked-prefill-mllm] Installing interleaved prefill/decode "
        f"(budget={budget} tokens/step)"
    )

    def _generation_step() -> List[MLLMBatchResponse]:
        """Run one generation step for the active batch. Returns responses."""
        # Collect pending error responses
        error_responses = list(batch_gen._pending_error_responses)
        batch_gen._pending_error_responses.clear()

        batch = batch_gen.active_batch
        if batch is None:
            return error_responses

        tic = time.perf_counter()
        y, logprobs = batch.y, batch.logprobs
        output_tokens = (
            [req.output_tokens for req in batch.requests]
            if batch.logits_processors
            else None
        )
        rope_deltas = batch_gen._batch_rope_deltas(batch.requests)
        step_kwargs = {"rope_deltas": rope_deltas} if rope_deltas is not None else {}
        batch.y, batch.logprobs = batch_gen._step(
            y[:, None],
            batch.cache,
            batch.logits_processors,
            output_tokens,
            batch.samplers,
            **step_kwargs,
        )
        # Synchronous eval — must have results before context switch
        mx.eval(batch.y, batch.logprobs)

        y = y.tolist()
        batch_gen._stats.generation_time += time.perf_counter() - tic

        # Build responses and track finished
        keep_idx = []
        end_idx = []
        responses = []

        for i, (token, uid, request_id, num_tok, max_tok, req) in enumerate(
            zip(
                y,
                batch.uids,
                batch.request_ids,
                batch.num_tokens,
                batch.max_tokens,
                batch.requests,
            )
        ):
            num_tok += 1
            batch.num_tokens[i] = num_tok
            req.num_tokens = num_tok
            req.output_tokens.append(token)

            finish_reason = None

            if token in batch_gen.stop_tokens:
                finish_reason = "stop"
                end_idx.append(i)
            elif num_tok >= max_tok:
                finish_reason = "length"
                end_idx.append(i)
            else:
                keep_idx.append(i)

            if finish_reason is not None:
                batch_gen._prefill_progress.pop(request_id, None)

            responses.append(
                MLLMBatchResponse(
                    uid=uid,
                    request_id=request_id,
                    token=token,
                    logprobs=logprobs[i],
                    finish_reason=finish_reason,
                    prompt_cache=(
                        (lambda idx=i: batch.extract_cache(idx))
                        if finish_reason is not None
                        else None
                    ),
                    specprefill_outcome=req.specprefill_outcome,
                )
            )

        # Store caches for finished text-only requests BEFORE filtering
        batch_gen._maybe_store_prefix_cache(batch, end_idx)

        # Remove finished requests from batch
        if end_idx:
            if keep_idx:
                batch.filter(keep_idx)
            else:
                batch_gen.active_batch = None

        batch_gen._stats.generation_tokens += len(responses)
        return error_responses + responses

    def _chunked_next() -> List[MLLMBatchResponse]:
        """Interleaved prefill/decode: one prefill chunk + one gen step."""

        # === Phase 1: Continue partial prefill ===
        if batch_gen._partial is not None:
            partial = batch_gen._partial
            req = partial["request"]

            # Abort check
            if req.request_id in batch_gen._aborted_request_ids:
                batch_gen._aborted_request_ids.discard(req.request_id)
                batch_gen._partial = None
                mx.clear_cache()
                batch_gen._prefill_progress.pop(req.request_id, None)
                batch_gen._pending_error_responses.append(
                    MLLMBatchResponse(
                        uid=req.uid,
                        request_id=req.request_id,
                        token=0,
                        logprobs=mx.zeros(1),
                        finish_reason="abort",
                        specprefill_outcome=req.specprefill_outcome,
                    )
                )
                return _generation_step()

            step = batch_gen._chunked_prefill_budget
            remaining = partial["remaining_ids"]
            remaining_count = remaining.shape[1]
            take = min(step, remaining_count)
            checkpoint_at = partial.get("checkpoint_at")
            current_position = partial["cached_count"] + partial["processed"]
            if (
                checkpoint_at is not None
                and current_position < checkpoint_at < current_position + take
            ):
                take = checkpoint_at - current_position

            if remaining_count > take:
                # Process ONE chunk
                tic = time.perf_counter()
                batch_gen.language_model(
                    remaining[:, :take],
                    cache=partial["cache"],
                    **batch_gen._language_model_kwargs(
                        req, current_position, current_position + take
                    ),
                )
                _eval_prompt_cache(partial["cache"])
                partial["remaining_ids"] = remaining[:, take:]
                partial["processed"] += take
                partial["chunk_count"] += 1
                if (
                    checkpoint_at is not None
                    and partial["cached_count"] + partial["processed"] == checkpoint_at
                ):
                    checkpoint_snapshot = batch_gen._rewind_prefix_cache(
                        partial["cache"], 0
                    )
                    if checkpoint_snapshot is not None:
                        partial["checkpoint_entry"] = (
                            batch_gen.prefix_cache.prepare_store(
                                partial["checkpoint_key"], checkpoint_snapshot
                            )
                        )
                        checkpoint_entry = partial["checkpoint_entry"]
                        if checkpoint_entry is not None:
                            continuation = batch_gen._clone_prefix_for_replay(
                                checkpoint_entry.cache
                            )
                            if (
                                continuation is None
                                or not batch_gen._prepare_rotating_caches(continuation)
                            ):
                                partial["checkpoint_entry"] = None
                            else:
                                partial["cache"][:] = continuation
                batch_gen._prefill_progress[req.request_id] = (
                    partial["cached_count"] + partial["processed"],
                    partial["total"],
                )
                batch_gen._stats.prompt_time += time.perf_counter() - tic

                # Periodic memory cleanup + #48 mid-prefill relief (the
                # interleaved variant IS one chunk per step, but decode
                # transients ride between chunks — same cadence as the
                # canonical loops).
                if partial["chunk_count"] % 4 == 0:
                    mx.clear_cache()
                    batch_gen.maybe_relieve_pressure()

                # Process any short pending requests inline so they
                # don't wait for the entire long prefill to finish.
                # IMPORTANT: Only inline requests whose prompt fits
                # within the chunk budget — longer requests must wait
                # for their own interleaved prefill (Phase 2).
                if batch_gen.unprocessed_requests and getattr(
                    batch_gen, "_allow_mid_batch_extend", True
                ):
                    _budget = batch_gen._chunked_prefill_budget
                    short_reqs = []
                    reference = (
                        batch_gen.active_batch.requests[0]
                        if batch_gen.active_batch is not None
                        else req
                    )
                    for r in batch_gen.unprocessed_requests:
                        # `has_media` (fork #157, the third #55 site): an
                        # audio row inlined here prefills text-only and
                        # silently drops its audio.
                        if r.has_media:
                            continue
                        if not batch_gen._compatible_pending_requests(
                            [r], 1, reference=reference
                        ):
                            continue
                        if r.input_ids is None:
                            try:
                                batch_gen._preprocess_request(r)
                            except Exception as e:
                                logger.error(
                                    "Failed to preprocess request %s: %s",
                                    r.request_id,
                                    type(e).__name__,
                                )
                                # Keep the iteration stable for other requests.
                                batch_gen.unprocessed_requests = [
                                    pending
                                    for pending in batch_gen.unprocessed_requests
                                    if pending.uid != r.uid
                                ]
                                batch_gen._pending_error_responses.append(
                                    MLLMBatchResponse(
                                        uid=r.uid,
                                        request_id=r.request_id,
                                        token=0,
                                        logprobs=mx.zeros(1),
                                        finish_reason="error",
                                        error_kind=_error_kind_for(e),
                                    )
                                )
                                continue
                        if r.input_ids is not None and r.input_ids.size <= _budget:
                            short_reqs.append(r)
                    if short_reqs:
                        try:
                            new_batch = batch_gen._process_prompts(short_reqs)
                            if new_batch is not None:
                                if batch_gen.active_batch is not None:
                                    batch_gen.active_batch.extend(new_batch)
                                else:
                                    batch_gen.active_batch = new_batch
                        except Exception as e:
                            logger.warning(
                                f"[chunked-prefill-mllm] Failed to process "
                                f"inline short requests: {e}"
                            )

                # Deliver preprocessing errors even with no active decode batch.
                return _generation_step()
            else:
                # Last chunk — finalize prefill
                tic = time.perf_counter()
                logits = batch_gen.language_model(
                    remaining,
                    cache=partial["cache"],
                    **batch_gen._language_model_kwargs(
                        req, current_position, current_position + remaining_count
                    ),
                )
                if hasattr(logits, "logits"):
                    logits = logits.logits
                prompt_last_logits = logits[:, -1, :]
                last_logits = prompt_last_logits

                from mlx_lm.sample_utils import make_sampler

                req_sampler = make_sampler(
                    temp=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    min_p=req.min_p,
                )

                # Apply logits processors for first token
                if getattr(req, "logits_processors", None):
                    # Preserve the raw prompt logits stored with the checkpoint.
                    last_logits = prompt_last_logits + 0
                    empty_tokens = mx.array([], dtype=mx.int32)
                    for processor in req.logits_processors:
                        last_logits = processor(empty_tokens, last_logits)

                logprobs = last_logits - mx.logsumexp(
                    last_logits, axis=-1, keepdims=True
                )
                sampled = req_sampler(logprobs)
                mx.eval(sampled, logprobs)

                # Snapshot only after first-token sampling has materialized.
                # The stored auxiliary remains the raw prompt logits, before
                # request-local processors are applied.
                if (
                    getattr(batch_gen, "prefix_cache", None) is not None
                    and is_text_only_prefix_cache_request(req)
                    and batch_gen._needs_prefill_checkpoint(partial["cache"])
                ):
                    full_prompt_entry = batch_gen.prefix_cache.prepare_store(
                        req.input_ids.reshape(-1).tolist(),
                        partial["cache"],
                        auxiliary={"last_logits": prompt_last_logits},
                    )
                    if full_prompt_entry is not None:
                        try:
                            batch_gen._publish_prefill_checkpoint(
                                req.request_id, full_prompt_entry
                            )
                        except PrefillAbortedError:
                            batch_gen._partial = None
                            batch_gen._prefill_progress.pop(req.request_id, None)
                            batch_gen._pending_error_responses.append(
                                MLLMBatchResponse(
                                    uid=req.uid,
                                    request_id=req.request_id,
                                    token=0,
                                    logprobs=mx.zeros(1),
                                    finish_reason="abort",
                                )
                            )
                            mx.clear_cache()
                            return _generation_step()

                checkpoint_entry = partial.get("checkpoint_entry")
                if checkpoint_entry is not None:
                    try:
                        batch_gen._publish_prefill_checkpoint(
                            req.request_id, checkpoint_entry
                        )
                    except PrefillAbortedError:
                        batch_gen._partial = None
                        batch_gen._prefill_progress.pop(req.request_id, None)
                        batch_gen._pending_error_responses.append(
                            MLLMBatchResponse(
                                uid=req.uid,
                                request_id=req.request_id,
                                token=0,
                                logprobs=mx.zeros(1),
                                finish_reason="abort",
                            )
                        )
                        mx.clear_cache()
                        return _generation_step()

                batch_gen._prefill_progress[req.request_id] = (
                    partial["total"],
                    partial["total"],
                )
                batch_gen._stats.prompt_time += time.perf_counter() - tic

                # Build single-request batch
                from mlx_lm.sample_utils import make_logits_processors

                req_lp = []
                need_rep = req.repetition_penalty and req.repetition_penalty != 1.0
                need_pres = req.presence_penalty and req.presence_penalty != 0.0
                if need_rep or need_pres:
                    lp_kwargs = {}
                    if need_rep:
                        lp_kwargs["repetition_penalty"] = req.repetition_penalty
                    if need_pres:
                        lp_kwargs["presence_penalty"] = req.presence_penalty
                    req_lp.extend(make_logits_processors(**lp_kwargs))
                if req.logits_processors:
                    req_lp.extend(req.logits_processors)

                new_batch = MLLMBatch(
                    uids=[req.uid],
                    request_ids=[req.request_id],
                    y=sampled,
                    logprobs=[logprobs.squeeze(0)],
                    max_tokens=[req.max_tokens],
                    num_tokens=[0],
                    cache=partial["cache"],
                    requests=[req],
                    logits_processors=[req_lp] if req_lp else None,
                    samplers=[req_sampler],
                )

                # Extend active batch or set as new
                if batch_gen.active_batch is not None:
                    # Convert per-request cache to batch-compatible format
                    # via merge (same as _process_prompts does)
                    from mlx_lm.models.cache import RotatingKVCache

                    request_cache = partial["cache"]
                    if not batch_gen._prepare_rotating_caches(request_cache):
                        raise RuntimeError(
                            "Cannot merge inconsistent rotating cache state"
                        )
                    for layer_cache in request_cache:
                        if isinstance(layer_cache, RotatingKVCache):
                            if layer_cache.keys is not None:
                                actual_buf = layer_cache.keys.shape[2]
                                if layer_cache._idx != actual_buf and actual_buf > 0:
                                    layer_cache.keys = layer_cache._temporal_order(
                                        layer_cache.keys
                                    )
                                    layer_cache.values = layer_cache._temporal_order(
                                        layer_cache.values
                                    )
                                    layer_cache._idx = actual_buf

                    # Convert single-request cache to B=1 batch format
                    # so it can be extended into the active batch.
                    merged_cache = [
                        request_cache[layer_idx].merge([request_cache[layer_idx]])
                        for layer_idx in range(len(request_cache))
                    ]
                    new_batch.cache = merged_cache
                    batch_gen.active_batch.extend(new_batch)
                else:
                    # No active batch — convert single-request cache
                    # to B=1 batch format for the new active batch.
                    request_cache = partial["cache"]
                    merged_cache = [
                        request_cache[layer_idx].merge([request_cache[layer_idx]])
                        for layer_idx in range(len(request_cache))
                    ]
                    new_batch.cache = merged_cache
                    batch_gen.active_batch = new_batch

                # Store in prefix cache (prompt-only)
                if (
                    checkpoint_entry is None
                    and batch_gen.prefix_cache is not None
                    and is_text_only_prefix_cache_request(req)
                ):
                    try:
                        input_ids_list = req.input_ids.reshape(-1).tolist()
                        S = batch_gen._think_suffix_len
                        cache_key = input_ids_list[:-S] if S > 0 else input_ids_list
                        # Trim output: at store time output_count=0, so
                        # trim by S only (matching canonical path's
                        # output_count + S invariant).
                        trim_amount = S
                        batch_gen._store_prefix_snapshot(
                            cache_key,
                            partial["cache"],
                            trim_amount,
                            req.request_id,
                            "interleaved prefill",
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to store prefix cache after chunked "
                            f"prefill for {req.request_id}: {e}"
                        )

                logger.info(
                    f"[chunked-prefill-mllm] Completed interleaved prefill "
                    f"for {req.request_id[:12]}: "
                    f"{partial['total']} tokens in {partial['chunk_count']} chunks"
                )
                req.prompt_position_ids = None
                batch_gen._partial = None
                mx.clear_cache()
                return _generation_step()

        # === Phase 2: No partial — check for new requests ===
        batch = batch_gen.active_batch
        num_active = len(batch) if batch else 0

        if batch_gen.unprocessed_requests and (
            num_active == 0 or getattr(batch_gen, "_allow_mid_batch_extend", True)
        ):
            # Find first text-only request eligible for interleaving
            text_only_req = None
            compatible_pending = batch_gen._compatible_pending_requests(
                batch_gen.unprocessed_requests,
                len(batch_gen.unprocessed_requests),
            )
            for r in compatible_pending:
                # `has_media`: audio is media too (fork fix ba9ba99).
                if not r.has_media:
                    text_only_req = r
                    break

            if text_only_req is not None:
                try:
                    # Preprocess to get input_ids
                    batch_gen._preprocess_request(text_only_req)
                    text_only_req.rope_deltas = batch_gen._derive_request_rope_deltas(
                        text_only_req
                    )
                except Exception as e:
                    logger.error(
                        f"Failed to preprocess request "
                        f"{text_only_req.request_id}: {e}"
                    )
                    batch_gen.unprocessed_requests.remove(text_only_req)
                    batch_gen._pending_error_responses.append(
                        MLLMBatchResponse(
                            uid=text_only_req.uid,
                            request_id=text_only_req.request_id,
                            token=0,
                            logprobs=mx.zeros(1),
                            finish_reason="error",
                            specprefill_outcome=text_only_req.specprefill_outcome,
                            error_kind=_error_kind_for(e),
                        )
                    )
                    return _generation_step()

                # Check prefix cache
                input_ids = text_only_req.input_ids
                if input_ids.ndim == 1:
                    input_ids = input_ids[None, :]

                cached_kv = None
                remaining_ids = None
                cached_count = 0
                total_tokens = input_ids.shape[1]

                if batch_gen.prefix_cache is not None and (
                    is_text_only_prefix_cache_request(text_only_req)
                ):
                    input_ids_list = input_ids.reshape(-1).tolist()
                    fetch_auxiliary = getattr(
                        batch_gen.prefix_cache, "fetch_exact_auxiliary", None
                    )
                    if callable(fetch_auxiliary) and fetch_auxiliary(input_ids_list):
                        batch_gen.unprocessed_requests.remove(text_only_req)
                        new_batch = batch_gen._process_prompts([text_only_req])
                        if new_batch is not None:
                            if batch_gen.active_batch is not None:
                                batch_gen.active_batch.extend(new_batch)
                            else:
                                batch_gen.active_batch = new_batch
                        return _generation_step()
                    S = batch_gen._think_suffix_len
                    lookup_ids = input_ids_list[:-S] if S > 0 else input_ids_list
                    cached_kv, remaining_ids = batch_gen.prefix_cache.fetch(lookup_ids)
                    if cached_kv is not None and S > 0:
                        remaining_ids = list(remaining_ids) + input_ids_list[-S:]

                    # Check for empty rotating cache
                    if cached_kv is not None and batch_gen._has_empty_rotating_cache(
                        cached_kv
                    ):
                        cached_kv = None
                        remaining_ids = None

                prepared_cache = None
                if cached_kv is not None and remaining_ids:
                    prepared_cache = batch_gen._clone_prefix_for_replay(cached_kv)
                    if (
                        prepared_cache is None
                        or not batch_gen._prepare_rotating_caches(prepared_cache)
                    ):
                        cached_kv = None
                        remaining_ids = None
                        prepared_cache = None
                elif cached_kv is not None and not remaining_ids:
                    isolated_cache = batch_gen._clone_prefix_for_replay(cached_kv)
                    prepared_cache = (
                        None
                        if isolated_cache is None
                        else batch_gen._rewind_prefix_cache(isolated_cache, 1)
                    )
                    if prepared_cache is None:
                        cached_kv = None

                if cached_kv is not None and remaining_ids:
                    # Prefix cache hit
                    request_cache = prepared_cache
                    remaining = mx.array(remaining_ids)[None, :]
                    cached_count = total_tokens - len(remaining_ids)
                    remaining_count = len(remaining_ids)
                elif cached_kv is not None and not remaining_ids:
                    # Exact hit — trim cache by 1 so replaying the last token
                    # produces correct logits (same as _process_prompts path).
                    request_cache = prepared_cache
                    remaining = input_ids[:, -1:]
                    cached_count = total_tokens - 1
                    remaining_count = 1
                else:
                    # Cache miss — full prefill
                    request_cache = make_prompt_cache(
                        batch_gen.language_model,
                        max_kv_size=batch_gen.max_kv_size or None,
                    )
                    remaining = input_ids
                    cached_count = 0
                    remaining_count = total_tokens
                text_only_req.cached_tokens = int(cached_count)

                checkpoint_at = None
                checkpoint_key = None
                if cached_count == 0:
                    checkpoint_at, checkpoint_key = batch_gen._prefill_checkpoint_plan(
                        input_ids, request_cache
                    )

                # Decide: interleave or immediate
                if remaining_count > batch_gen._chunked_prefill_budget:
                    # LONG prompt — start partial (interleaved) prefill
                    logger.info(
                        f"[chunked-prefill-mllm] Starting interleaved prefill "
                        f"for {text_only_req.request_id[:12]}: "
                        f"{remaining_count} remaining tokens "
                        f"(cached={cached_count}, budget={batch_gen._chunked_prefill_budget})"
                    )
                    batch_gen._partial = {
                        "request": text_only_req,
                        "cache": request_cache,
                        "remaining_ids": remaining,
                        "processed": 0,
                        "total": total_tokens,
                        "cached_count": cached_count,
                        "chunk_count": 0,
                        "checkpoint_at": checkpoint_at,
                        "checkpoint_key": checkpoint_key,
                        "checkpoint_entry": None,
                    }
                    batch_gen.unprocessed_requests.remove(text_only_req)
                    text_only_req.vision_encoded = True

                    # Process first chunk immediately
                    step = batch_gen._chunked_prefill_budget
                    take = min(step, remaining_count)
                    if checkpoint_at is not None and checkpoint_at < take:
                        take = checkpoint_at
                    tic = time.perf_counter()
                    batch_gen.language_model(
                        remaining[:, :take],
                        cache=request_cache,
                        **batch_gen._language_model_kwargs(
                            text_only_req, cached_count, cached_count + take
                        ),
                    )
                    _eval_prompt_cache(request_cache)
                    batch_gen._partial["remaining_ids"] = remaining[:, take:]
                    batch_gen._partial["processed"] = take
                    batch_gen._partial["chunk_count"] = 1
                    if checkpoint_at is not None and take == checkpoint_at:
                        checkpoint_snapshot = batch_gen._rewind_prefix_cache(
                            request_cache, 0
                        )
                        if checkpoint_snapshot is not None:
                            batch_gen._partial["checkpoint_entry"] = (
                                batch_gen.prefix_cache.prepare_store(
                                    checkpoint_key, checkpoint_snapshot
                                )
                            )
                            checkpoint_entry = batch_gen._partial["checkpoint_entry"]
                            if checkpoint_entry is not None:
                                continuation = batch_gen._clone_prefix_for_replay(
                                    checkpoint_entry.cache
                                )
                                if (
                                    continuation is None
                                    or not batch_gen._prepare_rotating_caches(
                                        continuation
                                    )
                                ):
                                    batch_gen._partial["checkpoint_entry"] = None
                                else:
                                    request_cache[:] = continuation
                    batch_gen._prefill_progress[text_only_req.request_id] = (
                        cached_count + take,
                        total_tokens,
                    )
                    batch_gen._stats.prompt_time += time.perf_counter() - tic

                    if num_active > 0:
                        return _generation_step()
                    else:
                        # Idle server — yield to event loop between chunks
                        return []
                # else: SHORT prompt — fall through to _orig_next.
                # _preprocess_request is idempotent for text-only (sets
                # input_ids if not already set); _process_prompts checks
                # input_ids and skips redundant preprocessing.

        # === Phase 3: No partial, no long prompt — original behavior ===
        return _orig_next()

    # Patch remove() to handle partial abort
    _orig_remove = batch_gen.remove

    def _patched_remove(uids: List[int]) -> None:
        if batch_gen._partial is not None:
            if batch_gen._partial["request"].uid in set(uids):
                batch_gen._partial = None
                mx.clear_cache()
        _orig_remove(uids)

    batch_gen.remove = _patched_remove
    batch_gen._next = _chunked_next

    logger.info(f"[chunked-prefill-mllm] Installed (budget={budget} tokens/step)")
