# SPDX-License-Identifier: Apache-2.0
"""
MLLM Scheduler for multimodal continuous batching.

This scheduler handles Multimodal Language Model requests with continuous
batching support, following the same architecture as the LLM scheduler.

Key features:
- Batch processing of multiple MLLM requests
- Vision embedding caching for repeated images
- Step-based generation loop (like LLM scheduler)
- Support for both streaming and non-streaming generation

Architecture:
1. Requests arrive via add_request() -> waiting queue
2. Scheduler moves requests from waiting to running (via MLLMBatchGenerator)
3. step() method generates one token for ALL running requests
4. Finished requests are removed and outputs returned
"""

import asyncio
import logging
import time
import uuid

import mlx.core as mx
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Optional, Set, Tuple

from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer

from .mllm_batch_generator import (
    MLLMBatchGenerator,
    MLLMBatchRequest,
    MLLMBatchResponse,
)
from .grammar_guard import grammar_unterminated
from .repetition_stop import RepetitionStopTracker
from .mlx_streams import bind_generation_streams
from .multimodal_processor import MultimodalProcessor
from .request import RequestOutput, RequestStatus, SamplingParams

if TYPE_CHECKING:
    from .mllm_specprefill import SpecPrefillOutcome, SpecPrefillRequestConfig

logger = logging.getLogger(__name__)


def _ssd_spillable_key(key: Tuple[int, ...]) -> bool:
    """(#193) Only keys the read-back can ever look up go to the SSD tier:
    text-only ones (a #142 media key carries negative fingerprint ids)."""
    return min(key, default=0) >= 0


@dataclass
class MLLMSchedulerConfig:
    """Configuration for MLLM scheduler."""

    # Maximum concurrent MLLM requests in the batch
    max_num_seqs: int = 16
    # Prefill batch size (all queued requests are prefilled together)
    prefill_batch_size: int = 16
    # Completion batch size
    completion_batch_size: int = 16
    # Prefill step size for chunked prefill
    prefill_step_size: int = 1024
    # Enable vision embedding cache
    enable_vision_cache: bool = True
    # Maximum cache entries
    vision_cache_size: int = 100
    # Default max tokens
    default_max_tokens: int = 256
    # Default video FPS for frame extraction (plumbed into the batch
    # generator's video preprocessing; 0 = models/mllm default)
    default_video_fps: float = 2.0
    # Maximum video frames (plumbed likewise)
    max_video_frames: int = 128
    # Enable MTP speculative decoding
    enable_mtp: bool = False
    # Number of draft tokens for MTP
    mtp_num_draft_tokens: int = 1
    # Enable KV prefix cache for text-only requests
    enable_prefix_cache: bool = True
    # MLLM supports the memory-aware prefix cache only; if disabled, prefix
    # caching is disabled rather than silently falling back to another cache.
    use_memory_aware_cache: bool = True
    # Memory limit for prefix cache (None = auto-detect)
    prefix_cache_memory_mb: Optional[int] = None
    # Fraction of available memory used when no explicit MB limit is configured
    prefix_cache_memory_percent: float = 0.20
    # KV cache quantization for prefix cache store/fetch
    kv_cache_quantization: bool = False
    kv_cache_quantization_bits: int = 8
    kv_cache_quantization_group_size: int = 64
    # Interleaved prefill/decode budget per step (0 = disabled, blocking prefill)
    chunked_prefill_tokens: int = 0
    # Maximum KV cache size per sequence (0 = unbounded; >0 enables RotatingKVCache)
    max_kv_size: int = 0
    # SSD cold tier for the prefix cache (mirrors SchedulerConfig).
    # None = disabled.  When set, the MLLM MemoryAwarePrefixCache spills
    # evicted entries to disk and promotes them back on hit.
    ssd_cache_dir: Optional[str] = None
    ssd_cache_max_gb: float = 10.0
    # Attention-based sparse prefill for eligible media-bearing requests.
    specprefill_enabled: bool = False
    specprefill_threshold: int = 8192
    specprefill_keep_pct: float = 0.3
    specprefill_backbone_pct: float = 0.0


@dataclass
class MLLMRequest:
    """
    Extended request for MLLM processing.

    Includes all multimodal data needed for generation.
    """

    request_id: str
    prompt: str
    images: Optional[List[str]] = None
    videos: Optional[List[str]] = None
    audio: Optional[List[str]] = None
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    mllm_draft: bool = False
    specprefill_config: Optional["SpecPrefillRequestConfig"] = None
    specprefill_outcome: Optional["SpecPrefillOutcome"] = None
    arrival_time: float = field(default_factory=time.time)

    # Batch generator UID (assigned when scheduled)
    batch_uid: Optional[int] = None

    # Status tracking
    status: RequestStatus = RequestStatus.WAITING
    output_text: str = ""
    output_tokens: List[int] = field(default_factory=list)
    finish_reason: Optional[str] = None

    # Token counts
    num_prompt_tokens: int = 0
    num_output_tokens: int = 0
    mtp_drafts: int = 0
    mtp_accepted: int = 0
    # Prompt tokens served from the MLLM prefix cache (#119).
    cached_tokens: int = 0

    # Timing
    first_token_time: Optional[float] = None


@dataclass
class MLLMSchedulerOutput:
    """
    Output from a scheduling step.

    Contains information about what was scheduled and results.
    """

    # Requests scheduled in this step
    scheduled_request_ids: List[str] = field(default_factory=list)
    # Total tokens scheduled
    num_scheduled_tokens: int = 0
    # Requests that finished in this step
    finished_request_ids: Set[str] = field(default_factory=set)
    # Request outputs (tokens generated)
    outputs: List[RequestOutput] = field(default_factory=list)
    # Whether any work was done
    has_work: bool = False


class MLLMScheduler:
    """
    Scheduler for Vision Language Model requests with continuous batching.

    This scheduler manages the lifecycle of MLLM requests using the
    MLLMBatchGenerator for efficient batch processing:

    1. Requests arrive and are added to the waiting queue
    2. Scheduler moves requests from waiting to running (via batch generator)
    3. step() generates one token for ALL running requests simultaneously
    4. Finished requests are removed and outputs returned

    Example:
        >>> scheduler = MLLMScheduler(model, processor, config)
        >>> # Add requests
        >>> request_id = scheduler.add_request(
        ...     prompt="What's in this image?",
        ...     images=["photo.jpg"]
        ... )
        >>> # Run generation loop
        >>> while scheduler.has_requests():
        ...     output = scheduler.step()
        ...     for req_output in output.outputs:
        ...         if req_output.finished:
        ...             print(f"Finished: {req_output.output_text}")

    For async usage with streaming:
        >>> await scheduler.start()
        >>> request_id = await scheduler.add_request_async(...)
        >>> async for output in scheduler.stream_outputs(request_id):
        ...     print(output.new_text, end="")
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        config: Optional[MLLMSchedulerConfig] = None,
        draft_model: Any = None,
        draft_kind: Optional[str] = None,
        draft_block_size: Optional[int] = None,
        specprefill_draft_model: Optional[Any] = None,
    ):
        """
        Initialize MLLM scheduler.

        Args:
            model: The VLM model
            processor: The VLM processor
            config: Scheduler configuration
            specprefill_draft_model: Loaded draft model used for token scoring
        """
        self.model = model
        self.processor = processor
        self.config = config or MLLMSchedulerConfig()
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.draft_block_size = draft_block_size
        self.specprefill_draft_model = specprefill_draft_model

        # Get model config
        self.model_config = getattr(model, "config", None)

        # Multimodal processor for input preparation
        self.mm_processor = MultimodalProcessor(
            model=model,
            processor=processor,
            config=self.model_config,
        )

        # Get stop tokens from tokenizer
        self.stop_tokens = self._get_stop_tokens()

        # Batch generator (created lazily)
        self.batch_generator: Optional[MLLMBatchGenerator] = None
        # SSD cold tier, wired onto the batch generator's prefix cache lazily
        # in _ensure_batch_generator() — initialized here so stop() can
        # safely check it even if no request ever ran.
        self._ssd_tier: Optional[Any] = None

        # Request management - following vLLM's design
        self.waiting: deque[MLLMRequest] = deque()  # Waiting queue (FCFS)
        self.running: Dict[str, MLLMRequest] = {}  # Running requests by ID
        self.requests: Dict[str, MLLMRequest] = {}  # All requests by ID
        self.finished_req_ids: Set[str] = set()  # Recently finished

        # Mapping between our request IDs and BatchGenerator UIDs
        self.request_id_to_uid: Dict[str, int] = {}
        self.uid_to_request_id: Dict[int, str] = {}

        # Per-request streaming detokenizers for UTF-8-safe incremental decode
        self._detokenizer_pool: Dict[str, Any] = {}

        # Repetition-detection stop (env-gated VLLM_MLX_REPDETECT=1), same
        # rail as the text scheduler's (PATCHES.md #98): the MLLM path was
        # the one generation path without it, found live on the qwen4_exp
        # route — an unknown entity drove an exact T=0 reasoning loop to
        # every cap with the env armed and silently ignored.
        self._repstop = RepetitionStopTracker()

        # Output queues for async streaming
        self.output_queues: Dict[str, asyncio.Queue] = {}

        # Async processing control
        self._running = False
        self._processing_task: Optional[asyncio.Task] = None

        # Memory management: periodic mx.clear_cache() to free Metal buffer pool
        self._step_count = 0
        self._clear_cache_interval = 32

        # Statistics
        self.num_requests_processed = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        # Count of step() calls, mirroring AsyncEngineCore._steps_executed
        # (engine_core.py) for the plain-LLM path -- surfaced via get_stats()
        # as vllm_mlx_engine_steps_executed (see #746).
        self._steps_executed = 0

        # Memory management: periodic mx.clear_cache() to free Metal buffers
        self._step_count = 0
        self._clear_cache_interval = 32

        # Queue cap (#39-parity): same env as the LLM scheduler; 0 = off.
        import os

        try:
            self.queue_cap = int(
                os.environ.get("VLLM_MLX_BATCHED_MAX_QUEUE", "0") or 0
            )
        except ValueError:
            self.queue_cap = 0
        self.queue_rejections = 0

        # Prompt ceiling (#50-parity): text-token estimate gate at
        # add_request; the media-aware gate (true post-processor token
        # count) lives in MLLMBatchGenerator._check_prompt_ceiling.
        try:
            self.max_prompt_tokens = int(
                os.environ.get("VLLM_MLX_MAX_PROMPT_TOKENS", "0") or 0
            )
        except ValueError:
            self.max_prompt_tokens = 0
        self.prompt_rejections = 0

    def _get_stop_tokens(self) -> Set[int]:
        """Get stop token IDs from tokenizer and config/generation_config.

        (e.g., Gemma 4 has <turn|>=106, <|tool_response>=50 as EOS, declared
        only in the config EOS list — never as ``tokenizer.eos_token``.)
        """
        from .utils.tokenizer import collect_eos_token_ids

        tokenizer = (
            self.processor.tokenizer
            if hasattr(self.processor, "tokenizer")
            else self.processor
        )
        return collect_eos_token_ids(tokenizer)

    def _ensure_batch_generator(self) -> None:
        """Ensure batch generator exists."""
        if self.batch_generator is None:
            from mlx_lm.sample_utils import make_sampler

            from .memory_cache import MemoryCacheConfig, model_weight_bytes

            # Default sampler (can be overridden per-request in future)
            sampler = make_sampler(temp=0.7, top_p=0.9)

            # Configure KV prefix cache for text-only requests
            # KV cache quantization reduces prefix cache memory ~4x (BF16→Q8).
            # Quantization happens on store(), dequantization on fetch() —
            # the model always receives normal KVCache with plain arrays.
            prefix_cache_config = None
            if self.config.enable_prefix_cache and self.config.use_memory_aware_cache:
                # (#194) A percentage of the working set minus this model's
                # weights, not of memory free at startup: Inkling got 1.56 GB
                # with other routes co-resident.
                prefix_cache_config = MemoryCacheConfig(
                    budget_basis="working_set",
                    resident_model_bytes=model_weight_bytes(self.model),
                    max_memory_mb=self.config.prefix_cache_memory_mb,
                    max_memory_percent=self.config.prefix_cache_memory_percent,
                    kv_quantize=self.config.kv_cache_quantization,
                    kv_bits=self.config.kv_cache_quantization_bits,
                    kv_group_size=self.config.kv_cache_quantization_group_size,
                )

            self.batch_generator = MLLMBatchGenerator(
                model=self.model,
                processor=self.processor,
                mm_processor=self.mm_processor,
                max_tokens=self.config.default_max_tokens,
                stop_tokens=self.stop_tokens,
                sampler=sampler,
                prefill_batch_size=self.config.prefill_batch_size,
                completion_batch_size=self.config.completion_batch_size,
                prefill_step_size=self.config.prefill_step_size,
                prefix_cache_config=prefix_cache_config,
                max_kv_size=self.config.max_kv_size,
                specprefill_draft_model=getattr(self, "specprefill_draft_model", None),
                specprefill_enabled=self.config.specprefill_enabled,
                specprefill_threshold=self.config.specprefill_threshold,
                specprefill_keep_pct=self.config.specprefill_keep_pct,
                specprefill_backbone_pct=self.config.specprefill_backbone_pct,
                specprefill_runtime_reason=(
                    "chunked_prefill_incompatible"
                    if self.config.chunked_prefill_tokens > 0
                    else (
                        "rotating_cache_incompatible"
                        if self.config.max_kv_size > 0
                        else None
                    )
                ),
                default_video_fps=self.config.default_video_fps,
                max_video_frames=self.config.max_video_frames,
            )

            # Wire the SSD cold tier onto the MLLM prefix cache, mirroring the
            # standard Scheduler path (see scheduler.py ~1226).  Without this
            # --ssd-cache-dir is a silent no-op for MLLM models (Qwen3.5 et al.)
            # because the SSD tier was only ever attached to the standard
            # Scheduler's MemoryAwarePrefixCache.  No-op when the flag is unset.
            self._ssd_tier = None
            prefix_cache = getattr(self.batch_generator, "prefix_cache", None)
            if self.config.ssd_cache_dir is not None and prefix_cache is not None:
                import os

                from .ssd_cache import SSDCacheConfig, SSDCacheTier

                # Namespaced subdir (bumped with cache-format changes): entries
                # written before the media-guard fix could carry image-aliased
                # KV — they must never promote back after an upgrade. v3
                # (#193): class-preserving layers + auxiliary; v2 entries were
                # written by the KVCache serializers and were never read.
                ssd_config = SSDCacheConfig(
                    cache_dir=os.path.join(self.config.ssd_cache_dir, "mllm-v3"),
                    max_size_gb=self.config.ssd_cache_max_gb,
                    class_preserving=True,
                )
                self._ssd_tier = SSDCacheTier(ssd_config)
                self._ssd_tier.start_writer()
                self._ssd_tier.reconcile()
                # (#193) Media-keyed entries (#142: negative fingerprint ids)
                # are not spilled: their key is known only inside the step,
                # after vision preprocessing, where no off-loop read can run.
                prefix_cache.set_ssd_tier(
                    self._ssd_tier, spill_filter=_ssd_spillable_key
                )
                logger.info(
                    "[mllm] SSD cache tier enabled on MLLM prefix cache: "
                    "dir=%s, max=%sGB",
                    self.config.ssd_cache_dir,
                    self.config.ssd_cache_max_gb,
                )

            # Install chunked prefill BEFORE MTP (MTP wraps _next,
            # chunked replaces it — MTP then wraps the chunked version)
            if self.config.chunked_prefill_tokens > 0:
                from .mllm_batch_generator import install_chunked_prefill_mllm

                install_chunked_prefill_mllm(
                    self.batch_generator,
                    budget=self.config.chunked_prefill_tokens,
                )

            # Install MTP if enabled and language model supports it
            draft_model = getattr(self, "draft_model", None)
            if (
                draft_model is not None
                and getattr(self, "draft_kind", None) == "dflash"
            ):
                # (#185) block drafter: one target forward verifies a block.
                from .mllm_dspark import install_dspark_mllm

                install_dspark_mllm(
                    self.batch_generator,
                    draft_model,
                    draft_block_size=getattr(self, "draft_block_size", None),
                )
            elif draft_model is not None:
                if getattr(self, "draft_kind", None) != "mtp":
                    raise ValueError(
                        "Continuous-batching assistant drafters require "
                        "draft_kind='mtp' or 'dflash'"
                    )
                from .mllm_batch_generator import install_mtp_mllm

                install_mtp_mllm(
                    self.batch_generator,
                    self.batch_generator.language_model,
                    num_draft_tokens=max(
                        1, (getattr(self, "draft_block_size", None) or 2) - 1
                    ),
                    draft_model=draft_model,
                    draft_block_size=getattr(self, "draft_block_size", None),
                )
            elif self.config.enable_mtp:
                lm = self.batch_generator.language_model
                if hasattr(lm, "mtp") and lm.mtp is not None:
                    from .mllm_batch_generator import install_mtp_mllm

                    install_mtp_mllm(
                        self.batch_generator,
                        lm,
                        num_draft_tokens=self.config.mtp_num_draft_tokens,
                    )

    # ========== Sync API (step-based) ==========

    def add_request(
        self,
        prompt: str,
        images: Optional[List[str]] = None,
        videos: Optional[List[str]] = None,
        audio: Optional[List[str]] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        request_id: Optional[str] = None,
        **kwargs,
    ) -> str:
        """
        Add a multimodal request to the scheduler (sync version).

        Args:
            prompt: Text prompt (should be formatted with chat template)
            images: List of image inputs (paths, URLs, base64)
            videos: List of video inputs
            audio: List of audio inputs
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            request_id: Optional custom request ID
            **kwargs: Additional generation parameters.  ``logits_processors``
                — list of callables ``(tokens, logits) -> logits`` applied
                during sampling (e.g. constrained JSON decoding).

        Returns:
            Request ID for tracking
        """
        if request_id is None:
            request_id = str(uuid.uuid4())

        # Queue cap (#39-parity): reject before creating any state so the
        # server can translate EngineBusy into a retryable 503.
        if self.queue_cap > 0 and len(self.waiting) >= self.queue_cap:
            from .engine.base import EngineBusy

            self.queue_rejections += 1
            raise EngineBusy(
                f"mllm queue at capacity ({len(self.waiting)}/"
                f"{self.queue_cap} waiting)"
            )

        from .mllm_specprefill import SpecPrefillRequestConfig

        specprefill_config = SpecPrefillRequestConfig(
            enabled=kwargs.pop("specprefill", None),
            keep_pct=kwargs.pop("specprefill_keep_pct", None),
            backbone_pct=kwargs.pop("specprefill_backbone_pct", None),
        )

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=kwargs.pop("top_k", 0),
            min_p=kwargs.pop("min_p", 0.0),
            presence_penalty=kwargs.pop("presence_penalty", 0.0),
            repetition_penalty=kwargs.pop("repetition_penalty", 1.0),
            logits_processors=kwargs.pop("logits_processors", None),
        )

        request = MLLMRequest(
            request_id=request_id,
            prompt=prompt,
            images=images,
            videos=videos,
            audio=audio,
            sampling_params=sampling_params,
            mllm_draft=bool(kwargs.pop("mllm_draft", False)),
            specprefill_config=specprefill_config,
        )

        # Text-token count: used for the status endpoint AND (load-bearing
        # since #50-parity) the prompt ceiling below. Vision tokens are
        # added during prefill — the media-aware second gate runs there.
        tokenizer = (
            self.processor.tokenizer
            if hasattr(self.processor, "tokenizer")
            else self.processor
        )
        try:
            request.num_prompt_tokens = len(tokenizer.encode(prompt))
        except Exception:
            # No longer silently zero: a broken tokenizer would disarm the
            # ceiling without a trace.
            logger.warning(
                "Could not tokenize prompt for %s — prompt ceiling not "
                "applied to this request",
                request_id,
                exc_info=True,
            )

        if (
            self.max_prompt_tokens > 0
            and request.num_prompt_tokens > self.max_prompt_tokens
        ):
            from .engine.base import PromptTooLong

            self.prompt_rejections += 1
            raise PromptTooLong(
                f"prompt is {request.num_prompt_tokens} tokens (text-only "
                f"estimate) > {self.max_prompt_tokens} "
                f"(VLLM_MLX_MAX_PROMPT_TOKENS)"
            )

        self.requests[request_id] = request
        self.waiting.append(request)

        logger.debug(
            f"Added MLLM request {request_id}: "
            f"{len(images or [])} images, {len(videos or [])} videos"
        )

        return request_id

    def abort_request(self, request_id: str) -> bool:
        """
        Abort a request.

        Args:
            request_id: The request ID to abort

        Returns:
            True if request was found and aborted
        """
        request = self.requests.get(request_id)
        if request is None:
            return False

        # Signal batch generator to abort any in-progress prefill for this
        # request.  The prefill loop checks _aborted_request_ids between
        # chunks and raises PrefillAbortedError to exit early.
        if self.batch_generator is not None:
            self.batch_generator.abort_prefill(request_id)

        # Remove from waiting queue
        if request.status == RequestStatus.WAITING:
            try:
                self.waiting.remove(request)
            except ValueError:
                pass

        # Remove from batch generator.
        #
        # IMPORTANT: `abort_request` may be called from the asyncio event
        # loop (e.g. in `stream_outputs`' `finally` block on client
        # disconnect) while `scheduler.step()` — and therefore the
        # batch generator's forward pass — is running on a separate
        # executor thread (see engine_core.py: loop.run_in_executor).
        #
        # Calling `batch_generator.remove([uid])` eagerly here would
        # trigger `active_batch.filter(...)`, which creates an
        # `mx.array` and submits Metal work.  If the scheduler thread
        # has an open Metal encoder mid-forward-pass, two threads
        # submit to the same stream concurrently and Metal asserts
        # with ``encodeSignalEvent:value: with uncommitted encoder``,
        # aborting the process.
        #
        # Instead we defer the removal to the scheduler thread: it
        # will drain the queue at the next safe boundary (start of
        # step(), before any forward pass).
        if request_id in self.request_id_to_uid:
            uid = self.request_id_to_uid[request_id]
            if self.batch_generator is not None:
                self.batch_generator.schedule_removal([uid])
            _repstop = getattr(self, "_repstop", None)
            if _repstop is not None:
                _repstop.discard(uid)
            del self.uid_to_request_id[uid]
            del self.request_id_to_uid[request_id]

        if request_id in self.running:
            del self.running[request_id]

        # Credit in-flight tokens so dashboard metrics stay accurate
        # (without this, aborted requests' tokens vanish from /v1/status).
        if request.num_output_tokens > 0:
            self.total_completion_tokens += request.num_output_tokens
            self.total_prompt_tokens += request.num_prompt_tokens

        # Mark as aborted
        request.status = RequestStatus.FINISHED_ABORTED
        self.finished_req_ids.add(request_id)
        self.requests.pop(request_id, None)

        self._detokenizer_pool.pop(request_id, None)

        # Signal output queue
        if request_id in self.output_queues:
            try:
                self.output_queues[request_id].put_nowait(None)
            except asyncio.QueueFull:
                pass

        logger.debug(f"Aborted request {request_id}")
        return True

    def has_requests(self) -> bool:
        """Check if there are any pending or running requests."""
        return bool(self.waiting or self.running)

    def get_num_waiting(self) -> int:
        """Get number of waiting requests."""
        return len(self.waiting)

    def get_num_running(self) -> int:
        """Get number of running requests."""
        return len(self.running)

    def _schedule_waiting(self) -> List[MLLMRequest]:
        """
        Move requests from waiting queue to running.

        Returns:
            List of requests that were scheduled
        """
        self._ensure_batch_generator()

        scheduled = []
        batch_requests = []

        while self.waiting and len(self.running) < self.config.max_num_seqs:
            request = self.waiting.popleft()

            # Create batch request
            batch_req = MLLMBatchRequest(
                uid=-1,  # Will be assigned by batch generator
                request_id=request.request_id,
                prompt=request.prompt,
                images=request.images,
                videos=request.videos,
                audio=request.audio,
                max_tokens=request.sampling_params.max_tokens,
                temperature=request.sampling_params.temperature,
                top_p=request.sampling_params.top_p,
                top_k=request.sampling_params.top_k,
                min_p=request.sampling_params.min_p,
                presence_penalty=request.sampling_params.presence_penalty,
                repetition_penalty=request.sampling_params.repetition_penalty,
                logits_processors=request.sampling_params.logits_processors,
                mllm_draft=request.mllm_draft,
                specprefill_config=request.specprefill_config,
            )
            batch_requests.append(batch_req)

            request.status = RequestStatus.RUNNING
            self.running[request.request_id] = request
            scheduled.append(request)

            self.total_prompt_tokens += request.num_prompt_tokens

        # Insert into batch generator
        if batch_requests and self.batch_generator is not None:
            uids = self.batch_generator.insert(batch_requests)

            for uid, request in zip(uids, scheduled):
                self.request_id_to_uid[request.request_id] = uid
                self.uid_to_request_id[uid] = request.request_id
                request.batch_uid = uid

                logger.debug(f"Scheduled request {request.request_id} (uid={uid})")

        return scheduled

    def _process_batch_responses(
        self, responses: List[MLLMBatchResponse]
    ) -> Tuple[List[RequestOutput], Set[str]]:
        """
        Process responses from batch generator.

        Args:
            responses: List of MLLMBatchResponse objects

        Returns:
            Tuple of (outputs, finished_request_ids)
        """
        outputs = []
        finished_ids = set()

        tokenizer = (
            self.processor.tokenizer
            if hasattr(self.processor, "tokenizer")
            else self.processor
        )

        for response in responses:
            request_id = self.uid_to_request_id.get(response.uid)
            if request_id is None:
                continue

            request = self.running.get(request_id)
            if request is None:
                continue

            if response.specprefill_outcome is not None:
                request.specprefill_outcome = response.specprefill_outcome
            # Prefix-cache hit size, stamped by the generator (#119); report it
            # as usage.prompt_tokens_details.cached_tokens like the text path.
            cached = getattr(response, "cached_tokens", None)
            if cached:
                request.cached_tokens = int(cached)
            # add_request counted the text-only prompt; the generator reports
            # the processor-expanded length (vision tokens included) (#115).
            expanded = getattr(response, "prompt_tokens", None)
            if expanded and response.finish_reason != "error":
                diff = expanded - request.num_prompt_tokens
                if diff:
                    self.total_prompt_tokens += diff
                    request.num_prompt_tokens = expanded

            # Handle error responses from failed preprocessing
            if response.finish_reason == "error":
                output = RequestOutput(
                    request_id=request_id,
                    new_token_ids=[],
                    new_text="",
                    output_token_ids=[],
                    prompt_tokens=0,
                    completion_tokens=0,
                    finished=True,
                    finish_reason="error",
                    specprefill_outcome=request.specprefill_outcome,
                    error_kind=response.error_kind,
                )
                request.status = RequestStatus.FINISHED_ABORTED
                request.output_text = ""
                request.finish_reason = "error"
                finished_ids.add(request_id)
                self.num_requests_processed += 1
                logger.warning(f"Request {request_id} failed during preprocessing")
                outputs.append(output)
                continue

            # Append token to request
            request.output_tokens.append(response.token)
            request.num_output_tokens = len(request.output_tokens)

            # Repetition-detection stop (env-gated VLLM_MLX_REPDETECT=1):
            # consumer-side hook mirroring the text scheduler's (PATCHES.md
            # #98) — the MLLM path was the one generation path without the
            # rail. #89 semantics preserved: a hit while a schema grammar is
            # mid-value reports "length" (truncated JSON must not read as a
            # clean stop), otherwise "stop".
            forced_finish_reason = None
            # getattr: fork tests build schedulers via __new__ and set only
            # what they exercise.
            _repstop = getattr(self, "_repstop", None)
            if (
                response.finish_reason is None
                and _repstop is not None
                and _repstop.enabled
            ):
                rep_hit = _repstop.observe(
                    response.uid, response.token, request.num_output_tokens
                )
                if rep_hit is not None:
                    rep_mid_grammar = grammar_unterminated(
                        request.sampling_params.logits_processors
                    )
                    forced_finish_reason = "length" if rep_mid_grammar else "stop"
                    logger.warning(
                        f"[repetition-stop] request={request_id[:12]} "
                        f"uid={response.uid}: period={rep_hit[0]} tokens "
                        f"x {rep_hit[1]} repeats at "
                        f"{request.num_output_tokens} generated tokens — "
                        f"forcing {forced_finish_reason} (mllm path)"
                        + (
                            " (schema grammar still mid-value; refusing to "
                            "report truncated JSON as a clean stop)"
                            if rep_mid_grammar
                            else ""
                        )
                    )
                    try:
                        from .metrics import metrics as _rs_metrics

                        _rs_metrics.observe_repetition_stop()
                        if rep_mid_grammar:
                            _rs_metrics.observe_grammar_stop_suppressed(
                                source="repetition"
                            )
                    except Exception:
                        pass
                    # The generator does not know about consumer-forced
                    # stops — retire the row at the next safe boundary
                    # (same deferred mechanism as abort_request; an eager
                    # remove() from here could race an open Metal encoder).
                    if self.batch_generator is not None:
                        self.batch_generator.schedule_removal([response.uid])
            if response.mtp_attempted:
                request.mtp_drafts += response.mtp_attempted_count
            if response.from_draft:
                request.mtp_accepted += 1

            if request.first_token_time is None and request.num_output_tokens > 0:
                request.first_token_time = time.time()

            # Decode the new token using streaming detokenizer (UTF-8 safe).
            # Skip stop tokens — they are not content.
            if response.finish_reason == "stop":
                new_text = ""
            else:
                if request_id not in self._detokenizer_pool:
                    detok = NaiveStreamingDetokenizer(tokenizer)
                    self._detokenizer_pool[request_id] = detok
                detok = self._detokenizer_pool[request_id]
                detok.add_token(response.token)
                new_text = detok.last_segment

            # Create output
            output = RequestOutput(
                request_id=request_id,
                new_token_ids=[response.token],
                new_text=new_text,
                output_token_ids=request.output_tokens,
                prompt_tokens=request.num_prompt_tokens,
                completion_tokens=request.num_output_tokens,
                mtp_drafts=request.mtp_drafts,
                mtp_accepted=request.mtp_accepted,
                specprefill_outcome=request.specprefill_outcome,
                cached_tokens=getattr(request, "cached_tokens", 0) or 0,
                # Grammar verdict for THIS chunk, recorded at production time
                # (#89) — see the field docstring on RequestOutput for why the
                # consumer must not read it live off the collector.
                grammar_unterminated=grammar_unterminated(
                    request.sampling_params.logits_processors
                ),
            )

            # Check if finished (a repetition-stop hit forces completion the
            # same way a generator-reported reason does)
            effective_finish_reason = response.finish_reason or forced_finish_reason
            if effective_finish_reason is not None:
                if effective_finish_reason == "stop":
                    request.status = RequestStatus.FINISHED_STOPPED
                elif effective_finish_reason == "length":
                    request.status = RequestStatus.FINISHED_LENGTH_CAPPED

                output.finished = True
                output.finish_reason = effective_finish_reason
                finished_ids.add(request_id)

                # Finalize streaming detokenizer and get full output
                detok = self._detokenizer_pool.pop(request_id, None)
                if detok is not None:
                    detok.finalize()
                    output.output_text = detok.text
                else:
                    output.output_text = tokenizer.decode(request.output_tokens)
                request.output_text = output.output_text
                request.finish_reason = effective_finish_reason

                self.total_completion_tokens += request.num_output_tokens
                self.num_requests_processed += 1

                logger.debug(
                    f"Request {request_id} finished: {effective_finish_reason}, "
                    f"{request.num_output_tokens} tokens"
                )

            outputs.append(output)

        return outputs, finished_ids

    def _cleanup_finished(self, finished_ids: Set[str]) -> None:
        """Clean up finished requests."""
        for request_id in finished_ids:
            # Remove from running
            if request_id in self.running:
                del self.running[request_id]

            # Drain from requests dict to prevent linear memory growth
            self.requests.pop(request_id, None)

            # Remove UID mappings
            if request_id in self.request_id_to_uid:
                uid = self.request_id_to_uid[request_id]
                _repstop = getattr(self, "_repstop", None)
                if _repstop is not None:
                    _repstop.discard(uid)
                if uid in self.uid_to_request_id:
                    del self.uid_to_request_id[uid]
                del self.request_id_to_uid[request_id]

            # Clean up detokenizer pool (handles abort/timeout cases)
            self._detokenizer_pool.pop(request_id, None)

            # Track as finished
            self.finished_req_ids.add(request_id)
            self.requests.pop(request_id, None)

        # Clear Metal buffer pool after cleanup to release memory
        if finished_ids:
            mx.clear_cache()

    def step(self) -> MLLMSchedulerOutput:
        """
        Execute one scheduling step.

        This method:
        1. Schedules waiting requests into the batch
        2. Runs one generation step via MLLMBatchGenerator
        3. Processes outputs and handles finished requests

        Returns:
            MLLMSchedulerOutput with results of this step
        """
        output = MLLMSchedulerOutput()

        # Drain any deferred removals queued from other threads (e.g.
        # the asyncio event loop during client-disconnect aborts).
        # This MUST run before any forward pass to avoid the Metal
        # ``encodeSignalEvent: uncommitted encoder`` race.  See
        # `abort_request` and `MLLMBatchGenerator.schedule_removal`.
        if self.batch_generator is not None:
            self.batch_generator.process_pending_removals()
            # #48 relief at the step head (decode-phase drift; the mid-
            # prefill and pre-encode hooks live inside the generator —
            # this branch runs a whole batch prefill within ONE step, so
            # a step-level hook alone would be blind mid-ramp).
            self.batch_generator.maybe_relieve_pressure()

        # Schedule waiting requests
        scheduled = self._schedule_waiting()
        output.scheduled_request_ids = [r.request_id for r in scheduled]
        output.num_scheduled_tokens = sum(r.num_prompt_tokens for r in scheduled)

        # Run generation step if we have running requests
        if self.batch_generator is not None and self.running:
            responses = self.batch_generator.next()
            output.has_work = True

            if responses:
                outputs, finished_ids = self._process_batch_responses(responses)
                output.outputs = outputs
                output.finished_request_ids = finished_ids

                # Push to async queues
                for req_output in outputs:
                    queue = self.output_queues.get(req_output.request_id)
                    if queue is not None:
                        try:
                            queue.put_nowait(req_output)
                            if req_output.finished:
                                queue.put_nowait(None)  # Signal end
                        except asyncio.QueueFull:
                            pass

                self._cleanup_finished(finished_ids)
                if finished_ids:
                    mx.clear_cache()

        # Adaptive periodic cache clear: scale inversely with concurrency
        # to prevent Metal buffer pool growth during long generations
        active_seqs = len(self.running)
        min_interval = max(4, self._clear_cache_interval // 4)
        effective_interval = max(
            min_interval, self._clear_cache_interval // max(1, active_seqs // 8)
        )

        self._step_count += 1
        if self._step_count % effective_interval == 0:
            mx.clear_cache()

        # Clear finished tracking for next step
        self.finished_req_ids = set()

        # Count only steps that complete without raising, mirroring
        # AsyncEngineCore._steps_executed (engine_core.py), which increments
        # after self.scheduler.step() returns successfully rather than
        # before calling it. A step that raises partway through (e.g. an
        # unrecoverable forward-pass error -- see
        # _fail_requests_after_step_error) never did the scheduling/
        # generation work "steps_executed" is meant to count, so it must
        # not be counted.
        self._steps_executed += 1

        return output

    def _fail_requests_after_step_error(self, error: Exception) -> None:
        """Terminate every request that may share a partially mutated batch.

        A model forward can update earlier cache layers before a later layer
        raises. Retrying that batch is unsafe and previously produced an
        infinite exception loop while streaming clients received heartbeats.
        """
        request_ids = list(self.requests)
        logger.error(
            "Failing %d MLLM requests after an unrecoverable scheduler step: %s",
            len(request_ids),
            error,
        )
        for request_id in request_ids:
            request = self.requests.get(request_id)
            queue = self.output_queues.get(request_id)
            if request is not None and queue is not None:
                try:
                    queue.put_nowait(
                        RequestOutput(
                            request_id=request_id,
                            output_token_ids=list(request.output_tokens),
                            output_text=request.output_text,
                            finished=True,
                            finish_reason="error",
                            prompt_tokens=request.num_prompt_tokens,
                            completion_tokens=request.num_output_tokens,
                            mtp_drafts=request.mtp_drafts,
                            mtp_accepted=request.mtp_accepted,
                        )
                    )
                except asyncio.QueueFull:
                    pass
            self.abort_request(request_id)

        # abort_request defers batch mutation for thread safety. This handler
        # runs on the scheduler loop after the failed forward has unwound, so
        # draining now is both safe and necessary before any later request.
        if self.batch_generator is not None:
            self.batch_generator.process_pending_removals()

    def get_request(self, request_id: str) -> Optional[MLLMRequest]:
        """Get a request by ID."""
        return self.requests.get(request_id)

    def remove_finished_request(self, request_id: str) -> Optional[MLLMRequest]:
        """Remove a finished request from tracking."""
        return self.requests.pop(request_id, None)

    # ========== Async API (for streaming) ==========

    async def start(self) -> None:
        """Start the async scheduler processing loop."""
        if self._running:
            return

        self._running = True
        self._processing_task = asyncio.create_task(self._process_loop())
        logger.info(
            f"MLLM Scheduler started with max_num_seqs={self.config.max_num_seqs}"
        )

    async def stop(self) -> None:
        """Stop the scheduler."""
        self._running = False
        _repstop = getattr(self, "_repstop", None)
        if _repstop is not None:
            _repstop.clear()
        task = self._processing_task
        if task:
            self._processing_task = None
            task.cancel()
            try:
                # Wait without re-raising the loop's CancelledError here:
                # asyncio keeps a raised exception alive past this step, and
                # its traceback would pin this frame and _process_loop's (and
                # through them the batch generator and the model) until after
                # BatchedEngine.stop() has tried to free them.
                await asyncio.wait([task])
            except asyncio.CancelledError:
                pass

        if self.batch_generator is not None:
            self.batch_generator.close()
            self.batch_generator = None

        if self._ssd_tier is not None:
            tier = self._ssd_tier
            aclose = getattr(tier, "aclose", None)
            if aclose is not None:
                await aclose()
            else:
                await asyncio.to_thread(tier.close)
            if self._ssd_tier is tier:
                self._ssd_tier = None
            logger.info("SSD cache tier closed")

        logger.info("MLLM Scheduler stopped")

    def is_healthy(self) -> bool:
        """True unless the processing task exited without stop() being called.

        Mirrors EngineCore.is_healthy(): the loop's inner try/except
        swallows ordinary per-step exceptions and keeps running, so a
        done-but-not-stopped task means something fatal escaped the loop.
        """
        if not self._running:
            return True
        task = self._processing_task
        return task is None or not task.done()

    async def _promote_ssd_candidates(self, bg: Any) -> int:
        """(#193) Promote SSD entries for queued, preprocessed text requests
        whose RAM lookup would miss (or serve less), before the step that
        fetches them. The disk read runs on a worker thread (numpy only);
        the rebuild and publish run here, on the thread that owns the MLX
        streams. Each request is considered once. Returns promotions."""
        tier = self._ssd_tier
        promoted = 0
        loop = asyncio.get_running_loop()
        for req in list(getattr(bg, "unprocessed_requests", ())):
            if req.input_ids is None or getattr(req, "_ssd_checked", False):
                continue
            req._ssd_checked = True
            try:
                cand = bg.ssd_promotion_candidate(req)
            except Exception:
                logger.exception("[ssd_promote] candidate lookup failed")
                continue
            if cand is None:
                continue
            nbytes = cand["memory_bytes"]
            if not bg.ssd_promotion_allowed(nbytes):
                tier._stats.promotion_failures += 1
                logger.info(
                    "[ssd_promote] request=%s %.1fMB refused: memory pressure",
                    req.request_id[:12],
                    nbytes / 2**20,
                )
                continue
            tic = time.perf_counter()
            try:
                read = await loop.run_in_executor(
                    None,
                    tier.read_entry_with_auxiliary,
                    tuple(cand["matched_key"]),
                    cand["file_path"],
                )
            except Exception:
                logger.exception("[ssd_promote] disk read failed")
                read = None
            if read is None or self._ssd_tier is not tier:
                tier._stats.promotion_failures += 1
                continue
            if not bg.promote_ssd_entry(req, cand, *read):
                tier._stats.promotion_failures += 1
                continue
            tier._stats.ssd_hits += 1
            tier._index.touch(tuple(cand["matched_key"]))
            promoted += 1
            logger.info(
                "[ssd_promote] request=%s %s promote: %d/%d tokens, %.1fMB in %.2fs",
                req.request_id[:12],
                cand["match_type"],
                len(cand["matched_key"]),
                int(req.input_ids.size),
                nbytes / 2**20,
                time.perf_counter() - tic,
            )
        return promoted

    async def _process_loop(self) -> None:
        """Main async processing loop.

        MLLM models are loaded on the server/event-loop thread, so their MLX
        arrays and cache state must be consumed on that same thread.  Unlike
        the text-only EngineCore path, moving MLLM prefill to a worker crosses
        MLX stream ownership and can fail with "no Stream in current thread".

        Text-only preprocessing (Jinja2 template rendering + tokenization) is
        run BEFORE ``step()`` with ``await asyncio.sleep(0)`` yields between
        each request.  This prevents long preprocessing (10-30+ s for 40K+
        token conversations) from blocking health checks and new connections.
        """
        streams_bound = False

        def _ensure_streams_bound() -> None:
            nonlocal streams_bound
            if not streams_bound:
                bind_generation_streams()
                streams_bound = True

        loop = asyncio.get_running_loop()

        while self._running:
            try:
                # --- Early preprocessing phase ---
                # Run text-only preprocessing (Jinja2 template rendering +
                # tokenization) in a thread-pool executor so the event loop
                # stays responsive for health checks, new connections, and
                # active streaming requests.  Preprocessing is CPU-bound
                # (no MLX GPU work) and HuggingFace tokenizers are
                # thread-safe, so this is safe to offload.
                bg = self.batch_generator
                if bg is not None:
                    for req in list(getattr(bg, "unprocessed_requests", ())):
                        if (
                            req.input_ids is None
                            and not req.images
                            and not req.videos
                            and not req.audio
                        ):
                            try:
                                tic = time.perf_counter()
                                await loop.run_in_executor(
                                    None, bg._preprocess_request, req
                                )
                                elapsed = time.perf_counter() - tic
                                if elapsed > 1.0:
                                    n_tok = (
                                        req.input_ids.size
                                        if req.input_ids is not None
                                        else 0
                                    )
                                    logger.info(
                                        f"Preprocessing {req.request_id[:12]}"
                                        f": {n_tok} tokens in {elapsed:.2f}s"
                                    )
                            except Exception as e:
                                logger.error(
                                    f"Early preprocessing failed for "
                                    f"{req.request_id}: {e}"
                                )

                # --- SSD read-back phase (#193) ---
                if bg is not None and getattr(self, "_ssd_tier", None) is not None:
                    await self._promote_ssd_candidates(bg)

                # --- Step phase ---
                if self.has_requests():
                    _ensure_streams_bound()
                    tic = time.perf_counter()
                    self.step()
                    elapsed = time.perf_counter() - tic
                    if elapsed > 2.0:
                        logger.warning(
                            f"Slow MLLM step: {elapsed:.2f}s "
                            f"(waiting={len(self.waiting)}, "
                            f"running={len(self.running)})"
                        )
                    # Yield multiple event-loop cycles so that pending
                    # HTTP health checks can complete.  A single
                    # asyncio.sleep() gives only ONE _run_once() cycle,
                    # but an HTTP request needs ~3 cycles minimum:
                    #   1. accept TCP connection
                    #   2. read HTTP request / parse headers
                    #   3. run handler / write response
                    # Using repeated asyncio.sleep(0) gives many cycles
                    # with negligible wall-clock overhead (<1ms total).
                    n_yields = 10 if elapsed > 1.0 else 5
                    for _ in range(n_yields):
                        await asyncio.sleep(0)
                else:
                    # No work, wait a bit
                    await asyncio.sleep(0.01)

            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Error in MLLM process loop: {e}", exc_info=True)
                self._fail_requests_after_step_error(e)
                await asyncio.sleep(0.1)

    async def add_request_async(
        self,
        prompt: str,
        images: Optional[List[str]] = None,
        videos: Optional[List[str]] = None,
        audio: Optional[List[str]] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs,
    ) -> str:
        """
        Add a multimodal request (async version with output queue).

        Args:
            prompt: Text prompt
            images: List of image inputs
            videos: List of video inputs
            audio: List of audio inputs
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            **kwargs: Additional parameters

        Returns:
            Request ID for tracking
        """
        request_id = self.add_request(
            prompt=prompt,
            images=images,
            videos=videos,
            audio=audio,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            **kwargs,
        )

        # Create output queue for streaming
        self.output_queues[request_id] = asyncio.Queue()

        return request_id

    async def stream_outputs(
        self,
        request_id: str,
    ) -> AsyncIterator[RequestOutput]:
        """
        Stream outputs for a request.

        Args:
            request_id: The request ID to stream

        Yields:
            RequestOutput objects as tokens are generated
        """
        output_queue = self.output_queues.get(request_id)
        if output_queue is None:
            return

        finished_normally = False
        try:
            while True:
                output = await output_queue.get()
                if output is None:
                    finished_normally = True
                    break
                if output.finished:
                    finished_normally = True
                    yield output
                    break
                yield output
        finally:
            if not finished_normally:
                logger.info(f"Aborting orphaned MLLM request {request_id}")
                self.abort_request(request_id)
            # Cleanup queue
            if request_id in self.output_queues:
                del self.output_queues[request_id]

    async def generate(
        self,
        prompt: str,
        images: Optional[List[str]] = None,
        videos: Optional[List[str]] = None,
        audio: Optional[List[str]] = None,
        **kwargs,
    ) -> RequestOutput:
        """
        Generate complete output for a request (non-streaming).

        Args:
            prompt: Text prompt
            images: Image inputs
            videos: Video inputs
            audio: Audio inputs
            **kwargs: Generation parameters

        Returns:
            Final RequestOutput
        """
        request_id = await self.add_request_async(
            prompt=prompt,
            images=images,
            videos=videos,
            audio=audio,
            **kwargs,
        )

        # Collect all outputs
        final_output = None
        async for output in self.stream_outputs(request_id):
            final_output = output
            if output.finished:
                break

        if final_output is None:
            # Create empty output on error
            final_output = RequestOutput(
                request_id=request_id,
                output_text="",
                finished=True,
                finish_reason="error",
            )

        # Cleanup
        if request_id in self.requests:
            del self.requests[request_id]

        # Translate the media-aware ceiling breach (raised mid-generator,
        # after prepare_inputs measured the TRUE token count) into the
        # typed error so non-stream callers get a real 400.
        if (
            final_output.finish_reason == "error"
            and getattr(final_output, "error_kind", None) == "prompt_too_long"
        ):
            from .engine.base import PromptTooLong

            raise PromptTooLong(
                "prompt exceeds VLLM_MLX_MAX_PROMPT_TOKENS "
                "(media-aware token count measured at prefill)"
            )

        return final_output

    # ========== Stats and utilities ==========

    def get_running_requests_info(self) -> List[Dict[str, Any]]:
        """Per-request details for status endpoint."""
        now = time.time()
        result = []

        # Waiting requests
        for req in self.waiting:
            result.append(
                {
                    "request_id": req.request_id,
                    "status": "waiting",
                    "phase": "queued",
                    "elapsed_s": round(now - req.arrival_time, 2),
                    "prompt_tokens": req.num_prompt_tokens,
                    "completion_tokens": 0,
                    "max_tokens": req.sampling_params.max_tokens,
                    "progress": 0.0,
                    "tokens_per_second": None,
                    "ttft_s": None,
                    "cache_hit_type": None,
                    "cached_tokens": 0,
                }
            )

        # Running requests
        for req in self.running.values():
            n_out = req.num_output_tokens
            elapsed = now - req.arrival_time

            if n_out == 0:
                phase = "prefill"
            else:
                phase = "generation"

            tok_s = None
            ttft = None
            if req.first_token_time is not None:
                ttft = round(req.first_token_time - req.arrival_time, 3)
                gen_elapsed = now - req.first_token_time
                if gen_elapsed > 0 and n_out > 0:
                    tok_s = round(n_out / gen_elapsed, 1)

            max_tokens = req.sampling_params.max_tokens
            if phase == "prefill" and self.batch_generator is not None:
                pp = self.batch_generator.get_prefill_progress(req.request_id)
                if pp is not None:
                    progress = round(pp[0] / pp[1], 3) if pp[1] > 0 else 0.0
                else:
                    progress = 0.0
            else:
                progress = round(n_out / max_tokens, 3) if max_tokens > 0 else 0.0

            result.append(
                {
                    "request_id": req.request_id,
                    "status": "running",
                    "phase": phase,
                    "elapsed_s": round(elapsed, 2),
                    "prompt_tokens": req.num_prompt_tokens,
                    "completion_tokens": n_out,
                    "max_tokens": max_tokens,
                    "progress": min(progress, 1.0),
                    "tokens_per_second": tok_s,
                    "ttft_s": ttft,
                    "cache_hit_type": None,
                    "cached_tokens": getattr(req, "cached_tokens", 0) or 0,
                }
            )

        return result

    def get_stats(self) -> Dict[str, Any]:
        """Get scheduler statistics."""
        stats = {
            "num_waiting": len(self.waiting),
            "num_running": len(self.running),
            "num_finished": len(self.finished_req_ids),
            "num_requests_processed": self.num_requests_processed,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "steps_executed": self._steps_executed,
            "requests": self.get_running_requests_info(),
            # Rail counters (#61-#63 parity with the LLM scheduler);
            # steps_executed is upstream's (#749), above.
            "queue_cap": self.queue_cap,
            "queue_rejections": self.queue_rejections,
            "max_prompt_tokens": self.max_prompt_tokens,
            "prompt_rejections": self.prompt_rejections,
        }

        if self.batch_generator is not None:
            batch_stats = self.batch_generator.stats()
            stats["batch_generator"] = batch_stats.to_dict()
            # Vision embedding cache stats from batch generator
            vec_stats = self.batch_generator.get_vision_cache_stats()
            stats["vision_embedding_cache"] = vec_stats
            if hasattr(self.batch_generator, "get_mtp_stats"):
                stats["mtp"] = self.batch_generator.get_mtp_stats()
            stats["specprefill"] = self.batch_generator.get_specprefill_stats()
            # Generator-side rail counters: the media-aware ceiling gate
            # lives on the generator; fold its rejections into the total.
            stats["prompt_rejections"] += getattr(
                self.batch_generator, "prompt_rejections", 0
            )
            stats["vision_encodes_deferred"] = getattr(
                self.batch_generator, "vision_encodes_deferred", 0
            )

        # Include Metal memory stats
        try:
            if mx.metal.is_available():
                active_gb = round(mx.get_active_memory() / 1e9, 2)
                peak_gb = round(mx.get_peak_memory() / 1e9, 2)
                cache_gb = round(mx.get_cache_memory() / 1e9, 2)
                stats["metal_active_memory_gb"] = active_gb
                stats["metal_peak_memory_gb"] = peak_gb
                stats["metal_cache_memory_gb"] = cache_gb
        except Exception:
            active_gb = 0
            cache_gb = 0

        # KV prefix cache stats for /v1/status and monitoring UI.
        if self.batch_generator is not None:
            prefix_stats = dict(self.batch_generator.get_prefix_cache_stats())
            # Fold the pressure/admission counters into the cache block the
            # Prometheus exporter reads (metrics.py picks the active cache
            # dict — same keys the LLM branch's system_kv_cache carries).
            prefix_stats["pressure_evictions"] = getattr(
                self.batch_generator, "pressure_evictions", 0
            )
            prefix_stats["pressure_cache_clears"] = getattr(
                self.batch_generator, "pressure_cache_clears", 0
            )
            prefix_stats["admission_deferrals"] = getattr(
                self.batch_generator, "vision_encodes_deferred", 0
            )
        else:
            prefix_stats = {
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
        stats["memory_aware_cache"] = prefix_stats

        return stats

    def clear_runtime_caches(self) -> Dict[str, bool]:
        """Clear runtime caches without resetting scheduler/request state."""
        cleared = {
            "vision_cache": False,
            "prefix_cache": False,
        }
        if (
            self.batch_generator is not None
            and self.batch_generator.vision_cache is not None
        ):
            self.batch_generator.vision_cache.clear()
            cleared["vision_cache"] = True
        if (
            self.batch_generator is not None
            and self.batch_generator.prefix_cache is not None
        ):
            self.batch_generator.prefix_cache.clear()
            cleared["prefix_cache"] = True
        return cleared

    def reset(self) -> None:
        """Reset the scheduler state."""
        # Abort all requests
        for request_id in list(self.requests.keys()):
            self.abort_request(request_id)

        self.waiting.clear()
        self.running.clear()
        self.requests.clear()
        self.finished_req_ids.clear()
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()
        self._detokenizer_pool.clear()

        if self.batch_generator is not None:
            if self.batch_generator.vision_cache is not None:
                self.batch_generator.vision_cache.clear()
            self.batch_generator.close()
            self.batch_generator = None
