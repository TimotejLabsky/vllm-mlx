"""Block (DSpark / DFlash) speculative decoding on the batched MLLM path (#185).

Inkling 2 ships ``mtp.safetensors``, which mlx-vlm loads as the
``inkling2_dspark`` drafter: a 3-layer block drafter fed by the target's
hidden states at a few tapped layers. It proposes up to ``block_size - 1``
tokens per round; one target forward verifies them all. The MTP integration
(``install_mtp_mllm``) drafts one token per step, so the dflash kind needs its
own driver.

The round itself is mlx-vlm's ``DFlashBatch.step``: draft, verify with hidden
capture, acceptance walk, and the cache transaction that commits accepted
tokens and rolls back the rest (including Inkling's recurrent
``ArraysCache`` state). This module owns what the fork's generator needs
around it:

- per-request drafter state (pending target features + draft caches), keyed
  by uid so requests join and leave the continuous batch freely; a
  ``DFlashBatch`` view is assembled for each round;
- the token contract of the generator: ``_step(y)`` feeds the pending token
  ``y`` and returns the next pending token. A round feeds ``y`` plus the
  accepted drafts and returns the new bonus, so the wrapped ``_next`` emits
  the accepted drafts right after ``y`` in the same call (stop tokens and
  ``max_tokens`` checked per token);
- a plain step that still captures target features whenever a round cannot
  run (logits processors, mixed sampling settings, media, a finishing row),
  so the drafter's context stays continuous; it also bootstraps new rows.
  Measured on Inkling: drafter context beyond the recent tail adds nothing
  (last 64 positions == full prompt), so prefill is not captured.

T=0 output is not byte-identical to plain decoding: the 8-token verify
forward rounds differently from single-token decode, and near-ties (top-2
logit gap 0.007-0.07 at every observed divergence) resolve differently.
Sampled requests stay exact in distribution: a draft is accepted only when
the target's own sample at that position equals it.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx

logger = logging.getLogger(__name__)

# Consecutive round failures before the drafter is switched off (as #159).
_DISABLE_AFTER_ERRORS = 8
# Pending target features kept per row while rounds cannot run. Past this
# the row's draft context restarts from the most recent positions.
_MAX_PENDING_HIDDEN = 256
# mlx-vlm's block-size controller reads the last 8 rounds; keep a bounded
# history so a long-lived server does not grow these lists forever.
_ROUND_HISTORY = 64


@dataclass
class _RowState:
    hidden: mx.array  # (1, n, features): committed positions not yet drafted on
    draft_cache: List[Any] = field(default_factory=list)


def _sampling_key(request: Any) -> Tuple[float, float, int, float]:
    return (
        float(getattr(request, "temperature", 0.0) or 0.0),
        float(getattr(request, "top_p", 1.0) or 1.0),
        int(getattr(request, "top_k", 0) or 0),
        float(getattr(request, "min_p", 0.0) or 0.0),
    )


def install_dspark_mllm(
    batch_gen: Any,
    draft_model: Any,
    draft_block_size: Optional[int] = None,
) -> None:
    """Install block speculative decoding on an ``MLLMBatchGenerator``."""
    from mlx_vlm.speculative.common import _SpeculativeSamplerRNG
    from mlx_vlm.speculative.dflash import (
        DFlashBatch,
        _dflash_block_total,
        _supports_positioned_target_sampling,
    )

    from .mllm_batch_generator import MLLMBatchResponse
    from .scheduler import make_sampler

    language_model = batch_gen.language_model
    target_layer_ids = list(draft_model.config.target_layer_ids)
    draft_model.reset(batch_gen.model)
    block_total = _dflash_block_total(draft_model, draft_block_size)
    initial_block_size = getattr(draft_model, "dflash_initial_block_size", None)
    samplers_by_key: Dict[Tuple, Callable] = {}

    # Rows that opted in batch only with rows that opted in (as #159).
    batch_gen._require_uniform_mllm_draft = True
    # Keeps media SpecPrefill off drafted requests (_specprefill_eligibility).
    batch_gen._mtp_runtime_implementation = "external_assistant"

    rows: Dict[int, _RowState] = {}
    deferred: Dict[int, List[int]] = {}
    rng_by_key: Dict[Tuple, Any] = {}
    stats_lock = threading.Lock()
    stats = {
        "rounds": 0,
        "drafted": 0,
        "accepted": 0,
        "emitted": 0,
        "capture_steps": 0,
        "errors": 0,
    }
    bypass = {
        "not_requested": 0,
        "media": 0,
        "logits_processors": 0,
        "mixed_sampling": 0,
        "finishing_row": 0,
        "prefill": 0,
    }
    failure = {"consecutive": 0, "disabled_reason": None}
    placeholder_logprobs = mx.zeros((1,))

    def _get_stats() -> Dict[str, Any]:
        with stats_lock:
            s = dict(stats)
            b = dict(bypass)
        drafted = s["drafted"]
        return {
            "enabled": True,
            "implementation": "dspark",
            "draft_kind": "dflash",
            "block_size": block_total,
            **s,
            "acceptance_rate": s["accepted"] / drafted if drafted else 0.0,
            "tokens_per_round": (
                (s["accepted"] + s["rounds"]) / s["rounds"] if s["rounds"] else 0.0
            ),
            "bypass_counts": b,
            "disabled": failure["disabled_reason"] is not None,
            "disabled_reason": failure["disabled_reason"],
        }

    batch_gen.get_mtp_stats = _get_stats

    def _count(kind: str) -> None:
        with stats_lock:
            bypass[kind] += 1

    def _append_hidden(uid: int, features: mx.array) -> None:
        state = rows.get(uid)
        if state is None:
            rows[uid] = _RowState(features, draft_model.make_cache())
            return
        hidden = mx.concatenate([state.hidden, features], axis=1)
        if hidden.shape[1] > _MAX_PENDING_HIDDEN:
            # Restart this row's draft context from the recent tail.
            hidden = mx.contiguous(hidden[:, -_MAX_PENDING_HIDDEN:])
            state.draft_cache = draft_model.make_cache()
        state.hidden = hidden

    def _sample(logits, logits_processors, output_tokens, samplers):
        """The base ``_step`` sampling tail, unchanged."""
        if logits_processors and output_tokens and any(logits_processors):
            processed = []
            for e in range(logits.shape[0]):
                row = logits[e : e + 1]
                for processor in logits_processors[e] or ():
                    row = processor(mx.array(output_tokens[e]), row)
                processed.append(row)
            logits = mx.concatenate(processed, axis=0)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        if samplers and any(samplers):
            sampled = mx.concatenate(
                [
                    (samplers[e] or batch_gen.sampler)(logprobs[e : e + 1])
                    for e in range(logprobs.shape[0])
                ],
                axis=0,
            )
        else:
            sampled = batch_gen.sampler(logprobs)
        return sampled, list(logprobs)

    def _capture_step(
        input_tokens, cache, uids, logits_processors, output_tokens, samplers
    ):
        """One ordinary decode step that also records the drafter's features."""
        output = language_model(
            input_tokens, cache=cache, capture_layer_ids=target_layer_ids
        )
        features = mx.concatenate(output.hidden_states, axis=-1)
        for row, uid in enumerate(uids):
            _append_hidden(uid, features[row : row + 1, -1:])
        with stats_lock:
            stats["capture_steps"] += 1
        return _sample(
            output.logits[:, -1, :], logits_processors, output_tokens, samplers
        )

    def _round(
        input_tokens, cache, uids, budgets, positions, request
    ) -> List[List[int]]:
        key = _sampling_key(request)
        greedy = key[0] == 0.0
        sampler = samplers_by_key.get(key)
        if sampler is None:
            temp, top_p, top_k, min_p = key
            sampler = make_sampler(temp=temp, top_p=top_p, top_k=top_k, min_p=min_p)
            samplers_by_key[key] = sampler
        view = DFlashBatch.__new__(DFlashBatch)
        view.model = language_model
        view.draft = draft_model
        view.cache = cache
        view.hidden = [rows[uid].hidden for uid in uids]
        view.bonus = input_tokens[:, 0].tolist()
        view.block_size = block_total
        view.initial_block_size = initial_block_size
        view.sampler = sampler
        view.dtype = input_tokens.dtype
        view.greedy = greedy
        view.positioned_sampling = _supports_positioned_target_sampling(sampler)
        rng = rng_by_key.get(key)
        if rng is None:
            rng = _SpeculativeSamplerRNG(
                draft_model, enabled=not greedy and not view.positioned_sampling
            )
            rng_by_key[key] = rng
        view.sampler_rng = rng
        view.draft_caches = [rows[uid].draft_cache for uid in uids]
        drafted_before = len(getattr(draft_model, "draft_lens", []) or [])
        tokens = view.step(budgets, positions)
        for row, uid in enumerate(uids):
            rows[uid].hidden = view.hidden[row]
        accept_lens = draft_model.accept_lens
        draft_lens = draft_model.draft_lens
        with stats_lock:
            stats["rounds"] += 1
            stats["drafted"] += int(sum(draft_lens[drafted_before:]))
            stats["accepted"] += int(sum(accept_lens[drafted_before:]))
        if len(accept_lens) > _ROUND_HISTORY:
            del accept_lens[:-_ROUND_HISTORY]
            del draft_lens[:-_ROUND_HISTORY]
        return tokens

    def _dspark_step(
        input_tokens: mx.array,
        cache: List[Any],
        logits_processors=None,
        output_tokens=None,
        samplers=None,
        rope_deltas=None,
    ):
        if input_tokens.ndim == 1:
            input_tokens = input_tokens[:, None]
        batch = batch_gen.active_batch
        orig_kwargs = {"rope_deltas": rope_deltas} if rope_deltas is not None else {}

        def plain():
            return _orig_step(
                input_tokens, cache, logits_processors, output_tokens, samplers,
                **orig_kwargs,
            )  # fmt: skip

        if input_tokens.shape[1] != 1 or batch is None:
            _count("prefill")
            return plain()
        requests = list(batch.requests)
        uids = list(batch.uids)
        if len(uids) != input_tokens.shape[0]:
            return plain()
        if failure["disabled_reason"] is not None or not all(
            r.mllm_draft for r in requests
        ):
            _count("not_requested")
            for uid in uids:
                rows.pop(uid, None)
            return plain()
        if (
            any(r.has_media for r in requests)
            or rope_deltas is not None
            or batch.decode_rope_deltas is not None
        ):
            _count("media")
            for uid in uids:
                rows.pop(uid, None)
            return plain()

        # Tokens a round may return per row: what is left after the pending
        # token, which the caller emits this step.
        budgets = [
            int(m) - int(n) - 1 for m, n in zip(batch.max_tokens, batch.num_tokens)
        ]
        reason = None
        if logits_processors and any(logits_processors):
            reason = "logits_processors"
        elif len({_sampling_key(r) for r in requests}) != 1:
            reason = "mixed_sampling"
        else:
            pending = input_tokens[:, 0].tolist()
            if min(budgets) <= 0 or any(t in batch_gen.stop_tokens for t in pending):
                # A row finishes on its pending token: the base path emits
                # it and stores the row's cache, which must not contain
                # drafts committed after it.
                reason = "finishing_row"
        if reason is not None or any(uid not in rows for uid in uids):
            if reason is not None:
                _count(reason)
            return _capture_step(
                input_tokens, cache, uids, logits_processors, output_tokens, samplers
            )

        positions = [int(n) + 1 for n in batch.num_tokens]
        try:
            tokens = _round(input_tokens, cache, uids, budgets, positions, requests[0])
        except Exception as e:
            # DFlashBatch.step aborts its cache transaction before raising,
            # so the batch cache is as it was; decode this step plainly.
            for uid in uids:
                rows.pop(uid, None)
            with stats_lock:
                stats["errors"] += 1
            failure["consecutive"] += 1
            logger.warning("[DSpark-MLLM] round failed: %s", e)
            if (
                failure["consecutive"] >= _DISABLE_AFTER_ERRORS
                and failure["disabled_reason"] is None
            ):
                failure["disabled_reason"] = f"{type(e).__name__}: {e}"
                logger.error(
                    "[DSpark-MLLM] DISABLED for this process after %d consecutive "
                    "round failures; decoding continues without speculation. "
                    "Last error: %s",
                    failure["consecutive"],
                    failure["disabled_reason"],
                    exc_info=True,
                )
            return plain()
        failure["consecutive"] = 0

        new_pending = []
        for uid, row in zip(uids, tokens):
            # row = accepted drafts + the new bonus (not yet in the cache).
            deferred[uid] = list(row[:-1])
            new_pending.append(int(row[-1]))
        with stats_lock:
            stats["emitted"] += sum(len(row) for row in tokens)
        y = mx.array(new_pending, dtype=input_tokens.dtype)
        return y, [placeholder_logprobs] * len(uids)

    _orig_step = batch_gen._step
    _inner_next = batch_gen._next

    def _dspark_next():
        if batch_gen.active_batch is None:
            rows.clear()
            deferred.clear()
        elif deferred:
            # Every _step is followed by emitting the batch's pending tokens in
            # the same call, so nothing should be left over from the last one.
            logger.warning(
                "[DSpark-MLLM] %d row(s) had drafted tokens left unemitted",
                len(deferred),
            )
        responses = _inner_next()
        batch = batch_gen.active_batch
        out: List[Any] = []
        end_uids: Dict[int, int] = {}
        for r in responses:
            out.append(r)
            tokens = deferred.pop(r.uid, None)
            if not tokens or r.finish_reason is not None or batch is None:
                continue
            try:
                e = batch.uids.index(r.uid)
            except ValueError:
                continue
            req = batch.requests[e]
            for k, token in enumerate(tokens):
                batch.num_tokens[e] += 1
                req.num_tokens = batch.num_tokens[e]
                req.output_tokens.append(token)
                finish = None
                if token in batch_gen.stop_tokens:
                    finish = "stop"
                elif batch.num_tokens[e] >= batch.max_tokens[e]:
                    finish = "length"
                out.append(
                    MLLMBatchResponse(
                        uid=r.uid,
                        request_id=r.request_id,
                        token=token,
                        logprobs=placeholder_logprobs,
                        finish_reason=finish,
                        from_draft=True,
                        specprefill_outcome=r.specprefill_outcome,
                    )
                )
                if finish:
                    # Committed but never emitted: the rest of this round.
                    end_uids[r.uid] = len(tokens) - k - 1
                    break
        if end_uids and batch is not None:
            end_idx = [e for e, uid in enumerate(batch.uids) if uid in end_uids]
            for e in end_idx:
                # The completion store trims the row back by num_tokens; the
                # cache also holds the drafts committed after the last one
                # emitted. The row leaves the batch right after.
                batch.num_tokens[e] += end_uids[batch.uids[e]]
            batch_gen._maybe_store_prefix_cache(batch, end_idx)
            for uid in end_uids:
                rows.pop(uid, None)
                batch_gen._prefill_progress.pop(
                    batch.request_ids[batch.uids.index(uid)], None
                )
            keep = [e for e, uid in enumerate(batch.uids) if uid not in end_uids]
            if keep:
                batch.filter(keep)
            else:
                batch_gen.active_batch = None
        active = set(batch_gen.active_batch.uids) if batch_gen.active_batch else set()
        for uid in list(rows):
            if uid not in active:
                rows.pop(uid, None)
        for uid in list(deferred):
            if uid not in active:
                deferred.pop(uid, None)
        return out

    batch_gen._step = _dspark_step
    batch_gen._next = _dspark_next
    logger.info(
        "[DSpark-MLLM] installed: block_size=%d target_layers=%s",
        block_total,
        target_layer_ids,
    )
