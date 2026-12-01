#!/usr/bin/env python
"""Probe for the #152 DSpark port: (1) how much prompt context the drafter
needs (full prompt hidden vs a tail vs none), (2) whether the T=0 divergence
from plain decoding is a numeric near-tie or a real disagreement.

Drives mlx-vlm's DFlashBatch directly on Inkling 2. T=0, thinking off.

    HF_HUB_OFFLINE=1 python scripts/fork/probe_inkling_dspark_context.py
"""

import time

import mlx.core as mx

MODEL = "thinkingmachines/Inkling-2-Mini"
MAX_TOKENS = 320
CHUNK = 2048


def _long_code():
    funcs = []
    for i in range(40):
        funcs.append(
            f"def handler_{i}(event, ctx):\n"
            f"    payload = event.get('payload_{i}', {{}})\n"
            f"    if not payload:\n"
            f"        return {{'status': 400, 'error': 'missing payload_{i}'}}\n"
            f"    total = sum(item['qty'] * item['price'] for item in payload['items'])\n"
            f"    ctx.log('handler_{i}', total)\n"
            f"    return {{'status': 200, 'total': round(total, {i % 4})}}\n"
        )
    return "\n".join(funcs)


PROMPTS = {
    "code": "Write a Python function that parses an ISO-8601 duration string "
    "like 'P3DT4H12M' into total seconds, with docstring and three pytest "
    "tests. Output only code.",
    "json": "Return a JSON array of 12 objects for fictional servers, each with "
    "keys name, ip, role, cpu_cores, ram_gb. JSON only.",
    "prose": "Explain to a junior engineer, in about 250 words, why a prefix "
    "cache cannot reuse a hybrid model's recurrent state past a divergence.",
    "refactor_long": "Add Python type hints to every function below and return "
    "the full file, unchanged otherwise. Output only code.\n\n" + _long_code(),
}


def main():
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.speculative.dflash import DFlashBatch
    from mlx_vlm.speculative.drafters import load_drafter

    model, processor = load(MODEL)
    lm = model.language_model
    draft, kind = load_drafter(MODEL)
    layer_ids = list(draft.config.target_layer_ids)
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    argmax = lambda lp: mx.argmax(lp, axis=-1)  # noqa: E731

    def prefill(ids, capture):
        cache = model.make_cache()
        hidden_parts, out = [], None
        for s in range(0, len(ids), CHUNK):
            chunk = mx.array(ids[s : s + CHUNK])[None]
            kwargs = {"capture_layer_ids": layer_ids} if capture else {}
            out = lm(chunk, cache=cache, **kwargs)
            if capture:
                hidden_parts.append(mx.concatenate(out.hidden_states, axis=-1))
            mx.eval([c.state for c in cache])
        first = int(mx.argmax(out.logits[0, -1]).item())
        hidden = mx.concatenate(hidden_parts, axis=1) if capture else None
        return cache, first, hidden

    def plain(ids):
        cache, tok0, _ = prefill(ids, capture=False)
        toks, gaps = [tok0], []
        t0 = time.perf_counter()
        y = tok0
        for _ in range(MAX_TOKENS - 1):
            logits = lm(mx.array([[y]]), cache=cache).logits[0, -1].astype(mx.float32)
            top = mx.topk(logits, 2)
            y = int(mx.argmax(logits).item())
            vals = sorted(top.tolist(), reverse=True)
            gaps.append(vals[0] - vals[1])
            toks.append(y)
        return toks, gaps, (MAX_TOKENS - 1) / (time.perf_counter() - t0)

    def drafted(ids, tail):
        cache, tok0, hidden = prefill(ids, capture=True)
        if tail is not None:
            hidden = hidden[:, -tail:] if tail > 0 else hidden[:, -1:]
        batch = DFlashBatch(
            model, draft, cache, hidden, mx.array([tok0]), None, argmax, mx.int32, True
        )
        toks, rounds = [tok0], 0
        t0 = time.perf_counter()
        while len(toks) < MAX_TOKENS:
            rows = batch.step([MAX_TOKENS - len(toks)], [len(toks)])
            toks.extend(rows[0])
            rounds += 1
        dt = time.perf_counter() - t0
        toks = toks[:MAX_TOKENS]
        return toks, (len(toks) - 1) / dt, (len(toks) - 1) / max(1, rounds)

    for name, prompt in PROMPTS.items():
        text = apply_chat_template(
            processor, model.config, prompt, num_images=0, enable_thinking=False
        )
        ids = tok.encode(text, add_special_tokens=False)
        ref, gaps, ptps = plain(ids)
        print(f"\n== {name}: prompt {len(ids)} tok, plain {ptps:.2f} tok/s", flush=True)
        for label, tail in (("full", None), ("tail1024", 1024), ("tail64", 64), ("none", 0)):
            out, tps, per_round = drafted(ids, tail)
            div = next((i for i, (a, b) in enumerate(zip(ref, out)) if a != b), None)
            detail = ""
            if div is not None and div >= 1:
                gap = gaps[div - 1]
                detail = (
                    f" diverge@tok{div} plain_top2_gap={gap:.4f} "
                    f"{tok.decode(ref[div:div + 6])!r} vs {tok.decode(out[div:div + 6])!r}"
                )
            print(
                f"  {label:9s} {tps:6.2f} tok/s x{tps / ptps:.2f} "
                f"{per_round:.2f} tok/round identical={div is None}{detail}",
                flush=True,
            )
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
