#!/usr/bin/env python
"""A/B: Inkling 2's bundled DSpark drafter (mtp.safetensors) vs plain decode,
through mlx-vlm's own stream_generate (issue #152 item d). One process, one
model load, alternating runs, T=0. Reports decode tok/s, acceptance and
whether the drafted output equals the plain one.

    HF_HUB_OFFLINE=1 python scripts/fork/ab_inkling_dspark.py [N_ROUNDS]
"""

import sys
import time

import mlx.core as mx

MODEL = "thinkingmachines/Inkling-2-Mini"
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
MAX_TOKENS = 384

CODE = """def merge_intervals(intervals):
    intervals.sort()
    out = []
    for s, e in intervals:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
"""
PROMPTS = {
    "code": "Write a Python function that parses an ISO-8601 duration string "
    "like 'P3DT4H12M' into total seconds, with docstring and three pytest "
    "tests. Output only code.",
    "refactor": "Rewrite this function with type hints and a docstring, then "
    "explain the complexity in two sentences:\n\n" + CODE,
    "prose": "Explain to a junior engineer, in about 250 words, why a prefix "
    "cache cannot reuse a hybrid model's recurrent state past a divergence.",
    "json": "Return a JSON array of 12 objects for fictional servers, each with "
    "keys name, ip, role, cpu_cores, ram_gb. JSON only.",
}


def run(model, processor, prompt, draft=None, kind=None):
    from mlx_vlm import stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    formatted = apply_chat_template(
        processor, model.config, prompt, num_images=0, enable_thinking=False
    )
    kwargs = dict(max_tokens=MAX_TOKENS, temperature=0.0)
    if draft is not None:
        kwargs.update(draft_model=draft, draft_kind=kind)
    text, last = "", None
    for r in stream_generate(model, processor, formatted, **kwargs):
        text += r.text
        last = r
    return text, last


def main():
    from mlx_vlm import load
    from mlx_vlm.speculative.drafters import (
        load_drafter,
        validate_drafter_compatibility,
    )

    model, processor = load(MODEL)
    draft, kind = load_drafter(MODEL)
    validate_drafter_compatibility(model, draft, kind)
    print(f"drafter kind={kind} type={type(draft).__name__}", flush=True)
    print(f"peak after load {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)

    # Warm both paths once.
    run(model, processor, "Say hi.")
    run(model, processor, "Say hi.", draft, kind)

    rows = []
    for rnd in range(ROUNDS):
        for name, prompt in PROMPTS.items():
            order = ("plain", "dspark") if rnd % 2 == 0 else ("dspark", "plain")
            out = {}
            for arm in order:
                t0 = time.perf_counter()
                text, last = run(
                    model, processor, prompt, *((draft, kind) if arm == "dspark" else ())
                )
                wall = time.perf_counter() - t0
                out[arm] = (text, last, wall)
            p, d = out["plain"], out["dspark"]
            same = p[0] == d[0]
            rows.append((name, p[1].generation_tps, d[1].generation_tps, same))
            stats = {
                k: getattr(d[1], k)
                for k in dir(d[1])
                if "accept" in k or "draft" in k
                if not k.startswith("_")
            }
            print(
                f"r{rnd} {name:9s} plain {p[1].generation_tps:6.2f} tok/s "
                f"({p[1].generation_tokens} tok)  dspark {d[1].generation_tps:6.2f} "
                f"tok/s ({d[1].generation_tokens} tok)  x{d[1].generation_tps / p[1].generation_tps:.2f}"
                f"  identical={same} {stats}",
                flush=True,
            )
            if not same:
                i = next(
                    (k for k, (a, b) in enumerate(zip(p[0], d[0])) if a != b),
                    min(len(p[0]), len(d[0])),
                )
                print(f"   diverge@{i}: {p[0][i:i+60]!r} | {d[0][i:i+60]!r}")
    try:
        from mlx_vlm.speculative.utils import format_speculative_stats

        print(format_speculative_stats(draft))
    except Exception as e:
        print("stats n/a:", e)
    for name in PROMPTS:
        sel = [r for r in rows if r[0] == name]
        pp = sum(r[1] for r in sel) / len(sel)
        dd = sum(r[2] for r in sel) / len(sel)
        print(f"MEAN {name:9s} plain {pp:6.2f}  dspark {dd:6.2f}  x{dd / pp:.2f}  identical {sum(r[3] for r in sel)}/{len(sel)}")
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
