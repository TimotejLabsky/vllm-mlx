#!/usr/bin/env python
"""End-to-end check of PATCHES.md #184 on a REAL server and model, off the
live routes: a hybrid MLLM's persisted prefix cache loads back after a
restart.

Inkling 2's layers are mlx-vlm ``CacheList(AttentionSinkKVCache,
ArraysCache)``. Before #184 every restart logged ``failed to load entry 0:
array(...)`` / ``LOADED 0 entries`` and re-prefilled from scratch (4 min at
96K on the live route). Run 1 answers a prompt longer than the sliding
window and stops (the stop saves the cache); run 2 re-sends it and asks a
follow-up, both of which must reuse the reloaded entry, with the same answer
at T=0.

Run on the Studio from rsync'd source, HF_HUB_OFFLINE=1:

    python scripts/fork/e2e_mllm_cache_reload.py

Exit code 0 only if all pass.
"""

import glob
import json
import os
import subprocess
import sys
import tempfile
import time

MODEL = os.environ.get("E2E_MODEL", "thinkingmachines/Inkling-2-Mini")
PORT = int(os.environ.get("E2E_PORT", "8769"))
BASE = f"http://127.0.0.1:{PORT}"

# ~3K tokens: past Inkling's 1024-token sliding window, so the reload must
# restore the window and the true offset (the meta mlx-lm's save dropped).
SYSTEM = "You are a meticulous assistant. " + " ".join(
    f"Fact {i}: the crate labelled {i} holds {i * 7 % 13} blue marbles."
    for i in range(1, 161)
)
QUESTION = "How many blue marbles are in crate 12? Answer with the number only."


def _ask(client, messages):
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": messages,
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    r.raise_for_status()
    body = r.json()
    usage = body["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    text = body["choices"][0]["message"].get("content") or ""
    return usage["prompt_tokens"], cached, text


def _session(home, log_path, conversations):
    import httpx

    env = dict(
        os.environ,
        HOME=home,
        HF_HUB_OFFLINE="1",
        HF_HOME=os.environ.get("HF_HOME")
        or os.path.expanduser("~/.cache/huggingface"),
    )
    env["PYTHONPATH"] = os.getcwd() + os.pathsep + env.get("PYTHONPATH", "")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [
                sys.executable, "-m", "vllm_mlx.cli", "serve", MODEL,
                "--mllm", "--host", "127.0.0.1", "--port", str(PORT),
                "--continuous-batching", "--max-num-seqs", "4",
                "--reasoning-parser", "inkling", "--cache-memory-mb", "4096",
            ],
            stdout=log, stderr=subprocess.STDOUT, env=env,
        )  # fmt: skip
        try:
            deadline = time.time() + 600
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(open(log_path).read()[-2000:])
                try:
                    if httpx.get(f"{BASE}/v1/status", timeout=2).status_code == 200:
                        break
                except Exception:
                    pass
                if time.time() > deadline:
                    raise TimeoutError("server did not come up")
                time.sleep(2)
            with httpx.Client(timeout=900) as client:
                return [_ask(client, msgs) for msgs in conversations]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="e2e-mllm-reload-")
    home = os.path.join(workdir, "home")
    os.makedirs(home)
    logs = [os.path.join(workdir, f"run{i}.log") for i in range(2)]
    first_turn = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTION},
    ]

    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    (cold,) = _session(home, logs[0], [first_turn])
    follow_up = first_turn + [
        {"role": "assistant", "content": cold[2]},
        {"role": "user", "content": "And crate 5? Number only."},
    ]
    resend, follow = _session(home, logs[1], [first_turn, follow_up])

    run1, run2 = (open(p).read() for p in logs)
    check("run1 is cold", cold[1] == 0, f"cached={cold[1]}/{cold[0]}")
    check("prompt is past the 1024 sliding window", cold[0] > 2048, f"{cold[0]}")
    check("run1 saved the cache", "[cache_persist] SAVED" in run1)
    formats = [
        e.get("format")
        for path in glob.glob(f"{home}/.cache/vllm-mlx/prefix_cache/*/*/index.json")
        for e in json.load(open(path))["entries"]
    ]
    check("entries use the fork format", "fork-legacy-v1" in formats, str(formats))
    check("run2 has no failed entry loads", "failed to load entry" not in run2)
    check(
        "run2 loaded the entries",
        "[cache_persist] LOADED" in run2 and "LOADED 0 entries" not in run2,
    )
    check(
        "re-send after restart reuses the reloaded prompt",
        resend[1] >= resend[0] - 16,
        f"cached={resend[1]}/{resend[0]}",
    )
    check(
        "re-send answers the same at T=0",
        resend[2] == cold[2],
        f"{cold[2]!r} vs {resend[2]!r}",
    )
    check("answer is right (12*7%13 = 6)", "6" in cold[2], repr(cold[2]))
    check(
        "follow-up reuses the conversation",
        follow[1] >= cold[0] - 64,
        f"cached={follow[1]}/{follow[0]}",
    )
    check("no traceback", "Traceback" not in run1 + run2)
    print(f"model: {MODEL} | logs: {workdir}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
