#!/usr/bin/env python
"""End-to-end check of PATCHES.md #183 on a REAL server and model, off the
live routes.

Two conversations share a system prompt and tool declarations (the opencode
shape) and differ from the first user message. Inkling 2 gives every layer
short-convolution recurrent state, so its stored prompts cannot be trimmed
back: the second conversation reuses the system prefix only if the first one
checkpointed the start of its first user turn. Before #183 it never did
(``cached_tokens`` 0).

Also checks the follow-up turn (the conversation's full-prompt entry) and that
an exact re-send answers byte-identically.

Run on the Studio from rsync'd source, bench lock held, HF_HUB_OFFLINE=1:

    E2E_MODEL=thinkingmachines/Inkling-2-Mini \\
        python scripts/fork/e2e_mllm_system_share.py

Exit code 0 only if all pass.
"""

import os
import subprocess
import sys
import tempfile
import time

MODEL = os.environ.get("E2E_MODEL", "thinkingmachines/Inkling-2-Mini")
PORT = int(os.environ.get("E2E_PORT", "8768"))
BASE = f"http://127.0.0.1:{PORT}"

# ~3K tokens: past Inkling's 1024-token sliding window and the 2048 chunk.
SYSTEM = "You are a meticulous coding agent working in a repository. " + " ".join(
    f"Rule {i}: keep every change minimal, cite the file and line, run the "
    f"tests before claiming success, and never invent behaviour."
    for i in range(1, 121)
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    for name in ("read", "write", "glob")
]
USERS = [
    "What is 17 * 3? Answer with the number only.",
    "Name the capital of Slovakia. One word.",
]


def _ask(client, messages):
    r = client.post(
        f"{BASE}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS,
            "max_tokens": 32,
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


def main() -> int:
    import httpx

    workdir = tempfile.mkdtemp(prefix="e2e-mllm-sysshare-")
    log_path = os.path.join(workdir, "server.log")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.getcwd() + os.pathsep + env.get("PYTHONPATH", "")
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "vllm_mlx.cli", "serve", MODEL,
            "--mllm", "--host", "127.0.0.1", "--port", str(PORT),
            "--continuous-batching", "--max-num-seqs", "4",
            "--enable-auto-tool-choice", "--tool-call-parser", "inkling",
            "--reasoning-parser", "inkling", "--cache-memory-mb", "4096",
            *os.environ.get("E2E_SERVE_ARGS", "").split(),
        ],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    )  # fmt: skip
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    try:
        deadline = time.time() + 600
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(open(log_path).read()[-2000:])
            try:
                if httpx.get(f"{BASE}/v1/status", timeout=2).status_code == 200:
                    break
            except Exception:
                time.sleep(2)
        sys_msg = {"role": "system", "content": SYSTEM}
        with httpx.Client(timeout=900) as client:
            a = _ask(client, [sys_msg, {"role": "user", "content": USERS[0]}])
            b = _ask(client, [sys_msg, {"role": "user", "content": USERS[1]}])
            b_again = _ask(client, [sys_msg, {"role": "user", "content": USERS[1]}])
            follow = _ask(
                client,
                [
                    sys_msg,
                    {"role": "user", "content": USERS[0]},
                    {"role": "assistant", "content": a[2]},
                    {"role": "user", "content": "And 17 * 4? Number only."},
                ],
            )
            status = client.get(f"{BASE}/v1/status").json()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    check("first conversation is cold", a[1] == 0, f"cached={a[1]}/{a[0]}")
    check(
        "the system prefix is past the sliding window",
        a[0] > 1024,
        f"prompt_tokens={a[0]}",
    )
    check(
        "a new conversation on the same system prompt reuses it (#183)",
        0.8 * b[0] <= b[1] < b[0],
        f"cached={b[1]}/{b[0]}",
    )
    check(
        "an exact re-send hits the whole prompt",
        b_again[1] >= b_again[0] - 1,
        f"cached={b_again[1]}/{b_again[0]}",
    )
    check(
        "the re-send answers byte-identically at T=0",
        b_again[2] == b[2],
        f"{b[2]!r} vs {b_again[2]!r}",
    )
    check(
        "a follow-up turn reuses the first conversation's prompt",
        follow[1] >= a[0] - 1,
        f"cached={follow[1]}/{follow[0]} (turn 1 prompt {a[0]})",
    )
    print(f"answers: a={a[2]!r} b={b[2]!r} follow={follow[2]!r}")
    print(f"cache: {status.get('cache')}")
    text = open(log_path).read()
    bad = [ln for ln in text.splitlines() if "Traceback" in ln]
    check("server log has no traceback", not bad, "; ".join(bad[:2]))
    print(f"model: {MODEL} | logs: {workdir}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
