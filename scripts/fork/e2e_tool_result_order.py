#!/usr/bin/env python
"""End-to-end check of PATCHES.md #158 on a REAL server and model, off the
live routes: an agent ran two read_file calls in parallel and sends the
results back in the order they FINISHED (b before a), each with its own id.

The conversation asks for both files' contents as `a=<...>; b=<...>`. Qwen
templates render a tool result without its id, so the model can only pair
results with calls by position. Run twice:
- control (VLLM_MLX_TOOL_RESULT_ORDER=0): records what the model answers on
  the swapped order (expected to mix the files up; reported, not required);
- armed (default): both /v1/chat/completions and /v1/messages (the Claude
  Code shape) must attribute each content to its own file.

    E2E_MODEL=mlx-community/Qwen3.5-4B-4bit python scripts/fork/e2e_tool_result_order.py

Run it from the source tree under test (it puts the cwd first on PYTHONPATH).
Exit code 0 only if all required checks pass.
"""

import json
import os
import subprocess
import sys
import tempfile
import time

MODEL = os.environ.get("E2E_MODEL", "mlx-community/Qwen3.5-4B-4bit")
PORT = int(os.environ.get("E2E_PORT", "8773"))
BASE = f"http://127.0.0.1:{PORT}"
A, B = "APPLE-2048", "BANANA-7731"
ASK = (
    "Read the files a.txt and b.txt with read_file (both at once), then reply "
    "with exactly one line in the form a=<contents of a.txt>; b=<contents of "
    "b.txt> and nothing else."
)
TOOL = {
    "name": "read_file",
    "description": "Read a text file and return its contents.",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
}


def openai_messages() -> list:
    calls = [
        {
            "id": f"call_{n}",
            "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": p})},
        }
        for n, p in (("a", "a.txt"), ("b", "b.txt"))
    ]
    return [
        {"role": "user", "content": ASK},
        {"role": "assistant", "content": "", "tool_calls": calls},
        # Finished order: b first.
        {"role": "tool", "tool_call_id": "call_b", "content": B},
        {"role": "tool", "tool_call_id": "call_a", "content": A},
    ]


def anthropic_messages() -> list:
    return [
        {"role": "user", "content": ASK},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_a", "name": "read_file",
                 "input": {"path": "a.txt"}},
                {"type": "tool_use", "id": "toolu_b", "name": "read_file",
                 "input": {"path": "b.txt"}},
            ],
        },  # fmt: skip
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_b", "content": B},
                {"type": "tool_result", "tool_use_id": "toolu_a", "content": A},
            ],
        },
    ]


def verdict(text: str) -> str:
    t = (text or "").replace(" ", "")
    if f"a={A}" in t and f"b={B}" in t:
        return "correct"
    if f"a={B}" in t or f"b={A}" in t:
        return "swapped"
    return "other"


def run(workdir: str, armed: bool) -> dict:
    import httpx

    tag = "armed" if armed else "control"
    log_path = os.path.join(workdir, f"server-{tag}.log")
    env = dict(os.environ, VLLM_MLX_BATCHED_SYSTEM_KV="1")
    env.pop("VLLM_MLX_TOOL_RESULT_ORDER", None)
    if not armed:
        env["VLLM_MLX_TOOL_RESULT_ORDER"] = "0"
    env["PYTHONPATH"] = os.getcwd() + os.pathsep + env.get("PYTHONPATH", "")
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "vllm_mlx.cli", "serve", MODEL,
            "--host", "127.0.0.1", "--port", str(PORT),
            "--continuous-batching", "--text-only", "--max-num-seqs", "2",
            "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
            "--reasoning-parser", "qwen3",
        ],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    )  # fmt: skip
    out = {"log": log_path}
    try:
        deadline = time.time() + 240
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(open(log_path).read()[-2000:])
            try:
                if httpx.get(f"{BASE}/v1/status", timeout=2).status_code == 200:
                    break
            except Exception:
                time.sleep(1)
        with httpx.Client(timeout=300) as c:
            r = c.post(
                f"{BASE}/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": openai_messages(),
                    "tools": [{"type": "function", "function": TOOL}],
                    "max_tokens": 60,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            r.raise_for_status()
            out["chat"] = r.json()["choices"][0]["message"].get("content") or ""
            r = c.post(
                f"{BASE}/v1/messages",
                json={
                    "model": MODEL,
                    "messages": anthropic_messages(),
                    "tools": [
                        {
                            "name": TOOL["name"],
                            "description": TOOL["description"],
                            "input_schema": TOOL["parameters"],
                        }
                    ],
                    "max_tokens": 60,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            r.raise_for_status()
            out["messages"] = "".join(
                b.get("text", "")
                for b in r.json().get("content", [])
                if b.get("type") == "text"
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    return out


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="e2e-tool-result-order-")
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    control = run(workdir, armed=False)
    armed = run(workdir, armed=True)
    for api in ("chat", "messages"):
        print(f"INFO  control {api}: {verdict(control[api])}  {control[api]!r}")
    for api in ("chat", "messages"):
        check(
            f"armed {api}: each content attributed to its own file",
            verdict(armed[api]) == "correct",
            repr(armed[api]),
        )
    for tag, r in (("control", control), ("armed", armed)):
        bad = [ln for ln in open(r["log"]).read().splitlines() if "Traceback" in ln]
        check(f"{tag}: server log has no traceback", not bad, "; ".join(bad[:2]))
    print(f"logs: {workdir}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
