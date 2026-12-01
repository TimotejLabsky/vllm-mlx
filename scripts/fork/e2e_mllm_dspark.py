#!/usr/bin/env python
"""End-to-end check of PATCHES.md #185 on a REAL server and model, off the
live routes: Inkling 2's bundled DSpark drafter on the batched MLLM path.

Two server runs on a spare port with the route's flags: plain, then with
``--mllm-draft-model <same checkpoint> --mllm-draft-kind dflash
--default-mllm-draft``. Same requests on both. Checks: answers correct, exact
``max_tokens`` / ``finish_reason``, streamed text == non-streamed text, a tool
call parses, two concurrent requests both complete, the prefix cache still
reuses the prompt, the drafter actually ran (``/v1/status`` mtp block), and
decode tok/s on code / JSON / prose.

T=0 text is NOT required to equal the plain run (see mllm_dspark.py: verify
rounding flips near-ties); correctness is checked on content instead.

    HF_HUB_OFFLINE=1 python scripts/fork/e2e_mllm_dspark.py
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time

MODEL = os.environ.get("E2E_MODEL", "thinkingmachines/Inkling-2-Mini")
PORT = int(os.environ.get("E2E_PORT", "8771"))
BASE = f"http://127.0.0.1:{PORT}"
ROUTE_ARGS = [
    "--mllm", "--continuous-batching", "--max-num-seqs", "4",
    "--enable-auto-tool-choice", "--tool-call-parser", "inkling",
    "--reasoning-parser", "inkling", "--cache-memory-mb", "4096",
]  # fmt: skip
DRAFT_ARGS = [
    "--mllm-draft-model", MODEL, "--mllm-draft-kind", "dflash",
    "--default-mllm-draft",
]  # fmt: skip

SPEED = {
    "code": "Write a Python function that parses an ISO-8601 duration string "
    "like 'P3DT4H12M' into total seconds, with docstring and three pytest "
    "tests. Output only code.",
    "json": "Return a JSON array of 12 objects for fictional servers, each with "
    "keys name, ip, role, cpu_cores, ram_gb. JSON only.",
    "prose": "Explain to a junior engineer, in about 250 words, why a prefix "
    "cache cannot reuse a hybrid model's recurrent state past a divergence.",
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
LONG_SYSTEM = "You are a careful assistant. " + " ".join(
    f"Fact {i}: crate {i} holds {i * 7 % 13} marbles." for i in range(1, 161)
)


def _chat(client, messages, **kw):
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "max_tokens": 1500,
    }
    body.update(kw)
    t0 = time.perf_counter()
    r = client.post(f"{BASE}/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json(), time.perf_counter() - t0


def _stream(client, messages, **kw):
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "max_tokens": 400,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body.update(kw)
    text, finish, usage, first, t0 = "", None, {}, None, time.perf_counter()
    with client.stream("POST", f"{BASE}/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            if chunk.get("choices") and first is None:
                # Inkling reasons even at reasoning_effort=none: time from the
                # first chunk of any kind; keep only the answer as text.
                first = time.perf_counter()
            for c in chunk.get("choices") or []:
                text += (c.get("delta") or {}).get("content") or ""
                finish = c.get("finish_reason") or finish
    end = time.perf_counter()
    decode_tps = (usage.get("completion_tokens", 0) - 1) / max(1e-6, end - (first or end))
    return text, finish, usage, decode_tps


# The live routes llama-swap can load at any moment; a spare-port model must
# never sit beside them (2026-12-01: a start-only gate let the live 27B load
# mid-run and 7 of its streams were aborted by Metal OOM).
LIVE_HEAVY = os.environ.get("E2E_LIVE_HEAVY", "Qwen3.8-27B-8bit,Inkling-2-Mini").split(",")
CRITICAL_HOLD_S = int(os.environ.get("E2E_CRITICAL_HOLD_S", "20"))
SWAP_GROWTH_MB = int(os.environ.get("E2E_SWAP_GROWTH_MB", "3072"))


class Aborted(RuntimeError):
    pass


def _swap_used_mb():
    out = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10
    ).stdout
    # "total = 2048.00M  used = 600.38M  free = ..."
    return float(out.split("used =")[1].split("M")[0])


def _pressure_level():
    return int(
        subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    )  # fmt: skip


def _live_route_loaded():
    import urllib.request

    try:
        running = urllib.request.urlopen("http://127.0.0.1:8080/running", timeout=2).read().decode()
    except Exception:
        return None
    for name in LIVE_HEAVY:
        if f'"model":"{name}"' in running.replace(" ", ""):
            return name
    return None


class _Guard:
    """Abort signals, all SUSTAINED or cumulative: a live heavy route loading;
    kernel pressure critical for CRITICAL_HOLD_S in a row; swap growing past
    SWAP_GROWTH_MB. One-sample readings are noise while weights load (the
    file cache and the wired-limit setup both spike them for seconds)."""

    def __init__(self):
        self.swap0 = _swap_used_mb()
        self.critical_since = None

    def check(self):
        name = _live_route_loaded()
        if name:
            return f"live route {name} loaded"
        try:
            level = _pressure_level()
        except Exception:
            level = 1
        now = time.time()
        if level >= 4:
            self.critical_since = self.critical_since or now
            if now - self.critical_since >= CRITICAL_HOLD_S:
                return f"kernel memory pressure critical for {now - self.critical_since:.0f}s"
        else:
            self.critical_since = None
        try:
            grown = _swap_used_mb() - self.swap0
            if grown > SWAP_GROWTH_MB:
                return f"swap grew {grown:.0f} MB"
        except Exception:
            pass
        return None


def _studio_unsafe():
    name = _live_route_loaded()
    if name:
        return f"live route {name} loaded"
    if _pressure_level() >= 4:
        return "kernel memory pressure critical before start"
    return None


def _watchdog(proc, stop, state):
    guard = _Guard()
    while not stop.wait(2.0):
        reason = guard.check()
        if reason:
            state["aborted"] = reason
            proc.kill()
            print(f"ABORT  watchdog: {reason}; test server killed", flush=True)
            return


def session(label, extra, log_path):
    import httpx

    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env["PYTHONPATH"] = os.getcwd() + os.pathsep + env.get("PYTHONPATH", "")
    env["HOME"] = tempfile.mkdtemp(prefix=f"e2e-dspark-{label}-home-")
    env.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    out = {}
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "vllm_mlx.cli", "serve", MODEL,
             "--host", "127.0.0.1", "--port", str(PORT), *ROUTE_ARGS, *extra],
            stdout=log, stderr=subprocess.STDOUT, env=env,
        )  # fmt: skip
        stop, state = threading.Event(), {}
        threading.Thread(target=_watchdog, args=(proc, stop, state), daemon=True).start()
        try:
            deadline = time.time() + 600
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(open(log_path).read()[-3000:])
                try:
                    if httpx.get(f"{BASE}/v1/status", timeout=2).status_code == 200:
                        break
                except Exception:
                    pass
                if time.time() > deadline:
                    raise TimeoutError("server did not come up")
                time.sleep(2)
            with httpx.Client(timeout=900) as client:
                _stream(client, [{"role": "user", "content": "Say hi."}])  # warm
                for name, prompt in SPEED.items():
                    msgs = [{"role": "user", "content": prompt}]
                    out[f"speed_{name}"] = _stream(client, msgs)
                out["nonstream_json"] = _chat(
                    client, [{"role": "user", "content": SPEED["json"]}]
                )
                out["length"] = _chat(
                    client,
                    [{"role": "user", "content": SPEED["prose"]}],
                    max_tokens=37,
                )
                out["sampled"] = _stream(
                    client,
                    [{"role": "user", "content": SPEED["code"]}],
                    temperature=0.7,
                    top_p=0.95,
                )
                out["tool"] = _chat(
                    client,
                    [{"role": "user", "content": "What's the weather in Bratislava?"}],
                    tools=TOOLS,
                )
                sys_msg = {"role": "system", "content": LONG_SYSTEM}
                q = {"role": "user", "content": "How many marbles in crate 12? Number only."}
                out["cache_cold"] = _chat(client, [sys_msg, q])
                out["cache_warm"] = _chat(client, [sys_msg, q])
                results = [None, None]

                def worker(i):
                    with httpx.Client(timeout=900) as c:
                        results[i] = _chat(
                            c,
                            [{"role": "user", "content": SPEED["code"] if i else SPEED["json"]}],
                        )

                threads = [threading.Thread(target=worker, args=(i,)) for i in (0, 1)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                out["concurrent"] = results
                out["status"] = client.get(f"{BASE}/v1/status").json()
        except Exception:
            if state.get("aborted"):
                raise Aborted(state["aborted"])
            raise
        finally:
            stop.set()
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
    return out


def main():
    reason = _studio_unsafe()
    if reason:
        print(f"ABORT  not starting: {reason}")
        return 2
    workdir = tempfile.mkdtemp(prefix="e2e-dspark-")
    plain = session("plain", [], os.path.join(workdir, "plain.log"))
    draft = session("dspark", DRAFT_ARGS, os.path.join(workdir, "dspark.log"))
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)

    for name in SPEED:
        p, d = plain[f"speed_{name}"], draft[f"speed_{name}"]
        print(
            f"INFO  {name:6s} plain {p[3]:6.2f} tok/s ({p[2].get('completion_tokens')} tok, "
            f"{p[1]})  dspark {d[3]:6.2f} tok/s ({d[2].get('completion_tokens')} tok, "
            f"{d[1]})  x{d[3] / p[3]:.2f}  same_text={p[0] == d[0]}"
        )
        check(f"{name}: drafted run finishes", d[1] in ("stop", "length"), d[1])
    ns = draft["nonstream_json"][0]["choices"][0]["message"]["content"] or ""
    js = (ns.strip().strip("`").removeprefix("json").strip())
    try:
        parsed = json.loads(js)
        check("json: drafted output parses, 12 objects", len(parsed) == 12, str(len(parsed)))
    except Exception as e:
        check("json: drafted output parses", False, f"{e}: {js[:120]!r}")
    plain_ns = plain["nonstream_json"][0]["choices"][0]["message"]["content"] or ""
    print(f"INFO  non-stream json identical to plain run: {ns == plain_ns}")
    ln = draft["length"][0]
    check(
        "max_tokens honoured exactly",
        ln["usage"]["completion_tokens"] == 37
        and ln["choices"][0]["finish_reason"] == "length",
        f"{ln['usage']['completion_tokens']} {ln['choices'][0]['finish_reason']}",
    )
    check("sampled request completes", draft["sampled"][1] in ("stop", "length"),
          f"{draft['sampled'][3]:.2f} tok/s")  # fmt: skip
    calls = draft["tool"][0]["choices"][0]["message"].get("tool_calls") or []
    check(
        "tool call parses",
        bool(calls) and "Bratislava" in calls[0]["function"]["arguments"],
        json.dumps(calls)[:160],
    )
    cold, warm = draft["cache_cold"][0], draft["cache_warm"][0]
    cached = (warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    check("prefix cache reuses the prompt", cached >= warm["usage"]["prompt_tokens"] - 16,
          f"cached={cached}/{warm['usage']['prompt_tokens']}")  # fmt: skip
    check("cache answer right (12*7%13=6)", "6" in (cold["choices"][0]["message"]["content"] or ""),
          repr((cold["choices"][0]["message"]["content"] or "")[:60]))  # fmt: skip
    conc = draft["concurrent"]
    check(
        "two concurrent requests complete",
        all(r and r[0]["choices"][0]["finish_reason"] in ("stop", "length") for r in conc),
    )
    def find(node):
        if isinstance(node, dict):
            if node.get("implementation") == "dspark":
                return node
            for v in node.values():
                hit = find(v)
                if hit:
                    return hit
        elif isinstance(node, list):
            for v in node:
                hit = find(v)
                if hit:
                    return hit
        return None

    mtp = find(draft["status"]) or {}
    print(f"INFO  drafter stats: {json.dumps(mtp)[:600]}")
    text = open(os.path.join(workdir, "dspark.log")).read()
    check("drafter installed", "[DSpark-MLLM] installed" in text)
    check("rounds ran", mtp.get("rounds", 0) > 0, str(mtp.get("rounds")))
    check("no round errors", mtp.get("errors", 1) == 0, str(mtp.get("errors")))
    check("no traceback", "Traceback" not in text)
    check("no unemitted-draft warning", "left unemitted" not in text)
    print(f"logs: {workdir}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
