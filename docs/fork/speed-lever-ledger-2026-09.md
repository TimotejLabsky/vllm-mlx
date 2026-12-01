# Speed-lever ledger — consolidated 2026-09-03

Canonical list of every decode/prefill speed lever this fork has measured on
the Mac Studio (M1 Ultra, 64 GB), so future improvement passes stop
re-proposing dead ones. Companion to PATCHES.md (which records what *shipped*);
this records what was **tested and why it lives or died**. Update this file
whenever a lever gets a measured verdict.

Fleet state when written: fork `afc580c` (#96 MoE fusion armed on 7 MoE
routes), mlx 0.32.2, mlx-lm pinned `f4f3b57`, mlx-vlm 0.6.17, all 19 text
routes on BatchedEngine + batched system-KV.

## Where the time actually goes

After the 2026-06→09 campaign, decode time on this box is almost entirely
inside mlx's Metal kernels:

- **Dense 27B-class**: bound by 4-bit g64 `quantized_matmul` gemv kernel
  efficiency (~130–140 GB/s effective of ~800 peak — measured 2026-09-03).
  Only upstream mlx kernel work moves this.
- **MoE 3B-active class**: was dispatch-bound in the expert MLP → fixed by
  #96 (+12.8%). Remaining dispatch (plain qmm projections) measured too
  cheap to matter (see #97 below).
- **Hybrid GDN layers** (qwen3_5 / qwen3_next): bound by the gated-delta
  forward → mlx PR #4020 is the pending 1.3–2.2× fix (see watch list).
- **Host/Python side**: audited 2026-09-02, no leak; the scheduler already
  runs the correct `mx.async_eval` pipeline with exactly one sync per step
  and on-GPU sampling. Only real CPU-in-loop cost is DRY (3.7% decode tax).

## Shipped positives (details in PATCHES.md)

| Lever | Result |
|---|---|
| #96 MoE gate/up fusion (one `gather_qmm` per expert MLP) | **+12.8%** live on 35B-A3B (69.4→78.3 tok/s), T=0 byte-identical, armed on 7 MoE routes |
| Batched system-KV + SSD tier (#29–#40, #13/#16) | warm TTFT collapse (e.g. 911s→12s at 91K), restart 31.7s→1.89s |
| upstream #606 `train(False)` cherry-pick | ~6× prefill (2026-06) |
| mlx-lm pin lift to `f4f3b57` (fp32 co-batch promotion fix) | removed whole-batch fp32 KV promotion when cold+warm co-batch |
| memory-pressure relief (#48, #53) | not a speedup — removes the crash ceiling that throttled long-context use |
| launchd `ProcessType=Interactive` on the llama-swap daemon (infra change, applied 2026-11-24) | decode at a ~4K prompt 93.14 → 99.65 tok/s (+7 %, 35B-A3B only; priority 20 → 31); ~0.3 % at 60K, prefill unchanged. See the 2026-11-24 (later) section below |
| #179 opt-in MoE single-token decode kernels (`VLLM_MLX_MOE_DECODE_KERNELS=1`, armed on the 35B-A3B route) | +13.8 % decode on fresh processes at ~4K (87.43 → 99.47 tok/s, n=6); changes T=0 output, so opt-in. See the 2026-11-24 (later) section below |

## Refuted levers (do NOT re-propose without new evidence)

| # | Lever | Verdict | When / where measured |
|---|---|---|---|
| 1 | Speculative decode / MTP (draft MODEL, native head) — **superseded for the 8-bit 27B by the 2026-11-16 entry below: an external MTP head with transactional rollback is +10..26% on the real server** | 0.5–0.76× on chat; 2026-09-02 re-test: DFlash2 is the first >1× on M1 (code 1.14×, math 1.30×) but chat 0.82× + integration cost → do not build. Flips positive only on M5-class silicon | 2026-06-24, re-measured 2026-09-02 |
| 2 | Continuous batching as a *speed* lever | ~1.2× aggregate ceiling (MLX decode not memory-bound at 4-bit/8–35B). Deployed fleet-wide for capacity/multiplexing, not speed | 2026-06-24 |
| 3 | KV-quant 4-bit | quality/speed loss at fleet shapes. Caveat: verdict predates fused-kernel approaches; see mlx-qsdpa in the watch list before ever re-opening | 2026-06 |
| 4 | GQA-8 two-pass attention (mlx #4077) | NULL on M1 Ultra (−0.14% at n=6); 27B-4bit is GQA-6 and can't even exercise it | 2026-08-31 |
| 5 | Thunderbolt clustering for speed | decode latency-bound, dual TB4 changes nothing; RDMA is TB5-only. (Capacity path via weighted PP remains a separate, viable experiment) | 2026-06-13 / 07-13 |
| 6 | Prefill step-size tuning | NULL ≥2048; 8192 costs +14 GB transient. (Found+fixed #95: the flag never reached batched routes) | 2026-09-02 |
| 7 | Page-cache prewarm before swap | NULL (cold-vs-warm spawn Δ0.6s; weight I/O ≈2.4s/15GB on this NVMe — swap pain is spawn+init+KV, not weights) | 2026-09-02 |
| 8 | Host-side Python overhead trimming | no leak found (SSE 0%, REPDETECT free); only DRY = 3.7% decode tax → config call, not code | 2026-09-02 |
| 9 | mlx-lm PR #1824 fork-pin cherry-pick (`BatchKVCache` `.item()` → `tolist()`) | NULL at fleet scale: 123.1 vs 123.1 agg tok/s, 77.9 vs 77.9 single (35B-A3B, prod env, 6 staggered concurrent, SHAs identical). Upstream's +11.6% is a 0.5B-at-2370-tok/s effect; our per-retirement syncs ≈0.5%. Take it for free in the next routine pin bump | 2026-09-03 shadow A/B |
| 10 | Plain-`quantized_matmul` same-input projection fusion (prototype "#97": GDN in_proj 4→1 + shared-expert gate/up + router gates; retro-covers dense QKV and dense MLP gate/up) | REFUTED twice: (a) perf FLAT (77.5 vs 77.5 tok/s with 110 groups fused — plain qmm dispatch is too cheap; #96's win was a `gather_qmm` property, not general); (b) **breaks the T=0 byte-identical gate** — the fused 12352-row matmul selects a different Metal kernel variant than separate 8192/4096/32/32 calls → accumulation-order rounding → stable-but-different output. Dense MLP gate/up additionally NULL in isolation (21504-row kernels are pure weight-bandwidth). Branch deleted; suite-green design recipe preserved in session memory (rebuild ~30 min if mlx ever unifies qmm variants) | 2026-09-03 live A/B |
| 11 | Decode-interleave during another row's prefill (fork issue #45, built as #135, record branch `record/decode-interleave-135`): K−1 extra decode-only steps per prefill chunk | ZERO-SUM on one GPU. Stall is real (27B-4bit, 27K-token decoding row + 30K cold prefill: 28 tokens in 155 s, 9.4 s gaps = one 2048 chunk). K=4/8 gives the decoding row K tokens per chunk (hook fired 17×, +51 / +119 tokens) but B's prefill pays the same steps (155 → 157 → 160 s) and the extra tokens leave in one burst per chunk — gaps stay 9.5 s. Each token A gains costs B one ~43 ms decode step. Not merged. Note: the stall only exists for similar-length rows; the padded-KV co-batch rail defers a deep request behind a short decoding one entirely (A kept 33 ms/token there) | 2026-10-06 live A/B, exact live route, spare port |
| 12 | oMLX 0.7.3 in-place batch KV update (#4916) | N/A: oMLX's own table shows 0 change with MTP off at 1–8 streams, and we run MTP off. Measured on our box the fork already uses less: peak RSS 5.8 vs 7.4 GB | 2026-11-01 PR read + head-to-head |
| 13 | oMLX 0.7.3 shared system-prompt snapshot (#4994) | No gap: the fork already reuses it. 7.4K system prompt, 5 concurrent: warm TTFT 0.45 vs 1.00 s, sequential 0.16 vs 0.23 s, cached 7424 vs 7427 | 2026-11-01 head-to-head |
| 14 | Load-time warm-up generation (fork issue #112; oMLX "cold shader cache" claim; env-gated prototype built and measured, then dropped, not shipped) | REAL GAP, NO NET WIN on spawn-triggered requests. First request after spawn pays ~1.1 s (9B hybrid dense, TTFT 1.50 vs 0.42 s, n=5) to ~2.0 s (35B-A3B MoE, 2.28 vs 0.30 s, n=5) of one-time cost plus first-request decode 83 vs 92 tok/s; a 1-token warm-up removes it from the first request but adds the same cost (+1.3 s 9B, +1.5-2.3 s MoE) to ready time. Spawn+first-request total 5.77→5.96 s (9B), 10.66→11.0 s (MoE). Only useful if a spawn is triggered with no waiting client (idle preload) — none exists on this box. Prototype lives on PR #131's branch `probe/112-load-warmup` | 2026-11-23 spare-port A/B |
| 15 | Gated-delta recurrent-state low-rank store (mlx-lm #2101, fork issue #115) | KILLED. SVD of the 128x128 per-head states in 5 live SSD entries (27B-8bit at 9K / 23K / 55K / 84K tokens, 35B-A3B at 11K): rank for 99.9 % energy median 17-21 of 128 (worst head 105-106), i.e. 2.2-2.4x on recurrent bytes with adaptive per-matrix rank (4.6x on the 35B), 1.7-1.9x at 99.99 % (the more defensible fidelity bar), below 1x with any fixed rank. Recurrent state is only 16 % of an 84K 27B entry (61 % at 9K), so the whole-entry saving is 9-36 %. Lossy, and needs variable-size tensors the safetensors layout does not have. If SSD bytes on recurrent state ever matter, plain bf16 storage of the float32 state is the simpler 2x. Energy is a proxy; resume fidelity (T=0) was not tested | 2026-11-24 offline CPU read of live SSD entries |
| 16 | 5-bit mixed oQ5 build of the 35B-A3B (`deepsweet/Qwen3.6-35B-A3B-MLX-oQ5`, fork issue #113) | KILLED. Loads on the pinned mlx-lm and arms #96 fusion + #179 kernels (40 blocks), but vs the route's 4-bit DWQ (spare port, fresh process per run, 5 interleaved rounds, T=0, 300 tokens, same build and env): decode at 4K 99.77 → 91.46 tok/s (**-8.3 %**, ranges do not overlap), at 32K 76.14 → 74.37 (-2.3 %); prefill -5.6 % / -5.1 %; Metal active +3.78 GB. Quality stage NOT run (memory guard + clean window ended); a 20-prompt smoke cannot show a gain of the size its KLD implies (0.0235 vs oQ4 0.047, vendor data, DWQ not in their table), so the 4K decode loss alone triggers the kill. 35B-A3B only | 2026-11-24 spare-port A/B |

### Methodology lessons (paid for, don't re-learn)

- **Small-shape unit-test equality does not clear the live gate.** Kernel-variant
  selection is shape-dependent; exact equality of a fused op must be re-proven
  at production shapes via the live T=0 SHA gate.
- **Microbench fusion wins only reproduce in serial dependency chains** —
  independent-op timing shows zero because Metal overlaps independent kernels
  (it even fails to reproduce the shipped #96 win).
- **Isolated µs don't transfer linearly to live steps** — #96 amplified ~3–4×
  live, #97 amplified to zero. Always confirm with the end-to-end A/B.
- **A/B throughput claims from tiny models don't scale down-column** — an
  overhead that is 11.6% at 2370 tok/s is 0.5% at 78 tok/s (lever 9).
- **Polling a model's status through llama-swap `/upstream/<model>/...` resets
  that model's idle TTL** (2026-11-24). Use llama-swap `/running` plus the route
  log tails to check for pollution.
- **Live-route decode numbers from before the `ProcessType` change (2026-11-24,
  ~14:45 CET) are ~7 % low at short contexts** (priority 20 instead of 31) and
  are not comparable with later ones. Spare-port processes started from an SSH
  session ran at priority 31, so a launchd-spawned route and a spare-port A/B
  disagreed until this was found.
- **Size a trial model against everything that can load on demand.** Trial
  models co-resident with on-demand live routes (embedding, the 27B-8bit cron
  route) drove the box to critical memory pressure twice on 2026-11-24 (swap
  ~7 to ~19 GB in one case; the guard killed the spare each time). Count the
  embedding route and the cron route in the fit check.
- **LiteLLM has a local response cache** (`cache: true`): an identical request
  through it replays from memory in ~27 ms and never reaches the engine. Any
  bench through LiteLLM must send `cache: {"no-cache": true}` and unique prompts.

### 2026-09-04 — cross-engine benchmark round (see engine-benchmarks-2026-09.md)

- **oMLX 0.6.4 measured on this box**: vendored GDN Metal kernels
  (`custom_kernels/qwen35_prefill/gdn.py`) + burst/MTP decode. Natural-prompt
  T=0 usage-counted A/B on 35B-A3B: **88.9 vs our 78.7 tok/s = +13 %
  single-stream** — a live, on-box floor estimate for what the mlx #4020 class
  of kernels is worth at short context (its 1.3–2.2× was the isolated GDN
  forward, not end-to-end). Its 2× showing on the serving benchmark is a
  workload artifact (below). Prefill par, TTFT worse, warm-prefix cache far
  weaker than ours. Verdict: no action for us beyond the existing
  #4020-at-next-mlx-release plan; oMLX is the engine to re-check after that
  lands.
- **New methodology lesson: random-token serving benchmarks structurally
  favor speculative decoders** — degenerate loopy outputs give the draft path
  near-free acceptances (oMLX showed 132 tok/s there vs 88.9 real). Any
  speculative engine must be cross-checked with a natural-prompt
  usage-counted run before believing its serving numbers.
- **Fork-batched vs upstream-batched at identical kernels**: +13.7 % MoE
  serial (fusion #96 reproducing), +9 % MoE / +17 % dense at 4-way, TTFT
  better everywhere; upstream warm-prefix = cold on hybrid models re-confirmed
  on 2026-09-04 main (32.6 s vs our 0.15 s at 7.2K on 27B-8bit).
- **MLX vs llama.cpp at matched ~4-bit (27B dense)**: +33 % decode for us,
  prefill par. Ollama trails llama-server on every metric (same engine, more
  wrapper). No lever here.

### 2026-09-04 (later) — decode-burst (oMLX-style step chaining): MEASURED, NOT SHIPPING

oMLX's "burst decode" decoded: not speculation — it chains several
`scheduler.step()` calls per event-loop→MLX-thread hand-off to avoid
per-token GIL ping-pong with uvicorn (their comment claims 74→80 tok/s on
their engine). Our engine loop has the identical per-token
`run_in_executor` shape, so it ports as a ~32-line env-gated prototype
(`VLLM_MLX_DECODE_BURST=K`, budget-bounded, SchedulerOutputs merged) — built
and A/B'd on the Studio (branch `exp/decode-burst` = `4813f27` on
`/Users/ai/vllm-mlx-src`, burst-env, 35B-A3B production env incl. fusion):

- single-stream decode: 78.9 → 80.4 (K=4) → 81.2 (K=8) tok/s = **+2–3 %**
- TTFT: **+(K−1)·step** exactly (0.16 → 0.19 → 0.24 s) — first token waits
  out its burst; abort/stop servicing lags the same way
- 4-stream aggregate: **flat** (172–177 tok/s at every K)
- T=0 output hash identical across K — behaviorally safe
- end bracket showed −8 % thermal droop on single-stream, so the gain is
  honest-to-understated; conclusion unchanged under either reading

Verdict: our loop already loses almost nothing to the async hand-off
(server decode ≈ in-process mlx-lm: 78.7 vs 77.5), so the trick buys +2–3 %
at a real latency/responsiveness cost — **not worth shipping**.

**CORRECTION (same evening): oMLX's "+13 %" was partly a measurement
artifact — its true edge is ≈ +7 %, and it is fully decomposed.** The +13 %
subtracted oMLX's streamed TTFT, which its burst-holding inflates
(first token is held while later tokens compute), flattering the decode
window. Honest total-request rate on the natural-prompt A/B: oMLX 400 tok /
4.87 s = 82.1 tok/s vs fork 76.6 = **+7 %**. Composition ≈ burst (+2–3 %,
measured on our loop, declined) + GDN kernel deltas (+~2 %, measured via
#4020) + host-work-behind-GPU scheduling (+~2 %, our 09-02 host audit
already found our path near-clean). Chased to ground and closed. Also
eliminated by direct test: no mlx-lm 0.31.3→0.32.0 decode regression
(0.31.3 in-process = 72–77 tok/s, same as our pin); no MTP head in the
35B checkpoint; oMLX's five qwen3.5 model patches are all prefill-only and
its native SDPA ext was not even built on this box. What oMLX leaves on
the table for us to consider is its **prefill** kernel drawer — see the
watch list (GDN blocked_seq).

### 2026-09-17/21 — agent-turn THROUGHPUT under concurrent deep chains: it is queueing and cache reach, not kernels

Not a decode/prefill kernel lever, but it is where a multi-agent workload's
wall time actually went, so it belongs next to lever 2 ("continuous batching
as a speed lever: ~1.2× aggregate"). That verdict stands for *decode
tokens/s*. For **turns per minute** on Qwen3.8-27B-4bit under idealplace-style
review load (turns of 18–70K prompt tokens, ~1K generated), measured on the
clean process (PATCHES.md #103+):

- **The engine sat at one seat with a queue behind it.** `running=1` in 175 of
  191 samples, 133 with requests waiting; the cache already covered 76 % of
  prompt tokens and the median turn prefilled 5.1K tokens (~15 s) — yet TTFT
  was median 137 s / p90 479 s, 34 % of turns past opencode's 300 s timeout.
  **72 % of all turn time was TTFT, and almost all of that was queue wait.**
- **`KV_BUDGET_MB` 4096 → 8192**: mean running 1.1 → 3.1 rows, **0.49 → 0.89
  turns/min (~1.8×)**, TTFT > 300 s 34 % → 11 % (22 % over the rest of that
  afternoon). Median TTFT did *not* improve (a prefill now interleaves with
  2–3 decoding rows) — the win is the tail and the throughput. It also caused
  three OOMs until #106 made admission see real memory; do not raise a budget
  on arithmetic that assumes relief can act inside a step.
- **Cache reach for DEEP chains is decided by the SSD tier, not the RAM bag.**
  Under this load the bag turns over completely (12 evictions in two minutes).
  Stress test, 5 × 60K-token chains, deep follow-ups: **1,150 s → 463 s →
  123 s** as #107 / the 9 GB spill-queue cap / #108 landed — every hit in the
  final run arrived through an SSD promote (0.5–0.9 s for a 60K entry) against
  a 60K cold prefill of ~12 min (two concurrent rows ≈ 83 tok/s each).
  Reproduce with `scripts/fork/stress_deep_chains.py`.
- **Closed by the same data:** value-/session-aware eviction (the #85 verdict
  delta on the clean process is 2.9 % evict-to-reuse; the earlier 25 % measured
  relief thrash). What would move the needle next is *spill reliability and
  size* (SSD checkpoint dedup: every entry under one system prompt
  re-serialises the same ladder; a short entry is 3/4 fp32 GDN state), not a
  smarter RAM policy. *2026-10-13:* the dedup half measured 1.12× (not built);
  the size win was per-entry dead checkpoints, which #140 prunes (31 of 167 GB).

### 2026-10-05 — speedup-research probes (fork issues #40, #41, #55)

All on the Studio (M1 Ultra 64 GB, macOS 27.0.1, mlx 0.32.2), spare port
8791 with the production `Qwen3.6-35B-A3B-4bit` route's exact flags + env
(MoE fusion on, SSD dir redirected), the resident HA group untouched.

- **#40 wired-memory decay — REAL, kill gate passed.** mlx #4609's repro:
  wired drops 18.1 → 1.3 GiB within 2–5 s of GPU idle; the next 16 GiB
  compute takes 486–504 ms vs 23 ms warm (4 GiB: ~150 vs 6 ms, ~30–37
  ms/GiB). On the real route, the same cached one-token request: 136 ms
  back-to-back, 179 ms after 1 s idle, **441 ms after 3 s, ~575 ms after
  10–30 s**; a fresh ~2K-token prompt 2.67 → 3.15 s after 10 s idle. ≈ +0.45 s
  on every agent turn that follows a tool pause or user read, on a 19 GB
  model. **Unlike the laptop repro, a 1 s tiny-op heartbeat DOES keep it
  wired on the Studio** (lowest 17.8 GiB; first compute after 12 s idle 44
  ms vs 486); re-calling `set_wired_limit` does not. Fixes: (a)
  `sudo sysctl iogpu.disable_wired_collector=1` in the
  `com.local.gpu-wired-limit` LaunchDaemon (infra, needs sudo — untested), or
  (b) a fork idle heartbeat on the generation worker in the engine loop's
  idle branch, for N minutes after the last request (llama.cpp #17766 uses
  180 s). Not built. **(a) APPLIED 2026-10-05** (runtime sysctl by Tim;
  persisted in the infra LaunchDaemon, PR #692): the 16 GiB probe now holds
  35.4–35.7 GiB wired through 12 s idle, first compute 29–79 ms (was ~490).
- **#41 Metal command-buffer limits — BIG decode win, small prefill cost.**
  A/B/A/B + variants, T=0 SHA identical in every arm, prefill = 34,658-token
  cold prompt:

  | arm (`MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER`) | single tok/s | 4-stream agg | prefill tok/s | peak GB |
  |---|---|---|---|---|
  | default (×3) | 74.9–75.1 | 175.3–177.1 | 1166–1173 | 25.13–25.39 |
  | 1000 / default | 74.5 | 177.0 | 1175 | 25.39 |
  | default / 400 | 78.7 (+5 %) | 186.9 | 1108 | 25.39 |
  | **1000 / 200** | **87.9 (+17 %)** | **196.0 (+12 %)** | 1118 (−4.6 %) | 24.87 |
  | 1000 / 400 (×2) | 90.7–91.0 (+21 %) | 195.7–195.9 (+11 %) | 1092–1097 (−6.6 %) | 25.41 |

  The two knobs only pay together (ops alone null, MB alone +5 %). Peak
  memory moves within run-to-run noise (±0.26 GB) at 34.6K; the
  "+88 GB at 30K" report was a far larger MB limit. Upstream's dense-null
  result not re-checked here. Env-only, per route: the call is decode
  +17–21 % against prefill −5–7 % on MoE routes.
  **DEPLOYED 2026-10-05 12:18 at 1000 / 200 on 5 MoE routes** (infra PR
  #692). Post-deploy, each route's exact live cmd + env on a spare port, #41
  off → on, T=0 byte-identical on every route: GLM-4.7-Flash 62.5 → 75.8
  (+21 %), Nemotron-Cascade-2-30B-A3B 95.0 → 109.4 (+15 %), gpt-oss-20b
  107.3 → 114.1 (+6 %), gemma-4-26b-a4b 84.8 → 90.1 (+6 %); 35B-A3B live
  through llama-swap 77–78 → 84–85 tok/s. Not armed on the 45 GB class
  (Coder-Next, Next-80B) until a deep-prefill peak check.
- **#55 499000 crash — the non-KV-states variant of mlx-lm #1911 FIXES it at
  zero decode cost** (pure mlx-lm `BatchGenerator`, 512-token prompt, the
  per-step `mx.async_eval` of every non-`BatchKVCache`/`BatchRotatingKVCache`
  `.state` issued right after `BatchGenerator.next()` returns, i.e. where the
  fork's scheduler would hook it): `Qwen3.8-27B-4bit` base **crashes at
  10,561** (the documented wall), fixed runs **14,000 clean**, decode
  30.13 vs 30.10 → 26.42 tok/s at matched windows (+0.1–1.1 %);
  `Qwen3.5-4B-4bit` base crashes at 21,638, fixed runs 40,000 clean, same
  speed at every window. (Our 08-30 "periodic eval of all cache state" probe
  missed because it was periodic, not per step, and included the KV caches,
  whose per-step eval is what costs the PR version 15–25 %.) Supersedes the
  unarmed #84 clamp. **Built as #127, DEPLOYED 2026-10-05** (`f41b6c4`).

### 2026-10-05 (later) — #42, #54 probes and the mlx 0.32.3 bump (#50)

- **#42 dequantize-then-matmul for prefill — BELOW THE KILL GATE on M1
  Ultra.** mlx #4621's kernel probe at the real Qwen3.8-27B-4bit shapes
  (group 64), M = our 2048-token prefill chunk: gate/up (5120→17408)
  qmm 32.3 ms vs deq+mm 27.6 ms = **1.17×**; down (17408→5120) 32.6 vs 35.8
  = **0.91× (slower)**; the issue's own shape 1.19×. Weighted over the MLP
  that is ≈ +6 % of MLP time, ≈ +3–4 % of whole-model prefill — under the
  1.15× gate, before any T=0 shift or transient-memory cost. Identical on
  mlx 0.32.2 and 0.32.3. M ≤ 32 is 2–3× slower (decode must stay on qmm).
  Do not build; revisit only if a later mlx makes the down projection win
  too.
- **#54 thinking-budget processor — REAL, ≈ 3.4 % decode at short context,
  growing with context.** Qwen3.8-27B-4bit, exact live route on a spare
  port, A/B/A/B, T=0 reasoning byte-identical: budget on 29.1–29.2 tok/s
  single / 41.2–41.4 at 4 streams; flag removed 30.1–30.2 / 42.5–42.7
  (−3.4 % / −3.1 %, 1.5K-token sequences). The cost is mostly the per-step
  `tokens.tolist()` sync (host work at 1.5K is only 0.15 ms), and the
  host part is O(sequence): `tolist()` + the Python prefix compare over
  prompt + generated cost 1.5 ms at 16K, **5.9 ms at 60K, 9.6 ms at 100K**
  per step per thinking row, against a 33 ms 27B decode step. Fix =
  incremental sync (compare only the newly generated tail, fall back to
  the full walk on a rollback). Not built yet.
- **mlx 0.32.2 → 0.32.3 + mlx-vlm 0.7.2 → 0.7.4 (issue #50): neutral to
  +1.5 %, no memory change, T=0 shifts.** Old vs bump venv, each route's
  exact live cmd + env, spare port: 35B-A3B single 88.5 → 89.9 tok/s
  (+1.5 %), 4-stream even, 34.6K prefill 1111–1116 → 1129–1134 (+1.5 %),
  peak 24.6–24.85 GB both; Qwen3.8-27B-4bit 30.4 → 30.4, prefill 198 →
  198, peak 25.03 → 25.03 GB — mlx #4505's head-dim-256 SDPA memory win
  does not engage on the batched path at 34.6K. T=0 output shifts on both
  (expected: tie cascade), diverging late between equivalent wordings.
  transformers stays 5.17: 5.18 requires huggingface_hub ≥ 1.31 (from
  1.10) + hf-xet, no gain for us. Gates on the bump venv: Studio suite 4476/0;
  e2e lazy_restore 7/7, ssd_prefer 6/6, recovery_signalling 7/7 (default
  text model — pointed at the VLM-capable Qwen3.5-4B without --text-only its
  injector never fires), short_system_share, recurrent_eval, divergence_log;
  vision sweep 10/10 on gemma4, glm4v, mistral3, qwen3_5 (identical to prod;
  Qwen3-VL-30B-8bit skipped — too big beside the resident HA 35B).

### 2026-10-05 (evening) — HA-down validation window

- **#41 is architecture-dependent: OFF on the Qwen3-Next class.**
  - Coder-Next and Next-80B (45 GB), exact live route config, A/B/A/B: decode +16 % (55 → 63.5 tok/s), T=0 identical. But a ~103K-token cold prefill **hits Metal OOM at 63.2–63.3 GB with the env on**; it completes at 51.15 GB without it (both models, both rounds). The +88 GB report in mlx #4521 was this failure mode. Not armed; the routes carry a do-not-arm comment.
  - The 5 armed routes, re-checked near their 131K cap: the 35B-A3B at 127K completes, peak 26.98 → 26.97 GB, decode 78 → 90; Nemotron at 127K, 23.03 → 23.03 GB, 95.5 → 109.8; gemma-26b at 127K, 23.98 → 23.98 GB, 85.4 → 90.3; gpt-oss at 102K, 16.8 → 16.8 GB; GLM-4.7-Flash at 49K, 22.26 → 22.32 GB, 61.3 → 75.6. Prefill −0–4.5 %. No OOM anywhere.
  - Side finding: GLM-4.7-Flash cannot finish a 108K prefill inside its 600 s route timeout, so its 131K cap is unreachable (config mismatch, pre-existing).
- **#48 staged crash recipe on mlx 0.32.3 — PASS.** 27B-8bit exact live route, seeds 43.4K + 46.7K then a divergent 93.7K prefill: all 200, pressure relief evicted one entry at a **51.6 GB peak** (July: 50.1–51.6 GB), 0 Metal OOM, 0 recoveries.
- **#131 SJF admission under load on the real Qwen3.8-27B-4bit** (exact live route, production budgets; one short turn decoding, a ~50K cold request the KV budget defers, then 5 short turns every 5 s): with **FCFS the 5 short turns got their first token at a median 344 s** (past opencode's 300 s timeout); with **SJF the median was 23 s (max 33 s)**. The deep request finished at 339 s vs 326 s (+13 s); 5 reorders, no starvation hold.
- **Vision:** Qwen3-VL-30B-A3B-8bit sweep 10/10 on mlx 0.32.3 / mlx-vlm 0.7.4, which completes the 5-arch verification of the bump.

## Watch list / open items

- **GDN blocked_seq prefill kernel (from oMLX): REFUTED at the kill gate
  same day (2026-09-04).** The trial's instrument-first step killed it in
  20 minutes: stock kernel at chunk shape (T=2048, Hk16/Hv32/D128, release
  mlx 0.32.2) = 3.51 ms/layer-call, so an 8K MoE prefill spends
  4 chunks × 30 GDN layers × 3.51 ms ≈ 0.42 s of 4.75 s = **~9 % GDN
  share** (kill gate was <20 %); dense 27B-8bit ≈ **2 %** (its 32.7 s
  prefill is 8-bit matmul-bound). GDN is linear in T vs quadratic
  attention, so the share *shrinks* exactly where prefill hurts (~4 % at
  32K, ~2 % at 91K). A perfect free kernel caps at +9 %; oMLX's ~2× claim
  nets ~4 %/~1 % — and our stock kernel at 16K (18.75 ms) is already
  faster than the 29.7 ms "stock" oMLX benchmarked against on its
  hardware. Also explains why oMLX's own E2E prefill (1483 tok/s) didn't
  beat ours (1512). Hybrid prefill levers must attack attention or the
  quantized matmuls, not the GDN recurrence.
- **Metal toolchain absent on the Studio AND the laptop** (CLT only, no
  Xcode): blocks building mlx PRs from source, oMLX's native steel-attention
  /weighted-sum/q4-mlp extensions, and any custom AOT kernel work. One-time
  manual fix if kernel experimentation continues: install Xcode + Metal
  toolchain component on the Studio (Tim's call — CI artifact wheels cover
  semantics-only testing meanwhile).
- **KV-cache quantization for long-context decode: REFUTED 2026-09-05**
  (mlx-lm built-in `kv_bits`, in-process ladder on Qwen3.8-27B-8bit,
  release mlx 0.32.2, T=0, 128-tok decode after real prefill):

  | ctx | fp16 | 8-bit | 4-bit | fp16 peak | 8-bit | 4-bit |
  |---|---|---|---|---|---|---|
  | 32K | 17.43 | 15.72 (−10 %) | 15.78 (−9 %) | 36.1 GB | 35.1 | 34.7 |
  | 64K | 15.69 | 13.25 (−16 %) | 13.08 (−17 %) | 41.1 GB | 39.3 | 38.3 |
  | 96K | 15.02 | 11.40 (−24 %) | 11.27 (−25 %) | 46.3 GB | 43.5 | 42.0 |

  Quantized-KV decode is a **regression that worsens with context** — the
  exact opposite of the bandwidth hypothesis: mlx's quantized-SDPA path is
  compute-bound on M1 Ultra and its dequant work scales with context faster
  than the read savings. Prefill unaffected (~200/177/155 tok/s in every
  config). Memory saving is real but small (−2.8…−4.3 GB at 96K vs a
  46 GB peak) and 4-bit already shifts T=0 output at 32K (quality risk).
  Only revisit if a fused quantized-KV SDPA lands in mlx (the mlx-qsdpa
  claim, still n=1 unreplicated) or on M5-class hardware. Note: hybrid
  models were the wrong target anyway — only 16 of 64 layers carry KV;
  the same math rules out a big win a priori (~8–12 % read share).
- **mlx PR #4020 — gated-delta Metal kernels: DOWNGRADED 2026-09-04 from
  "big pending win" to routine pin-bump.** Tested pre-release on this box via
  the PR's own CI wheel (head `c7e1a2a`, merge-ref build) + a 3-line
  env-gated dispatch shim in mlx-lm's `gated_delta.py`:
  - **Semantics verified**: `mx.fast.gated_delta_update(q,k,v,g,beta,
    initial_state,mask)` matches mlx-lm's existing kernel bit-exactly at
    T=1 and to fp32 epsilon at prefill shapes, straight pass-through (no
    q-scaling — the model scales, same contract mlx-lm #1823 documents).
    Integration when it lands is trivial.
  - **Speedup on our stack ≈ nil**: kernel-vs-kernel inside the same wheel
    (both paths share identical host overhead) at Qwen3.6-35B GDN shapes
    (Hk16/Hv32/D128, M1 Ultra): decode T=1 **1.12×** wall, prefill T=4096
    **0.98×** (parity). The old kernel is ~1–2 % of a release-build decode
    step, so end-to-end expect **≤ ~3 % decode, nothing on prefill**. The
    PR's 1.3–2.2× headline is against a baseline we don't have — mlx-lm's
    own JIT gated-delta kernels (which our pin ships) already sit within
    ~12 % of the fused kernels on this hardware. Corollary: oMLX's +13 %
    is mostly its burst-decode pipeline, not GDN kernels.
  - **T=0 outputs shift** (argmax-tie cascade from 1e-8 prefill drift;
    diverged at token ~100–150 on the 35B). The byte-identity gate WILL
    flag the pin bump that picks this up — expected, not a bug.
  - **CI artifact wheels are debug-slow** (25 vs 77.5 tok/s on identical
    setup) — usable for semantics and same-wheel kernel ratios, never for
    absolute end-to-end numbers. (No Metal toolchain on the Studio or the
    laptop — CLT only, no Xcode — so building release wheels locally is
    blocked; the CI artifact route is the pre-release test path.)
  Still take it at the next mlx release (free ~1–2 %, upstream-maintained),
  just not as an event. Test residue: `~/bench-2026-09-04/{gdn-env,ctl-env}`
  on the Studio, harness `gdn_test.py`. Related draft: mlx #4409.
- **DRY-off-on-4bit** — pending config call (worth the measured 3.7% on that
  route; recommendation on record 2026-09-02).
- **mlx-qsdpa** (fused quantized-KV SDPA, claims 1.56–1.71× at 64–128K on
  M2 Ultra): the only untested idea left. n=1 unreplicated repo — if ever
  re-opened, first step is a half-day standalone kernel replication on this
  box (kill: <1.2× at 128K), only then discuss integration.
- **Requant split** (27B at ~5–6bpw DWQ; 6-bit RTN vs DWQ-4bit-MoE) — a
  quality/speed trade from the 2026-08 research, still unexplored.
- **`--compile` flag is a proven no-op** (instance-level `__call__` wrap is
  never invoked through `model(x)`; verified empirically 2026-09-03) — delete
  or document in a future hygiene patch. The useful granularity is already
  `mx.compile`d inside mlx-lm's model code (39 sites).
- Tiny hoist candidate: `gemma4_text.py` builds `mx.array(cache.offset)` per
  layer per step.
- Upstream watch (unchanged): mlx-lm #1821 (499000 leak site), #1778 (cache
  state refactor — tripwire armed), mlx #4431 GQA batch-offset fix (merged,
  unreleased), mlx-vlm 0.7.0 stable (re-run the arch sweep before taking).
- mlx-lm #1799 (gated-delta readout scale): CLOSED upstream as incorrect
  (2026-09) — the landmine defused itself; a plain pin bump can no longer
  pick it up.

### 2026-11-01 head-to-head: fork vs oMLX 0.7.3 release build

`Qwen3.5-9B-4bit` (hybrid), official DMG with its custom kernels, Studio spare port, natural prompts, T=0, thinking off, usage-counted tokens, 2 rounds in alternating order, HA route loaded. Rounds agreed within 1 % except oMLX 2-way (120.7 / 131.6).

| Test | Fork | oMLX 0.7.3 | Read |
|---|---|---|---|
| Serial decode | 93.4 tok/s | 96.9 tok/s | oMLX +3.7 % |
| 2 streams, aggregate | 134.7 | 126.2 | fork +7 % |
| 4 streams, aggregate | 162.9 | 155.4 | fork +5 % |
| 8 streams, aggregate | 177.4 | 333.9 | **oMLX 1.9×** |
| 5 concurrent cold, 7.4K system | 48.8 s TTFT | 45.5 s TTFT | oMLX −7 % |
| 5 concurrent warm, same system | 0.45 s | 1.00 s | fork −55 % |
| Sequential warm, same system | 0.16 s | 0.23 s | fork −30 % |
| Peak RSS | 5.8 GB | 7.4 GB | fork −22 % |

The 8-stream gap is row-fused decode, which starts at 6+ rows (oMLX #4977). It also explains why it does not show at 4. Our route logs since October never show more than 4 running (27B-4bit: 1,085 samples at 1, 46 at 2, 10 at 3, 1 at 4; 35B, 14B: 1 only), so it pays nothing today, and mlx #4712 / #4728, already merged, bring M1–M4 row kernels with the next release. Do not build it. Worth a check after mlx 0.32.5: whether it also shifts the "~1.2× batching ceiling" (lever 2), which was measured before these kernels.

Remaining small gaps: serial +3.7 % and cold prefill −7 % on this model. Not investigated; this is a single 9B result, so do not generalise it to the MoE routes. oQ quantisation (#4930) is untested here: it needs a requant and a quality run.

### 2026-11-16/17 — external MTP drafter head on the 27B-8bit: SHIPPED as #160 (text path), 4-bit REFUTED

Full write-up in PATCHES.md #159/#160; data in `reports/mtp-drafter-2026-11-16/`.

- **What changed since lever #1 was refuted.** Not the hardware. A 457 MB drafter *head* (`Qwen3.8-27B-MTP-8bit`) costs almost nothing per draft, and on the 8-bit weights a 2-position verify forward is far from 2x a 1-position one. A separate draft *model* is still a loss.
- **Text model, offline, 342 runs:** one draft per round +24..34% up to 21K context, +4..15% at 62K. More drafts per round do not help.
- **Real server, production flags:** +10..18% text, +22..25% tool calls, +22..26% at 21K, cache hits unchanged. The gap to the offline number is lost host/GPU overlap (plain decode pipelines with `mx.async_eval`); open follow-up.
- **4-bit pair: loss** (-6..-35%). Plain 4-bit decode is ~32 tok/s; the verify is not cheap enough there. Do not enable on 4-bit routes.
- **T=0 output is unchanged** with the mlx-lm text model (300/300 tokens, zero cache difference). The byte divergence seen with raw mlx-vlm comes from its own states-emitting kernel, not from speculation as such.
- **Method notes.** A model-free equivalence test with a tolerance needs a negative control (a wrong rollback is 0.24 off, float noise is 5e-6). A few runs stalled to 2-5 tok/s in plain and speculative decoding alike; read min/max, not only means.

### 2026-11-17 (later) — drafter follow-ups: #161 SHIPPED, three levers REFUTED

- **#161 (round overhead):** real server now +20..32% text, +30..33% tool calls over no drafter (was +10..18% / +22..25% with #160). The fix was a per-round check doing 24 tiny GPU round trips, not anything structural. Lesson: on this box a `.item()` on a lazy scalar costs ~0.3 ms; 24 of them per round is 10% of decode.
- **`mx.async_eval` is not a free overlap** for a 27B graph: ~70 of 72 ms sit in the submit call. Overlapping rounds with emission bought ~2%.
- **Two drafts per round: refuted on the server** (acceptance 62%, round 97 ms).
- **Drafting with two concurrent requests: refuted** by forward timing (second position +12% at B=1, +53% at B=2 -> ~29 vs 30 tok/s aggregate). Plain batching on 8-bit is 30 positions/s at B=2 and 34 at B=4 against 18 single - better than the ~1.2x measured on 4-bit in lever #2.
- **More CPU threads: nothing to gain**; a round is 59.5 ms of GPU body, 2.5 ms head, 3.2 ms drafter.

### 2026-11-20 — #42 dequantize-then-matmul at 8-bit: REFUTED again; the 0.5 s "fork gap" was not a gap

- **#42 at the 27B-8bit's own shapes** (`scripts/fork/probe_dequant_prefill.py`, M = 2048, group 64, mlx 0.32.4, every linear in Qwen3.8-27B weighted by layer count). The linear layers are **8.77 s of a ~10 s chunk** (2048 tokens at ~205 tok/s), so prefill is matmul-bound, as recorded. Dequant + bf16 mm wins 1.13-1.20x on every projection except `mlp.down` (0.90x, the same loser as 4-bit). Whole-model 1.08x. Picking the winner per projection saves ~0.9 s per chunk, **~9 % of prefill**: under the 1.15x gate, and it breaks T=0 byte identity like #97. The 4-bit rerun matched October (1.07x). The ceiling is the hardware: a plain bf16 matmul at these shapes reaches ~13.6 TFLOPS, so prefill cannot pass ~230 tok/s with any kernel choice. Do not build.
- **The 27B "fork 0.5 s later on cached tool turns" (fork-vs-upstream 2026-11-19) is not engine overhead.** Both prefill at ~205 tok/s; at equal size the gap is 1 % (1,160 tokens: 5.68 s vs 5.62 s). The fork's later turns had ~100 more tokens because its sampled model answered in text on three turns and the harness sent that text back.
- **Where agent latency was actually going: the template, not the kernels.** A new user message after a tool loop re-prefilled 7.4K of 12.1K tokens (35 s) because the route's template, under `preserve_thinking: false`, rendered stripped-reasoning turns with an empty think block inside the loop and none after a user message. Fixed in the template (#170, infra repo): 33.6 s -> 6.7 s on the same bench.

### 2026-11-21 — overnight metrics after #170: two refuted levers, one fix (#171)

- **Longer TTL on the 27B-8bit: NOT a lever.** The route restarted 26 times in 21 h, because `ttl: 600` unloads it between hourly jobs. But the jobs share 3-41 prompt tokens with each other: the template puts each job's own tool list first. So a resident route's RAM cache would not have hit them either. The TTL went back 3600 -> 600 on 2026-09-15 because `voice-reload.sh` holds HA voice down while a non-HA model is loaded, and the SSD tier covers what restarts do lose. Keep 600.
- **Denser checkpoint ladder: NOT worth it.** A divergent restore snaps down to a checkpoint, and the recomputed gap cost 7-11K tokens a day over the last week (~35-55 s of prefill; 104 restores ever lost >= 1K, max 6.3K). Raising `VLLM_MLX_SYSTEM_KV_CHECKPOINTS` 8 -> 16 costs ~150 MB of recurrent state per checkpoint, ~1.2 GB more per entry, on a route already squeezed by memory relief.
- **Shipped instead: #171**, which stops SSD promotes that cannot restore anything (466 of 715 historically) and reconciles nested JSON tool arguments.
- **Not the engine's to fix:** daily repeats of one job share only ~4,000 tokens with yesterday's run (likely a date early in the prompt). Moving per-run values after the tool block in the Hermes job prompts would let each job restore its whole prefix.

### 2026-11-23 — templated classifier prompts (fork issue #127): #177 BUILT, not deployed

- **14B email classifier: 0 hits a day since 11-14** because the SSD tier's fixed 64-entry cap is smaller than the job's daily ~90 repeated prompts (LRU cycles). ~1.3 s per request, ~2 min/day. Fix: an entry-cap knob plus route config.
- **27B-8bit transaction classifier: restore 0 on ~55 calls a day** that share ~490 tokens. The prompts part ways inside one user message, where there is no checkpoint, and #117's cut needed a hit. ~2 min/day. Fix: cut on a miss too.
- **Earlier first checkpoint / lower `partial_min`: NOT the lever.** The 157-token news template is under a minute a day. The real levers are in the clients: daily re-classification of the same items, and the variable item placed before the fixed instructions.

### 2026-11-23 — verify width on the 27B-8bit (#110): model-free n-gram / suffix drafting KILLED

- **Forward cost by verify width** (`scripts/fork/bench_verify_width.py`: body + head + argmax, batch 1, random-token context, median of 24-32 warm reps, every window checked idle via `num_running`; mlx 0.32.4). In plain steps (55.4 ms at 4K): S=2 1.22-1.29x, 3 1.48, 4 2.03, 5 2.21, 6 2.76, 7 3.12, 8 3.70, 9 3.84, 10 4.18, **12 4.13, 16 4.45, 24 4.21, 32 3.80**. So cost is near-linear (~0.37 step per extra position) from 2 to 10 and then **flat at ~4x from 12 to 32** (151 positions/s at S=32 vs 18 single; presumably the quantized matmul switching kernels). 16K context is ~5% dearer (S=16 4.74x). The #160 recording forward (the rollback machinery) adds 0-16% on top (S=16 at 16K: 5.51x).
- **Break-even** (accepted tokens per round must reach the cost): S=4 needs 1.03 accepted drafts per round (i.i.d. acceptance 0.55), S=8 2.7 (0.76), S=16 3.45 (0.78), S=32 2.8 (0.74). S=2 needs 0.24.
- **Replayed on 29 real opencode sessions** answered by this model (219 turns, 209K output tokens, median context 18K; `scripts/fork/sim_ngram_drafting.py`, n-gram 3-8 over the turn's context): drafts exist on 35-54% of steps and accept 2.0-2.8 tokens per drafted round at k >= 7, below every wide break-even. A plain n-gram drafter peaks at 1.29x at k=2, which is less than the MTP head already gives (1.39x model-level with the live 0.80 acceptance). The best mix (wide verify only on an 8-token match, K=31, MTP otherwise) is about **+8% over MTP alone before any host overhead**, and the recording forward eats most of that. Below the 1.15x gate: do not build.
- **Keep:** the flat cost from 12 to 32 positions is new. It is the shape to re-check for anything that verifies or decodes many positions at once (for example a wide tree, or a much better drafter).
- **Note:** S=2 measured 1.22-1.29x median here against 1.12x on 2026-11-17; the fastest reps still match 1.12x (bimodal times), so the old number was the good mode, not a regression.

### 2026-11-23 — mlx-lm MoE single-token kernels (#2053/#2054/#2044) vs #96 (fork issue #111): gate KILL on T=0, +14 % decode, take at the pin bump that merges them

`scripts/fork/probe_moe_kernels_111.py`. Qwen3.6-35B-A3B-4bit-DWQ, batch 1, standalone `generate_step` (not the server), PR kernel files loaded as an overlay (venv and mlx-lm 0.32.2 untouched), deployed `MLX_MAX_OPS_PER_BUFFER=1000` / `MLX_MAX_MB_PER_BUFFER=200`, 4,058-token prompt, 256 tokens at T=0. 7 variants interleaved over 6 rounds, one process per (round, variant), 2 timed runs each after a warm-up. Samples where a live route stepped were discarded (10 of 92). n = 10-12 per variant.

| variant | decode tok/s, median (min-max) | prefill tok/s | vs #96 decode | T=0 vs stock |
|---|---|---|---|---|
| a stock | 89.17 (88.98-89.30) | 1540 | -1.5 % | — |
| b #96 (deployed) | 90.57 (90.41-90.64) | 1496 | — | identical |
| c1 #2053 combine | 93.85 (93.62-94.20) | 1537 | +3.6 % | diverges at token 77 |
| c2 #2054 softmax_topk | 92.88 (92.23-93.11) | 1523 | +2.5 % | diverges at token 73 |
| c #2053 + #2054 | 103.49 (102.24-103.72) | 1523 | **+14.3 %** | diverges at token 73 |
| e #96 + #2054 | 94.45 (94.34-94.66) | 1505 | +4.3 % | diverges at token 73 |
| d #96 + #2053 + #2054 | 103.45 (103.20-103.86) | 1508 | **+14.2 %** | diverges at token 73, same tokens as c |

- **Decode is a real +14 %, far outside noise** (ranges do not overlap). The two kernels together give more than the sum of each alone (+3.6 % and +2.5 %). Prefill does not change: the kernels are single-token only.
- **Gate fails on T=0.** Each kernel changes the output on its own, and every run of a variant produced the same tokens. #2054 picks the top-k from fp32 logits, while stock picks it from the bf16-rounded softmax with `argpartition`. In 17 of 160 random single-token cases on the real layers the selected expert set differed, because bf16 ties at the k-th place break differently. #2053's fused GLU and weighted sum is 1.3 % relative error from the `gather_qmm` path (bf16 rounding, no bug). This is the same failure as lever #10.
- **#2044 was not timed: it never runs at these shapes.** At head `61accb9` it returns to the generic path for T < 2 and for T·k/E > 24 (a 2048-token prefill chunk is 64). Its win is multi-stream decode (B = 8-32), which is a separate question.
- **#96 coexists with #2053.** In `d`, #2053's gate/up kernel is pointed at #96's fused `[up; gate]` tensor (gate at row offset N). It gives the same output as unfused #2053 (max abs diff 0) and needs no second weight copy. So a port does not require dropping #96.
- **Side finding:** in this standalone loop #96 is only +1.5 % decode over stock with the #41 buffer env on, and −2.9 % on prefill. The recorded +12.8 % was a server measurement taken before #41. Re-check #96 on the server before relying on it.
- **Verdict:** do not port into the fork; it would break the T=0 byte-identity gate on 7 MoE routes. Take these kernels at the mlx-lm pin bump that merges #2053 and #2054, and accept a new T=0 baseline there. A port would need: the two kernel files, a fork-side `combine` on `FusedSwitchGLU` using the fused-layout kernel above, routing patches per model class (each MoE model computes routing in its own `__call__`), an env gate, and a deliberate re-baseline of the T=0 tests.

### 2026-11-24 — survey verdicts without a line yet (fork issues #102-#127)

- **All-true GDN mask (#116): NULL.** Standalone mlx-lm 0.32.2 `BatchGenerator`, mlx 0.32.4, 27B-8bit, B=1, 4,074-token prompt, 256 tokens, interleaved runs (n=6-7). Decode 18.90 → 19.13 tok/s (+1.2 %, under the ~2 % gate), prefill +0.5-0.9 %; T=0 byte-identical on all 20 runs. No fork patch; arrives free with mlx-lm #2023 at the next pin bump. Not done: `MLX_GDN_PACKED=0` control, server-level A/B (the live route decodes through the MTP drafter).
- **Branch-point checkpoint (#102/#103): KILLED.** 27B-8bit divergence log, 4,350 events over ~50 days: events with `snap_loss` ≥ 512 are 218 requests / 324K tokens = ~43 s/day upper bound, ~8 s/day realisable (the first occurrence of a split always pays). #117 already cuts prefill at the divergence (`add_divergence_cut`). Only the 27B routes log divergences; prefill seconds are estimated at 150 tok/s, not measured.
- **Checkpoint payload dedup (#104): KILLED, nothing to remove.** Checkpoints hold only recurrent / window state, the attention KV is stored once per entry, so there is no repeated KV inside an entry to dedup. Laptop code reading only; byte sizes are estimates, nothing measured on the Studio.
- **llguidance fast-forward tokens (#107): KILLED.** Forced share on three realistic schemas is 11-27 % (laptop, no model, llguidance 1.9.1), in short runs of a few tokens. Best case 5-12 % of steps on structured-output requests only, and it needs ragged steps in the lock-step batch, recurrent-state handling and a rework of the #89 stop protocol. Nothing Studio-measured.
- **Shipped: match-memo (#109 → #178).** One request's admission sequence scans the bag once instead of once per question: saves 4-25 ms per deep request at 1-4 deep chains (8 x 100K: 67.7 → 24.2 ms; LCP calls 50 → 10). Laptop M1 Pro, n=15 medians; low priority, kill switch `VLLM_MLX_BATCHED_MATCH_MEMO=0`.
- **Shipped: llguidance whitespace prefilter (#126 → #176).** The per-step whole-suffix decode now runs only when a 256-char whitespace run is possible: 0.46 / 1.03 → 0.31 / 0.45 ms per step at 500 / 2,000 tokens (laptop, real Qwen3 tokenizer). ~0.6 ms/step at 2K tokens, no deploy urgency.
- **Opt-in: templated-prompt reuse (#127 → #177).** Miss-cut checkpoints plus a SSD entry-cap knob (`VLLM_MLX_SSD_SYSTEM_KV_MAX_ENTRIES`); worth ~2 min/day on the 27B classifier. See the 2026-11-23 section above. Real-server behaviour unchecked.

### 2026-11-24 (later) — bench verdicts: launch context, MoE kernels in production, per-hop TTFT, model trials

Numbers are from the verdict comments on fork issues #111, #113, #114, #115 and infra issues #1151 and #1156 (private repo; numbers and mechanism only).

- **launchd `ProcessType` (infra issue #1151): CONFIRMED, APPLIED 2026-11-24.** A launchd job with no `ProcessType` runs at scheduling priority 20 (spawn type daemon, jetsam priority 40); an SSH-started process is 31. llama-swap sets nothing on its children, so every route inherits 20. Qwen3.6-35B-A3B-4bit, deployed build, MoE kernels armed, T=0, 300 tokens, spare port, ~4K prompt, n=4 per variant:

| How the server is started | Priority | Decode tok/s, median (min-max) |
|---|---|---|
| From SSH (control) | 31 | 99.61 (99.49-99.70) |
| launchd, `ProcessType=Interactive` | 31 | 99.65 (99.54-99.77) |
| `nice -n 10` | 31 | 99.52 (99.38-99.71) |
| launchd, no `ProcessType` (previous setup) | 20 | 93.14 (92.36-93.72) |
| launchd, `ProcessType=Standard` | 20 | 93.27 (92.15-94.00) |
| `taskpolicy -c utility` | 20 | 92.41 (91.87-93.27) |
| `taskpolicy -c background` | 4 | 15.15 (15.02-15.32) |

  - The cost is host-side work between GPU steps: ~7 % at a 4K context, ~0.3 % at 60K (cold ~60K request, n=2: TTFT 68.4-68.7 s in all three of control / no `ProcessType` / `Interactive`; decode 63.34 / 63.25 / 63.42 tok/s). Prefill is unaffected. It helps short-context traffic (voice, classifiers), not deep agent sessions. `Standard` does nothing; `Background` (and `Adaptive` when backgrounded) is catastrophic, never use.
  - Applied to the llama-swap daemon plist with a daemon reload; routes now run at priority 31. Live 35B route, same prompts and harness: direct 93.5 (n=3) → 100.7-100.9 (n=2, one further run 98.8); via llama-swap 92.0 (n=3) → 100.8-100.9 (n=3). **Caveat: the "after" requests were prefix-cache hits and the "before" ones were cold** (decode is measured after the first token in both, but the conditions are not strictly identical).
  - **Measured on the 35B-A3B only.** The mechanism is model-independent; the gain on the 27B, 14B or vision routes is an expectation, not a measurement.
  - Gotcha recorded in the infra plist: do not chain `launchctl bootstrap` after `bootout` with `&&` (bootout can return non-zero while still stopping the service; the bootstrap then never runs and the daemon stays down).

- **MoE decode kernels (#179, fork issue #111) under production conditions.** The 2026-11-23 standalone verdict (+14 %, T=0 changes, do not port by default) stands; #179 later shipped as an opt-in (`VLLM_MLX_MOE_DECODE_KERNELS=1`, default OFF, `Qwen3NextSparseMoeBlock` single-token forwards only) and is armed on the 35B-A3B route. Earlier server A/B on PR #133 (spare port): 87.6 → 99.5 tok/s, **+13.6 % at 4K, +10.9 % at 32K, T=0 output changes, 1 of 20 prompts byte-identical.** Re-check on the deployed build `37428071` (same ~4K prompts, T=0, 300 tokens, live 35B + voice resident, 35B-A3B only):

| Condition | n | Decode tok/s, median (min-max) |
|---|---|---|
| Fresh spare-port process, kernels off | 6 | 87.43 (86.98-87.67) |
| Fresh spare-port process, kernels on | 6 | 99.47 (99.36-99.68) |
| ...on, behind the route-log wrapper | 6 | 99.60 (99.46-99.84) |
| ...on, from source instead of the installed package | 6 | 99.47 (98.49-99.78) |
| Live armed route, direct (before the `ProcessType` change) | 3 | 93.5 (93.1-93.7) |
| Live armed route, via llama-swap (before the `ProcessType` change) | 3 | 92.0 (91.8-92.2) |

  - The kernel gain reproduces on fresh processes: **+13.8 %** (87.43 → 99.47); warm repeats in one process 87.6 vs 99.4 (4 runs each). The live route read ~6 % below a fresh armed process on the same build; the launch context (priority 20) was the leading hypothesis in the #111 comment and the `ProcessType` result above is consistent with it (live route 100.7-100.9 afterwards). The live route with kernels off was never measured, so the live-route gain from the kernels is inferred.

- **Per-hop TTFT (infra issue #1156): diagnosis only, nothing changed; the "a hop adds tens of ms" gate was not met.** Route Qwen3.6-35B-A3B-4bit resident, same tiny prompt per hop, T=0, streaming, `max_tokens=1`, cached prefix, n=20 per hop in 4 alternating blocks. Engine direct 104.7 ms median (p90 105.4); llama-swap +0.2 (localhost) / +0.9 (LAN); HAProxy +5.1 (`option http-server-close` opens a fresh backend connection per request, the likely cause); LiteLLM `-fast` route, cache bypassed, 138.3 ms (+27, per-block medians 130-158) and `/llamaswap` passthrough 178.8 (+68 vs HAProxy), p90 reaching 170-225 ms (the pod has a 500m CPU limit); ingress to llama-swap +14.6 vs a laptop LAN baseline of 110.2; ingress to LiteLLM +45.6. Full chain ~155 ms vs ~105 ms at the engine. **No SSE buffering at any hop:** 50 chunks per 50-token response everywhere, median inter-chunk gap 9.4-9.5 ms at every hop (p90 9.9 ms at the engine, 10.3-11.5 ms behind LiteLLM/Traefik), 0-1 % of gaps under 1 ms. Not measured: in-cluster ingress hops (ingress was timed from a laptop, so it includes Wi-Fi/LAN variance), concurrent load, whether the LiteLLM cost scales with context length. **Methodology note:** LiteLLM's response cache (see the lessons above) replays an identical request without touching the engine.

- **Model trials (fork issue #114): INCONCLUSIVE for Muse Glimmer 30B, Flint NOT RUN.**
  - **Muse-Glimmer-30B-4bit** (dense, already an opt-in route since 2026-10-16 with fork #147 parsers; no MTP/draft weights exist): spare port beside the resident Home Assistant set, T=0. Time to ready 8.4 / 9.2 s (two starts); Metal active 15.7 GB, peak 17.9 GB at 4K; decode at 4K 29.5 tok/s (29.4-29.6, n=4); prefill at 4K 209 tok/s (177-209, n=4; the 177 was the first run after a restart); 4,055 of 4,076 prompt tokens cached on every follow-up (n=3; ~1.5 s vs 19.5 s cold first-turn TTFT). About 3x slower at decode than the 35B-A3B (92.3 tok/s at 4K on the live route that day, before the `ProcessType` change). Function: single tool call (stream and non-stream) and strict json_schema pass; parallel calls 1 of 2 (one call per turn by design). Fixed set at T=0, n=16 tasks (a screen for gross failure, not a quality verdict): assistant prompts with tools 9/10 + 1 partial, coding 6/6 unit-tested. **Stopped by the memory guard** when a live client request loaded the embedding route (~4 GB) on top of the Home Assistant set and the spare (swap 146 MB → ~2.2 GB, pressure briefly critical); 32K runs, the image request and same-session incumbent runs not done. Not a candidate to replace the Home Assistant route.
  - **Flint 40B-A2.5B: NOT RUN.** The GGUF declares `general.architecture = flint` and the llama.cpp build on the box (commit `d812350`, 2026-10-05) has no such architecture. Unchecked alternative: mlx-vlm 0.7.12 ships a `flint` module (mlx-lm 0.32.2 does not), so an MLX build may load through the fork's MLLM path with no llama.cpp.

- **Not added:** the all-true GDN mask (#116, +1.2 % NULL) already has its line in the 2026-11-24 survey section above.

### 2026-11-27 — #96 fusion re-check with the #179 kernels armed, Flint through MLX, `--vision-unified`, mlx 0.32.5 bump

- **#96 MoE gate/up fusion no longer earns its keep where the #179 kernels are armed (fork issue #148): NULL, drop the env line from the 35B-A3B route at the next config touch.** Qwen3.6-35B-A3B-4bit, live route argv and env (incl. the #41 buffer env) on a spare port with the resident Home Assistant LLM held out, fork `300c5831`, mlx 0.32.5, fresh process per variant, T=0, unique-nonce prompts, 300 tokens, rounds interleaved; both flags confirmed bound per process (`moe_kernels` 40 blocks; `[moe-fusion] fused 40`).

  | Variant | Decode ~4K, tok/s median (min-max) | Decode ~32K | n per size |
  |---|---|---|---|
  | A kernels + fusion (deployed) | 99.70 (99.53-100.01) | 76.16 (72.19-76.22) | 6 |
  | B kernels, no fusion | 99.23 (99.12-99.36) | 75.94 (75.88-76.07) | 6 |
  | C fusion, no kernels | 87.70 | 68.72 | 4 |
  | D neither | 85.74 | 68.19 | 4 |

  - Fusion on top of kernels: +0.47 % at 4K, +0.29 % at 32K, at the noise floor (within-variant spread 0.1-0.4 %). Fusion alone: +2.3 % / +0.8 % — **the shipped +12.8 % does not reproduce on today's stack** (that the #41 buffer env absorbed it is an inference; buffer env off was not run). Kernels alone: +15.7 % / +11.4 %.
  - T=0: A = B and C = D on 3 fixed prompts in every round. Memory: identical active after load (20.66 GB) and identical peaks at 4K / 32K; +0.28 GB transient at load. Prefill unaffected (≤1.5 %).
  - Not run: 4/8-way concurrent decode (fusion's old +9 % there), other MoE routes. Keep the patch for routes without the kernels. Two more reasons to drop the env on kernel routes: it silently un-fuses on the next mlx-lm layout (#118 row A), and `--vision-unified` refuses to start with it.

- **Flint 40B-A2.5B through MLX (fork issue #139): runs only through the MLLM path; not a route yet.** `mlx-community/flint-mixed-3-4bit` (17.8 GB), `--continuous-batching --mllm`, mlx-vlm 0.7.12 (mlx-lm 0.32.2 has no `flint` module, so `--text-only` fails to load). T=0, 300 tokens, n=5: decode 57.2 tok/s at ~4K and 45.6 at ~32K, prefill 1,371 / 1,023 tok/s, peak 19.8 / 24.4 GB; exact re-send reuses 4,029 / 4,029 tokens (MLLM prefix cache only — no batched system-KV). Coding 8/8 at the vendor sampling; agent prompts 2/4 at T=0 with one runaway tool-argument loop to the token limit. Vendor benchmarks put it below Qwen3.8 27B on every shared row. Revisit when mlx-lm ships Flint support.

- **`--vision-unified` (#181) is not a speed lever, recorded for its costs:** text decode on the 27B-8bit unchanged vs `--text-only` (21.87 vs 21.77 tok/s, drafter counters identical), +0.92 GB resident. The vision encode is one atomic scheduler step: 0.05-0.10 s at 64 image tokens, 0.53 s at ~1024, 4.2 s at 4096, 49.1 s at 16,384 — hence the default cap of 4096 tokens per image (`VLLM_MLX_VISION_MAX_IMAGE_TOKENS`). Image prefill is chunked like text (a decoding stream's longest gap is the same for an image request as for a text request of equal length).

- **mlx 0.32.4 → 0.32.5 + mlx-vlm 0.7.12 → 0.8.1 (fork issue #145): speed-neutral.** Same-session prod vs candidate: GLM-4.6V 79.3 → 79.4, Qwen3-VL-30B 57.8 → 57.7 (#168 still binds), 14B 37.8 → 37.7, 35B-A3B 100.5 → 100.3, 27B-8bit 21.8 → 22.8 tok/s (different text, so drafter acceptance differs). T=0 unchanged on the vision routes and the 14B classifier set; long free text / reasoning shifted on the 35B and 27B. The #119 re-measurements (batching ceiling, decode-only command-buffer limits, fp16 vs bf16) are now unblocked and NOT yet run.
- **Capacity note:** two 35B-A3B processes no longer fit together on this box (a spare beside the resident one grew swap by 2.6 GB); 35B spare-port work needs the resident one held out.

### 2026-12-01/02 — Inkling 2's bundled DSpark drafter (#185, fork issue #152 item d)

`mtp.safetensors` in `thinkingmachines/Inkling-2-Mini` is a dflash-kind block drafter (`inkling2_dspark`: 3 layers, block 8, fed by target layers 5/23/41/48), not an MTP head. Ported to the batched MLLM path as `--mllm-draft-kind dflash` (#185).

- **In-process A/B** (`scripts/fork/ab_inkling_dspark.py`, mlx-vlm `stream_generate`, T=0, thinking off, 384 tok, n=2): code 1.22x, refactor 1.32x, JSON 1.36x, prose **0.86x**. 3.37 accepted tokens/round.
- **Drafter context probe** (`scripts/fork/probe_inkling_dspark_context.py`): the last 64 positions of target features = the full prompt (code 1.44x, JSON 1.38x, 4.9K-token refactor 1.43-1.47x). Only the last position: 1.23-1.43x. So prefill is not captured.
- **T=0 is not byte-identical**: every first divergence is a near-tie in plain decoding (top-2 logit gap 0.007-0.069), flipped by the 8-token verify forward's rounding. Numeric, not a bug.
- **Real server** (`scripts/fork/e2e_mllm_dspark.py`, Studio frozen, same requests plain vs drafted; per-request tok/s from the server log, short prompts):

| request | plain | DSpark | ratio |
|---|---|---|---|
| code (stream, 400 tok, mostly reasoning) | 21.5 | 23.9 | 1.11x |
| JSON (stream, 400 tok) | 21.4 | 26.5 | 1.24x |
| prose (stream, 400 tok) | 21.5 | 17.8 | **0.83x** |
| JSON non-stream, to completion | 21.5 | 41.7 | **1.94x** |
| sampled code, T=0.7 | 21.5 | 21.1 | 0.98x |
| tool call | 19.4 | 22.6 | 1.16x |
| 2 concurrent (per request) | 11.7 / 14.1 | 20.4 / 19.7 | 1.74x / 1.40x |

  Drafter stats over the run: 1408 rounds, 3.79 tokens/round, 35 % acceptance, 0 errors.
- **Verdict:** a real lever for structured output and agent turns, a loss on free prose. Not enabled on the route yet. Open: an acceptance-gated per-row switch-off, so prose stops paying for rejected blocks; and a real opencode session.
