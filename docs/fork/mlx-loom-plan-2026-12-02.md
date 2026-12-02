# mlx-loom — from patch stack to standalone engine (plan, 2026-12-02)

**Decision (Tim, 2026-12-02):** this repository stops being a patch stack on
`waybarrios/vllm-mlx` and becomes its own project, **mlx-loom**: one
continuous-batching engine for Apple Silicon, Apache-2.0, published openly.
A loom weaves many threads into one cloth; the engine weaves many requests
into one GPU stream.

This file is the plan we execute against. Keep the **status table** current;
everything below it is the reasoning and the detail of each phase.

## Status

| Phase | What | State |
|---|---|---|
| 0 | Land in-flight work, tag the last patch-stack state | not started |
| 1 | Identity: detach, rename, metadata, NOTICE, conventions | not started |
| 2 | One engine: BatchedEngine only, SimpleEngine deleted | not started |
| 3 | Feature cuts (decision per feature) | not started |
| 4 | Own the structure: package rename, module split, formatting | not started |
| 5 | Publish: outsider README, v0.1.0 | not started |

## Why (and what we are not doing)

- **Not a rewrite, not Rust.** Decode time on this box is inside MLX's Metal
  kernels (see `speed-lever-ledger-2026-09.md`); the host loop measured ~0%
  overhead apart from DRY (3.7%). A Rust engine would be no faster and would
  lose every model architecture that mlx-lm / mlx-vlm give us for free.
- **Rebasing costs more than it returns.** Upstream changes merged silently
  on top of our patches at least three times (#774 into #83, #761 against
  #115, the duplicate key against #64); a `-X theirs` rebase left undefined
  names and dead code. Upstream produced a handful of commits since our last
  base (`93d58b1f`), most of which we rejected or already had.
- **Measured 2026-12-02 on `origin/main` (`2c378f4b`):** 29% of the lines in
  `vllm_mlx/` are ours (29.2K vs 71.4K inherited). The inherited 71% is
  mostly code we have already modified or will delete in phase 2.

## Standing rules (apply from phase 1 on)

- **License:** Apache-2.0, unchanged. Upstream-derived files keep their
  headers; NOTICE states the lineage (derived from `waybarrios/vllm-mlx` at
  `93d58b1f`, itself inspired by vLLM) and that files were modified.
- **No more rebases, no upstreaming.** `upstream` stays as a fetch-only
  remote (`git remote set-url --push upstream DISABLED`). A wanted upstream
  fix comes in with `git cherry-pick -x`.
- **Borrowing from other engines** is allowed where the license permits —
  verified 2026-12-02: oMLX, vLLM, SGLang, LMCache = Apache-2.0; mlx, mlx-lm,
  mlx-vlm, llama.cpp, llguidance = MIT. Keep the source's copyright header on
  copied code and list it in `THIRD_PARTY_LICENSES`. Check per-folder
  licenses in vendored trees. Do **not** copy mlx-vlm's `d1_lfm3_vl` (LFM
  Open License) or `nemotron_parse_v3_5` (OpenMDW), or oMLX's Wikipedia
  calibration text (CC BY-SA) — depend on the package instead.
- **The gates do not change:** full suite green, `test_fork_invariants.py`
  green, changed-lines lint green, a real-server check on a spare port for
  every server-path change (with the whole-run watchdog), T=0 byte-identity
  where a change claims it.
- **Each phase-2/3 step is one PR that is green on its own** and deployable
  on its own. No step mixes deletion with behaviour change.

## Phase 0 — land what is in flight

1. Merge (or close) the open wave-1 PRs #174–#180 and the wave-2 work. The
   deletions in phase 2 touch the same files; doing them first would
   conflict with every one. #174 already starts the dead-code work.
2. Deploy and smoke as usual.
3. Tag that commit `patch-stack-final`. It is the last state that is "a fork
   of vllm-mlx", and the reference point for any later archaeology.

## Phase 1 — identity (no behaviour change)

**1a. GitHub, done by Tim** (settings actions; can happen any time — open PRs
and issues inside the repo survive both):
- Detach: Settings → Danger Zone → *Leave fork network* (GitHub Support if
  the option is not offered).
- Rename: `gh repo rename mlx-loom --repo TimotejLabsky/vllm-mlx`. GitHub
  redirects the old URL, so the Studio's `pip install git+…/vllm-mlx.git`
  keeps working until the infra PR lands.

**1b. One repo PR:**
- `pyproject.toml`: `name = "mlx-loom"`, version restarts at `0.1.0`,
  description, authors, URLs → the new repo. Add the `mlx-loom` console
  script; keep `vllm-mlx` as an alias.
- `release.yml` currently publishes to upstream's PyPI project `vllm-mlx`
  — disable the publish job (re-pointed in phase 5 if we publish).
  Drop `auto-approve-fork-ci.yml` if it only served the fork relationship.
- `NOTICE` rewritten per the rule above; add `THIRD_PARTY_LICENSES`.
- `README.md`: our section becomes the README; upstream's text below the
  `---` goes (full outsider rewrite is phase 5).
- `CLAUDE.md`: conventions rewritten — no `patch:` stack, no rebase rules;
  normal branches + PRs, conventional prefixes. `PATCHES.md` is frozen as
  the history of patches #1–#197 and renamed `docs/history/PATCHES.md`;
  new work goes in `CHANGELOG.md`. `docs/fork/` keeps its path for now.
- Local: `git remote set-url origin …/mlx-loom.git`, disable upstream push.

**1c. One infra PR** (`personal-infratructure`): install URL, the
`ai-stack-audit` skill (its compare-against-waybarrios steps go), the
deployed-state table wording, doc links. **No route changes**: routes run
`python -m vllm_mlx.cli` and the venv path stays `/Users/ai/vllm-mlx-env`.

The Python package name `vllm_mlx`, the `VLLM_MLX_*` environment variables
(91, 37 of them set in the llama-swap config) and the `vllm_mlx_*` metric
names (66, behind 8 alerts and the exporter) do **not** change in phase 1.

## Phase 2 — one engine

Inventory taken 2026-12-02 from `origin/main` by import graph + call sites.
About 11.5K source lines and 7–9K test lines go.

| Step | Change | Size | Note |
|---|---|---|---|
| 2.0 | **Blocker.** The `Qwen3-Embedding-4B` route runs `serve` without `--continuous-batching`, so its placeholder LLM loads through SimpleEngine. Make the model argument optional when `--embedding-model` is given (drops the 1.8 GB placeholder too); fix the two fork scripts that start servers without batching | small | repo PR + infra PR, spare-port check |
| 2.1 | Remove dead entry points: Gradio apps, the vLLM platform plugin (`plugin`, `worker`, `model_runner`, `attention`, `vllm_platform`), `benchmark.py`, `api/harmony_tools.py`, `api/streaming.py`, their scripts and entry points | ~4K | unreachable from `serve` |
| 2.2 | Batching becomes the only mode: `--continuous-batching` is the default and stays accepted as a no-op; invariant test pins it | tiny | SimpleEngine now unreachable but still present |
| 2.3 | Delete SimpleEngine: `engine/simple.py`, `models/llm.py`, server / registry / CLI branches, `--prefix-trie-cache*`, simple-only env vars, `test_simple_engine*.py` and friends | ~4.4K src, ~5.8K tests | deploy + fleet smoke after this |
| 2.4 | Trim `system_kv.py`: remove `SystemKVManager` and `build_partial_restore_states`; keep the module (the batched cache imports 16 helpers from it); re-pin invariant #103 | ~790 | |
| 2.5 | Trim the non-batched multimodal path: `MLXMultimodalLM` generate/chat methods, `mllm_cache.py`, the `sparse_prefill` half of `specprefill.py`; update invariant #136 | ~2.5K | **port the media tests onto the batched path first** or image/video coverage is lost; deploy + vision sweep after |

Keep, because batched code uses them: `text_mtp.py`, `mllm_dspark.py`, the
drafter loaders, `patches/qwen3_*_mtp.py`, `lazy_realize`,
`chat_template_safety`, `grammar_guard`, `mlx_streams`,
`cache_state_compat`, `text_model_from_vlm`, `bench_serve.py`,
`embedding.py`.

## Phase 3 — feature cuts (one PR each, each needs a yes)

Reachable at runtime but used by no production route:

| Feature | Size | Proposed |
|---|---|---|
| CLI `bench`, `bench-detok`, `bench-kv-cache` | ~500 | cut (`bench_serve.py` stays) |
| Audio endpoints | ~900 | cut — voice runs in its own venvs |
| Rerank | ~670 | cut |
| Legacy `prefix_cache.py` + `paged_cache.py` | ~2.3K | cut after moving `BlockTable` out of `request.py`'s import |
| `--models-config` / lifecycle residency, `model_workflow.py` | ~700+ | cut — llama-swap owns lifecycle |
| MCP (`mcp/`, 3 endpoints) | ~2.6K | **check first** — PATCHES.md mentions an `mcp-search` proxy |
| Media SpecPrefill, `--enable-mtp` | — | decide with data, not by default |

## Phase 4 — own the structure

Only after phase 2 is deployed and quiet. Each item is its own PR.

1. **Package rename `vllm_mlx` → `mlx_loom`**, with a thin `vllm_mlx` shim
   for one deploy cycle; infra switches routes to `-m mlx_loom.cli`.
2. **Environment variables:** read `MLX_LOOM_*` first, fall back to
   `VLLM_MLX_*`; move the config over; remove the fallback one release later.
3. **Metric names:** rename the 66 `vllm_mlx_*` metrics together with the
   alert rules and exporter in one coordinated deploy (validate rules with
   promtool in the prometheus pod first). Lowest value, highest blast
   radius — last, or never.
4. **Split `server.py` (9.2K) and `scheduler.py` (4.3K)** along our own
   seams: routes, request shaping, admission, relief, streaming.
5. **One-time whole-repo format** (black + ruff) with
   `.git-blame-ignore-revs`. With no rebases there is no conflict surface to
   protect, so `black_changed_lines.py` can retire.

## Phase 5 — publish

- README for someone who has never seen the homelab: what mlx-loom is (a
  single-box, cache-first, continuous-batching server for hybrid and
  multimodal MLX models under agent load), what it is not, measured results
  with their method, quick start.
- `CONTRIBUTING.md`, issue templates, security policy; CI that runs for
  outside contributors.
- Triage the 30 open issues: close what phase 2–3 made moot.
- Tag `v0.1.0`. PyPI (`mlx-loom`, free as of 2026-12-02) is optional —
  re-point `release.yml` only if we decide to publish there.

## Open decisions

| Decision | Default if nobody objects |
|---|---|
| Version after rename | restart at `0.1.0` |
| Publish to PyPI | reserve the name with `0.1.0` in phase 5 |
| Phase 3 cuts | as proposed in the table; MCP only after the check |
| Metric rename (4.3) | skip unless it bothers us |
