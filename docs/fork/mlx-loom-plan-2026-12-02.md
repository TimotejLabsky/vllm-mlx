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
| 1 | New repository `mlx-loom`; old fork stays public, archived after cut-over | not started |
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

## Design principles — simple, and extendable where it will matter

- **One engine, period.** Only BatchedEngine remains. The server talks to it
  through the small `BaseEngine` interface (`engine/base.py`), which stays
  because it keeps the server and the engine apart — not because a second
  engine is planned.
- **Clustering extends BatchedEngine from underneath.** Splitting a model's
  layers across machines changes where a forward step runs, not how
  requests are scheduled, batched, admitted or cached. So it is a
  distributed *model* behind the same engine: the scheduler still calls
  "run one step". Two places must stay clean for that to be possible: the
  scheduler's step (no code reaching into model internals around it) and
  the cache stores (KV state is per layer, so each machine would hold the
  cache for its own layers).
- **Delete before abstracting.** No plugin system, registry or config layer
  is added "for later". Clustering gets built when an experiment asks for
  it (standing verdict: no speed win on this hardware; capacity is the open
  question).
- **Caching is layered and readable.** Four layers, one job each — keys and
  checkpoint policy (what is cached, under which key); RAM store (budget,
  eviction); SSD store (spill, reload, garbage collection); engine glue
  (the few calls the scheduler makes). See phase 4.
- **Fewer modes.** The default is what production runs. A flag exists only
  if a route sets it; a flag nothing sets goes in phase 3.
- **Configuration in one typed place** (the settings object started in
  #197), not environment reads scattered through the engine.
- **Small modules with one job.** Phase 4 splits the two giants
  (`server.py`, `scheduler.py`) along these lines.

## Standing rules (apply from phase 1 on)

- **License:** Apache-2.0, unchanged. Upstream-derived files keep their
  headers; NOTICE states the lineage (derived from `waybarrios/vllm-mlx` at
  `93d58b1f`, itself inspired by vLLM) and that files were modified.
- **No more rebases, no upstreaming.** In the new repo `upstream` is a
  fetch-only remote (`git remote set-url --push upstream DISABLED`). A wanted upstream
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

The new repository was started from `2c378f4b` (deployed `main`,
2026-12-02) without waiting for this, so phase 0 runs alongside phase 1:

1. Merge (or close) the open wave-1 PRs #174–#180 and the wave-2 work **in
   the old repo**, deploy and smoke as usual.
2. Tag the resulting commit `patch-stack-final` in the old repo — the last
   state that is "a fork of vllm-mlx".
3. In mlx-loom, `git fetch fork && git merge fork/main` brings that work
   across (an ordinary merge, not a rebase). **Phase 2 step 2.3 and later
   wait for this merge**: they delete files the wave-1 PRs edit. Steps
   2.0–2.2 and phase 1 do not collide with it.

## Phase 1 — a new repository (no behaviour change)

Revised 2026-12-02 (Tim): mlx-loom starts as a **new repository and a new
local directory**; `TimotejLabsky/vllm-mlx` stays public and stays a fork of
waybarrios. Nothing is detached, so no step in this plan is irreversible.

**1a. Create it** (from deployed `main`, `2c378f4b`):
- `gh repo create TimotejLabsky/mlx-loom --private` — a plain repository,
  not a fork. Private while phases 2–4 run; public at `v0.1.0` (phase 5).
- Push the **full history** of `main` so blame and every patch commit
  survive (upstream's `v0.x` tags are not carried over — versions restart
  at `0.1.0`). Fresh clone at `/Users/tim/develop/mlx-loom` with remotes
  `origin` (mlx-loom), `fork` (the old repo, for the phase-0 merge) and
  `upstream` (waybarrios, cherry-picks); the last two are fetch-only.
- Copy the Claude memory directory to the new project path
  (`~/.claude/projects/-Users-tim-develop-mlx-loom/memory/`).
- Branch protection and CI secrets set up on the new repo.
- Transfer only the issues that still matter after phase 2–3
  (`gh issue transfer`); pull requests cannot move — phase 0 lands them.

**1b. First PR in the new repo:**
- `pyproject.toml`: `name = "mlx-loom"`, version restarts at `0.1.0`,
  description, authors, URLs → the new repo. Add the `mlx-loom` console
  script; keep `vllm-mlx` as an alias.
- `release.yml` currently publishes to upstream's PyPI project `vllm-mlx`
  — disable the publish job (re-pointed in phase 5 if we publish).
  Drop `auto-approve-fork-ci.yml`.
- `NOTICE` rewritten per the rule above; add `THIRD_PARTY_LICENSES`.
- `README.md`: our section becomes the README; upstream's text below the
  `---` goes (full outsider rewrite is phase 5).
- `CLAUDE.md`: conventions rewritten — no `patch:` stack, no rebase rules;
  normal branches + PRs, conventional prefixes. `PATCHES.md` is frozen as
  the history of patches #1–#197 and moved to `docs/history/PATCHES.md`;
  new work goes in `CHANGELOG.md`. `docs/fork/` keeps its path for now.

**1c. Cut-over** (one infra PR in `personal-infratructure`): the Studio
installs from `…/mlx-loom.git`; the `ai-stack-audit` skill loses its
compare-against-waybarrios steps; deployed-state table and doc links
updated. **No route changes**: routes run `python -m vllm_mlx.cli` and the
venv path stays `/Users/ai/vllm-mlx-env`. Until this PR lands the Studio
keeps installing from the old repo, so the cut-over has a working fallback.

**1d. Old repo, after the cut-over is proven:** a "development moved to
mlx-loom" note at the top of its README, then archived (read-only,
reversible). It remains the public record of the patch-stack era and the
place to open a PR against waybarrios should we ever want to.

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
4. **One cache package.** Today: 14 cache modules, 14.2K lines, grown patch
   by patch (`batched_system_kv.py` 3.4K, `memory_cache.py` 2.3K,
   `ssd_cache.py` 1.6K, `system_kv.py` 1.5K, `system_kv_ssd.py` 1.3K, the
   legacy prefix/paged caches, the multimodal caches, helpers). Phases 2–3
   remove ~3.5K of it as dead code. The rest moves into `cache/` along the
   four layers above, behaviour-preserving, one layer per PR, each proven
   by the existing cache tests plus the real-server cache e2e scripts
   (warm hit, restart reload, eviction under budget). One document,
   `docs/caching.md`, replaces the per-patch design notes as the way in.
5. **Split `server.py` (9.2K) and `scheduler.py` (4.3K)** along our own
   seams: routes, request shaping, admission, relief, streaming.
6. **One-time whole-repo format** (black + ruff) with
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
| New repo visibility | private until `v0.1.0`, then public |
| Publish to PyPI | reserve the name with `0.1.0` in phase 5 |
| Phase 3 cuts | as proposed in the table; MCP only after the check |
| Metric rename (4.3) | skip unless it bothers us |
