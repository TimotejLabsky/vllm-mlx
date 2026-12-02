# Local patches in this fork

This fork carries its patches on top of [`waybarrios/vllm-mlx@5c895f96`](https://github.com/waybarrios/vllm-mlx/commit/5c895f96) (2026-11-28; previous pins: `3c228769` (2026-11-07), `3af7d7d6` (2026-10-26), `d4f90f43` (2026-10-20, `v0.6.0` + #807), `9a939f8b` (2026-10-11), `80e7fde` (2026-10-03), `37a16c7` (2026-09-24), `93b0b71` (2026-09-19), `ec8e493` (2026-09-15), `22efb47` (2026-08-27), `4b654c0` (2026-08-23), `5021350` (2026-08-15, one commit past `v0.4.1`), `b998776`, `d96458c`, `0dd1157` (`v0.4.0`), `a48c86c`, `caa8838`, `015e080`, `395b13c`, `9c83c84`). Each patch is a separate commit on `main` with the prefix `patch:`. They are listed here in apply order (bottom of git log → top).

> **2026-11-29 rebase note — rebased onto upstream `5c895f96` (2 commits past `3c228769`: `93d58b1f` = #861 Anthropic stream finish reasons/usage, `5c895f96` = #871 Gemma 4 sliding-window boundary checkpoints).** 333 fork commits replayed with `-X theirs`; one stop (`bcecc8bb` deletes `tests/test_mllm_boundary_checkpoint.py`, which #871 modified: kept deleted). Backup: `backup/pre-rebase-2026-11-29` = `8481fc10`. Repair = one `fix(rebase):` commit at the tip, three files.
> - **#861 taken; patch #152 RETIRED into it.** The `server.py` hunk merged to exactly the fork's #152 code (net diff 0). Upstream's `models/llm.py` (backend `finish_reason` on the last allowed token) and `models/mllm.py` (stop scan over a bounded tail; backend finish reason kept) land as is: both are SimpleEngine / non-batched MLLM paths, off every prod route. Upstream's parametrised tests replace the fork's #152 test; its new SimpleEngine stream test asserts only the prompt passed to `encode`, because the fork's `engine/simple.py` adds a BOS-aware `add_special_tokens`.
> - **#871 REJECTED, as #843 was on 2026-11-01.** It extends #843's MLLM conversation-boundary checkpoints (`_conversation_boundary`, `_publish_prompt_state`, `_think_suffixes`) to Gemma 4 rotating caches. No route runs it: the Gemma 4 routes were retired 2026-10-16, GLM-4.6V and Qwen3-VL-30B are neither hybrid nor sliding-window, and the 27B-8bit serves images through the TEXT scheduler (#181). `mllm_batch_generator.py` and `tests/test_mllm_continuous_batching.py` stay byte-identical to `8481fc10`; `-X theirs` had let #871's non-conflicting hunks land beside fork code, and the repair removes them. Revisit both together if a Gemma 4 or hybrid checkpoint ever serves images on the MLLM path.

> **2026-11-10 rebase note — rebased onto upstream `3c228769` (7 commits past `3af7d7d6`: #865 shared-contract typing cleanup, #728 media out of text-only prefix paths, #755 drafter batch capability, #726 image order in cache keys, #847/#870 test docs). Suite green at 5347 passed / 32 skipped / 30 deselected; ruff and changed-lines black clean.** 282 fork commits replayed with `-X theirs`; the only stops were 2 modify/delete files (`patches/glm4v_moe_mllm.py`, `tests/test_mllm_boundary_checkpoint.py`, both kept deleted). Backup: `backup/pre-rebase-2026-11-10` (= `5092ab53`, includes #155–#157).
> - **`-X theirs` is not safe on its own here, and the repair is one `fix(rebase):` commit at the tip.** A fork-wins *hunk* still lets upstream's non-conflicting hunks of the same change land next to it. #865 typed code the fork had replaced, so the result had 16 undefined names (F821: the #755 import, `BlockCacheData`, `_mlx_generate`, `ToolParserTokenizer`, `local_model_path`, `cast`/`Any`). Worse, #843 boundary-checkpoint fragments (`_PartialPrefill`, a `prefix_cache` snapshot block) came back into `mllm_batch_generator.py`, which the 11-01 rebase had rejected. Conflicted test files also silently lost upstream's new tests, which showed only as unused imports. Next time: run `ruff --select F821,F401` and the per-file net-vs-window audit before trusting an `-X` rebase.
> - **Fork file whole (net change 0):** `scheduler.py` (keeps #131/#105/#106 admission; upstream's side had `waiting.popleft()`), `mllm_batch_generator.py` (no #843; #728 = fork #55/#157, #726 = #136), `engine/simple.py`, `tool_parsers/harmony_tool_parser.py` (#146/#156). Also `server.py`, which keeps #90 `configure_root_logging` and the #76 Responses effort; it gains only upstream's `reasoning_content=` constructor keyword at 4 sites, the same field via its alias.
> - **3-way merged (fork semantics + upstream typing):** `prefix_cache.py`, `memory_cache.py` (both sides bumped `_CACHE_PERSIST_VERSION` to 5, same meaning, so prod's v5 saves stay valid), `text_model_from_vlm.py` (fork `_resolve_model_path` under upstream's `local_model_path` name), `constrained/thinking_processor.py` (Qwen3.8 `_prompt_len` walk kept), `utils/tokenizer.py`. `engine/batched.py` takes #755 (the MLLM drafter stats now report the declared capability).
> - **Upstream tests dropped (each pins an implementation the fork rejects):** `TestSchedulerStatsContract` (exact upstream `get_stats` dict; the fork adds queue/recovery/hybrid keys), `TestResponseFormatBoundaryContract` (upstream server's prepared-request classes), 3 `test_text_model_dispatch` path/flatten white-box tests, 3 `GenerationOutput` exact-field-tuple tests (the fork adds `raw_text`/`cached_tokens`), SimpleEngine #755 (the fork's SimpleEngine has no MLLM drafter stats), the plain-`BatchKVCache` first-output fast path (#865, not taken: it only runs when `memory_aware_cache` is set, and `hybrid_kv` replaces that on every text route), and 2 `TestBlockLayerStorageContract` tests written against mlx-lm 0.31.3's cache API (`BatchKVCache.meta_state`; prod is 0.32.2). Upstream's engine-core import fixture replaces the fork's leak fix (same fix). `test_rebase_no_shadowed_definitions_after_auto_merge` now accepts the implementation after `@overload` stubs (still mutation-checked).
> - **Real-server check (Studio prod venv, spare port, `route_under_test.py` = exact gpt-oss route cmd + env):** new `scripts/fork/e2e_harmony_tools.py` 5/5 on the rebased tree (chat non-stream/stream, `/v1/responses` non-stream/stream, a second tool turn with the first call in history). The same script against the installed prod code (`c4decdf4`): 4/5, non-stream `/v1/responses` returned no `function_call`, so **#155 was live**. `live_route_smoke.py` on the rebased tree: 7/7, 0 log errors. #156's recipient-first form did not appear in either run.

> **2026-11-01 rebase note — rebased onto upstream `3af7d7d6` (8 commits past `d4f90f43`: #855, #832, #842, #817, #843, #856, #820, #857).** 272 fork commits replayed, 7 stops needing resolution beyond the wholesale files: `scheduler.py` (imports ×4, `_do_insert`), `server.py` (#855 vs #112), `ci.yml` ×2. Backup: `backup/pre-rebase-2026-11-01`. Net change vs the backup equals upstream's window diff in 16 of 21 files; the other 5 are accounted for below.
> - **Rejected, tests dropped:** #843 (hybrid MLLM conversation-boundary checkpoints; no hybrid vision route, `mllm_batch_generator.py` stays byte-identical to the backup) and #832 (`engine/simple.py` wholesale; no chat route runs SimpleEngine). Revisit #843 if a hybrid checkpoint ever serves images.
> - **#842 = #148:** net diff of `memory_cache.py` empty, the upstream code is the same; only the test files differ.
> - **#857 taken, with a behaviour change every cache hit sees:** it passes `all_tokens`, so logits processors now get the cached history, as they already did on a cold request. Checked: mlx-lm keeps it in a `TokenBuffer` (no per-step rebuild), DRY is window-bounded and takes its generation start from the first call, and the thinking and grammar processors learn the prompt end the same way. Recurrent and hybrid layers keep cold prefill. `test_identical_plain_kv_prompt_never_replays_a_supersequence` now pins the one-token replay and keeps its oracle check.
> - **#855 vs #112:** both conditions kept in `stream_chat_completion`.
> - **#820:** taken; `batch_compat.py` targets mlx-lm 0.31.3, inert on 0.32.2. **#856, #817:** taken as-is.

> **2026-10-21 rebase note — rebased onto upstream `d4f90f43` (18 commits / 6 PRs past `9a939f8b`: #796/#761 MLLM batch `prompt_tokens`, #841 MLLM memory release on unload, #830 SimpleEngine MLLM text tokenizer, #807 Omni video audio extraction, #849 `v0.6.0`); suite green at 4867 passed / 31 skipped / 30 deselected, changed-lines black clean.** 265 fork commits replayed, 2 conflict stops, both in `mllm_scheduler.py` (the only file `git merge-tree` named). Backup: `backup/pre-rebase-2026-10-21` (= `3c9acdd5`). Net change vs the backup equals upstream's window diff in 11 of 14 files; `mllm_batch_generator.py` has none (upstream's whole delta there rejected), and the other 3 differ exactly by the resolutions below.
> - **#761 vs #115 — upstream's version REJECTED, and it auto-merged SILENTLY.** `MLLMBatchResponse.prompt_tokens` landed a few lines above #115's own (a dataclass keeps one field, so nothing failed), plus a second correction block in `_process_batch_responses` and stamping at 4 of the generator's 12 response sites. #115's single `_stamp_prompt_tokens` hook in `next()` covers every site and also carries #119's `cached_tokens`, so the fork keeps it (this reverses #115's old "take theirs" plan). All of #761's code removed in #115's replay; its 3 tests kept, adapted: the end-to-end test calls the stamping hook after `_next`, and the tokenizer-failure test expects the fork's WARNING (#80 ceiling) and gets the admission-rail attributes on its `__new__` stub. Pinned by `test_115_no_duplicate_class_fields_after_auto_merge` (AST scan of class bodies, mutation-checked on the as-rebased tree; allowlists `GenerationOutput.mtp_drafts`/`mtp_accepted`, which upstream itself duplicates).
> - **#841 vs #98:** `MLLMScheduler.stop()` keeps #98's `_repstop.clear()` and takes upstream's non-pinning `asyncio.wait([task])`. #841's `BatchedEngine.stop()` `gc.collect()` → `mx.clear_cache()` merged cleanly. It matters only to in-process unloads; llama-swap kills the process.
> - **#80 vs #761's debug-log hunk:** the fork's WARNING + prompt ceiling kept in `add_request`.
> - **No Studio real-server check run:** no fleet route's behaviour changes (vision usage is byte-identical to #115, #830 is SimpleEngine-MLLM only, #807 is Omni only). Run the vision route smoke at the next deploy.

> **2026-10-14 rebase note — rebased onto upstream `9a939f8b` (37 commits / 13 PRs past `80e7fde`: #780 config.json MLLM routing + model identity vs load path, #836 stream each tool call once, #825 `finish_reason="error"` → 500 / SSE error, #837 template-opened `<think>` probe, #808/#814 qwen parameter whitespace, #822/#816/#678 prefix-cache rotating-layer hardening, #747 disk-cache provenance, #818 `MLX_BUFFER_CACHE_LIMIT` suffixes, #797, #798, #819, #821, #720); suite green at 4715 passed / 31 skipped / 30 deselected, ruff clean.** 245 fork commits replayed, 10 conflict stops in the 13 files `git merge-tree` named. Backup: `backup/pre-rebase-2026-10-14` (on origin, = `860f496`).
> - **#780 vs #30 — the fleet-wide landmine, resolved and pinned.** Upstream now routes from the resolved snapshot's `config.json`, so every checkpoint with a `vision_config` (all Qwen3.5/3.6/3.8 text routes) arrives with `force_mllm=True`. Kept `(force_mllm or is_mllm_model(self._model_path)) and not force_text_only` in both engines; `--text-only` also skips the config probe in `cli.py` (an unreadable config can no longer fail a text route; log says `source=--text-only`). New invariant `test_30_text_only_wins_over_config_json_vlm_route` (mutation-checked on the engine gate). Real server: 9B exact route logs `Model route: LLM (source=--text-only)`, SSD dir name byte-identical to the live store (`_model_slug` already reduces snapshot paths, so no spill is orphaned).
> - **`engine/simple.py` wholesale fork (#541/#579 precedent), then restored in a `restore:` commit:** #780 `model_path` (loaders + `build_text_model` read the snapshot; name heuristics, the SSD store name and the EOS wrap keep `model_name`), and #837 `_apply_chat_template` — built on the fork's own renderer, factored out as `_render_chat_prompt`, so #76's effort normalization applies to the probe too; `_initialize_text_model` extracted from `start()` (upstream's shape).
> - **`text_model_from_vlm.py`: upstream's opt-in allowlist REJECTED.** It would have stopped text extraction for gemma-4, Devstral (ministral3) and Qwen3-VL-30B (qwen3_vl_moe), all of which resolve to their correct mlx-lm class today (checked against every VLM checkpoint on the Studio) — their text requests would have lost system-KV. The families upstream proved unsafe (dense `qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`) join the denylist as exact types (a `qwen3_vl` prefix would also catch our working `qwen3_vl_moe`).
> - **#825 vs #91/#104:** both helper sets kept (upstream's `GenerationError` is an extra net; #104's `GenerationAborted` → 503 + `Retry-After` still fires first). Upstream moved `[DONE]` from `finally` to the success path; every OpenAI streaming path now ends with exactly one `[DONE]` (the completions abort path lost it in the first resolution — `test_104_completion_stream_abort_is_a_503_shaped_frame` caught it). Real server `e2e_recovery_signalling`: 7/7.
> - **#836 vs #110:** fork's `_stream_new_tool_calls` kept at all six call sites (covers more parsers); upstream's `_new_streaming_tool_calls` stays defined, unused. #808 is qwen-only; our #141 covers hermes/auto/nemotron.
> - **Behaviour change to know:** a checkpoint with `vision_config` served WITHOUT `--text-only` now loads the MLLM engine (it used to fall to the LLM path when its name matched no pattern). Every text route passes `--text-only`; `e2e_recovery_signalling.py` didn't and now honours `E2E_SERVE_ARGS`.
> - **Upstream tests adapted to fork guards (stubs fixed, not guards):** fakes gained `parameters`/`make_cache`/`__call__` (the fork's coverage + warmup-forward fail-closed checks), a `model_id` kwarg and `_model_path` on `__new__` engines; upstream's provenance round-trip built its second cache under a fake `mlx_lm` (runtime-version hash input differed — environment-dependent, fails on pure upstream here too).
> - **Real-server verification (Studio prod venv, spare ports, `scripts/fork/route_under_test.py` = exact route cmd + env):** 9B text route smoke 7/7; e2e spill_ladder 9/9, lazy_restore 7/7, ssd_prefer 6/6, reconcile_generated 9/9, recovery_signalling 7/7, short_system_share 6/6, divergence_log 4/4; GLM-4.6V-Flash exact route (batched MLLM) image/stream/text 4/4; SimpleEngine MLLM text extraction (Qwen3.5-4B) identical to pre-rebase `main` (its two FAILs — no reasoning parser on that config, no `cached_tokens` on SimpleEngine-MLLM — reproduce on `main`); embedding route exact args 2/2.

> **2026-10-04 rebase note — rebased onto upstream `80e7fde` (50 commits past `37a16c7`: #744 hybrid prefix-cache ownership + exact replay, #701 VLM SpecPrefill, #610/#815 thinking-off reasoning latch, #742 schema-aware tool arguments, #776 Anthropic images, #757/#777 MTP counters, #707 owner-thread cleanup, #803 MLLM top_p, #782 metrics, #752/#724 MLLM drafters, e2821ce mlx-lm cap); suite green at 4402 passed / 31 skipped / 30 deselected, ruff + changed-lines black clean.** 203 fork commits replayed, 22 conflict stops — `git merge-tree` had named 15 files. Backup: `backup/pre-rebase-2026-10-04`. Net change vs the backup equals upstream's window diff in 43 of 69 touched files; the other 26 differ exactly by the resolutions below (audited line-by-line: every "upstream-only" line is either already in the fork via #47/#116 or a listed resolution).
> - **Retired onto upstream (code taken, fork tests kept where they still pin something):** **#27** → #610/#815's explicit-marker latch on chat completions (stream + non-stream). Upstream's own tests proved #27's always-run ate content around a lone gemma `<channel|>` and its fold surfaced thoughts the request had disabled; the latch also covers #27's original Qwen case (markerless output never reaches the parser). One #27 guarantee was kept as a fork delta (a non-stream thinking-off reply whose parse left no content folded the reasoning back); **#124 (2026-10-05) removed it** — it only ever surfaced disabled thoughts and disagreed with streaming. **#47** → its three hunks are #610 verbatim; its duplicate test copies were deleted (they *shadowed* upstream's), the Responses-path test is kept. **#57** → #744 derives per-request mRoPE `rope_deltas`/`position_ids` and passes them as kwargs on every prefill/decode forward (mlx-vlm 0.7.x applies the kwarg over the shared `_rope_deltas`), covering all three #57 vectors; `test_mllm_rope_deltas.py` dropped. **The #58 real-model suite is the proof and must run on the Studio before deploy.** **#92/#94** → #742's `_coerce_tool_arguments` (both directions, unions, scalars); all 42 fork tests pass on it (kept as `test_tool_argument_coercion_fork92.py` + `test_tool_scalar_coercion.py`) after porting one rule (`"4.0"` → `4` for an `integer` field). Note: the string direction now emits compact JSON (was `indent=2`). **#116** → collapsed into #776 (only its comment + tests remain).
> - **Merged, fork semantics kept:** **#56** — `_prefix_cache_lookup` kept (fork tests call it) but now returns `(kv, remaining, last_logits)` with #744's `is_text_only` gate + exact-aux replay; the fork's `has_media`/placeholder/empty-rotating guards stay. **#67** — the HF-cache resolution of `generation_config.json` moved into upstream's new shared `collect_eos_token_ids`, so every caller gets it. **#60/#61/#62/#64/#66/#82/#89/#112/#115** (+ #32 batched stop strings vs #757) — additive collisions with #701's `specprefill_outcome`/config plumbing and #757's MTP counters; both sides kept.
> - **Rejected:** e2821ce's `mlx-lm<0.32.0` cap (production runs 0.32.x at the pin; #81 handles both cache-state shapes) — upstream's range test adapted. `engine/simple.py` wholesale per policy, then restored: #803 `top_p` on both MLLM chat paths, and prompt tokenization whenever no other branch tokenized (`usage.prompt_tokens` was 0 off the system-KV path). Upstream's text-route EOS wrap is already the fork's `wrap_tokenizer_with_eos`; its drafter-deferred route does not exist in the fork's `simple.py`.
> - **Silent-merge class, new:** both copies of cherry-picked-then-merged tests auto-merged side by side, and the later `def`/`class` silently shadowed upstream's (`TestAnthropicImageClientErrors`, #47's gemma tests). Pinned for the whole package + suite: `test_rebase_no_shadowed_definitions_after_auto_merge` (mutation-checked; allowlists one pre-existing upstream duplicate, `_get_engine_tokenizer`).
> - **Test-fake drift fixed:** upstream's `test_engine_core_request_owner.py` leaked a fake-registry `engine_core` module into later tests when the real one was not yet imported (fixture now registers the slot with monkeypatch); fork fakes gained `drain_mtp_uid_deltas`, `specprefill_outcome`, `get_specprefill_stats`, `is_text_only`, the #60/#68 generator attributes, and the #97 qwen4_exp hook.

> **2026-09-25 rebase note — rebased onto upstream `37a16c7` (5 commits past `93b0b71`: only #749, MLLM `steps_executed`); suite green at 4091 passed / 31 skipped / 30 deselected, ruff + changed-lines black clean.** 199 fork commits replayed, 0 conflict stops, **but one SILENT auto-merge:** #749's `"steps_executed"` landed next to #64's own in `MLLMScheduler.get_stats()` and in the engine promote tuple (duplicate dict key, the fork's silently won). #64 now defers to upstream's counter (squashed into the patch). Pinned by `test_64_no_duplicate_literal_keys_after_auto_merge` (AST scan, whole package). Upstream's new test fake gained the fork's `maybe_relieve_pressure()` hook. Backup: `backup/pre-rebase-2026-09-25`.

> **2026-09-23 rebase note — rebased onto upstream `93b0b71` (10 commits past `ec8e493`, includes `v0.5.0` `b064502`); suite green at 3951 passed / 31 skipped / 30 deselected, ruff clean.** 190 fork commits replayed, 0 dropped, 4 conflict stops (`mllm_scheduler.py`, `mllm_batch_generator.py`, `tests/test_normalize_messages.py`, `ci.yml`) — exactly the files `git merge-tree` named. Backup: `backup/pre-rebase-2026-09-23`. Net change vs `backup/…` equals upstream's window diff in 31 of 39 files; the other 8 differ exactly by the resolutions below.
> - **Upstream #774 collides with patch #83 — and the dangerous half AUTO-MERGED.** `_normalize_messages` in `server.py` merged without a conflict marker into upstream's condition *plus* #83's structural carry; upstream's `not prev.get("tool_calls") and not msg.get("tool_calls")` would have silently disabled #83 (only the test file stopped). Resolved in #83's replay: #774's role allowlist kept (it is the #109 fix), the tool_calls guard dropped, and upstream's `test_assistant_tool_calls_are_not_merged_into_text` dropped with it (asserts the opposite of #83). Pinned by `test_83_109_…` in `tests/test_fork_invariants.py`.
> - **#772 `reasoning_effort` forwarding vs patch #76 — fork semantics kept.** Upstream forwards the raw value (incl. `"none"`) via `_resolve_chat_template_kwargs(request_reasoning_effort=…)`; the call-site argument is dropped (the helper keeps the parameter), so #76's block stays the only writer. Upstream's precedence test (server default < effort < explicit kwargs) passes unchanged in order; it now also expects #76's fallback key. #771's `Message.reasoning_content` and #772's `ChatCompletionRequest.reasoning_effort` duplicated fork fields (later definitions shadowed them) and were removed.
> - **Patch #54 code RETIRED into upstream #779 (`d23d65b`)** — the same `batch_generator.vision_cache` fix; upstream's version taken, the fork's 5 regression tests kept and green against it.
> - **#694 (`e81dbb4`) fail invalid media atomically:** its `try/except`-removal met #58's `default_video_fps`/`max_video_frames` wiring (both kept). Its inline-preprocess error path is live, but its test drove it with audio requests, which the fork never inlines (`be3f08f` skips `has_media`; media gets its own prefill, where `_process_prompts` already fails each request atomically) — the test is driven by failing text requests instead, and the inline error response carries #104's `error_kind`.
> - **`ci.yml`:** the stop was resolved to the fork file wholesale, which dropped upstream's new unit-test entries, the streaming text-with-tool-calls job and `scripts/client_acceptance/` in ruff; the `restore:` commit rebuilds it as upstream's file + the fork's changed-lines black step only.
> - **#690 (`2461fc4`) text alongside tool calls** auto-merged at both fork OpenAI streaming sites and the Responses/Anthropic paths, verbatim; the `leading` chunk bypasses nothing the fork adds (the only later hook, `_record_structured_stream_content`, is response_format-only). **#646/`8eae22e`** Anthropic mid-conversation system messages now fold into the leading system — a template crash before; it changes the system prefix on those turns (system-KV miss), which beats a 500.
> - **Net-new upstream, inert or additive here:** `b064502` v0.5.0 (SimpleEngine completes the prefix store before aborting the producer — the fork's second `abort_event.set()` site is SpecPrefill, left as upstream left it, since there `finished` includes stop-string hits); `93b0b71` qwen_tool_parser final-delta emits only newly completed calls (hermes routes unaffected); `700189b` (#789) dead-helper removal (no fork users); client-acceptance harness + CI workflow.

> **2026-09-15 rebase note — rebased onto upstream `ec8e493` (11 commits past `22efb47`); suite green at 3601 passed / 31 skipped / 30 deselected, ruff clean.** 172 fork commits replayed, 0 dropped, 4 conflict stops. Backup: `backup/pre-rebase-2026-09-15` (on origin).
> - **Conflict surface measured before rebasing** (`git merge-tree --write-tree --name-only main upstream/main`) and it named the four stop files exactly: `text_model_from_vlm.py`, `cli.py`, `tests/test_server.py`, `tests/test_batched_engine_mllm_config.py`. Both test files were append-vs-append at EOF (both sides kept).
> - **Verified hunk-by-hunk, not by seam counts:** the rebase's net change (`backup/pre-rebase-2026-09-15` → tip, before the `restore:` commit) matches upstream's window diff (`22efb47` → `ec8e493`) hunk-for-hunk in 34 of 38 touched files, and the other four differ exactly by the resolutions below. So every fork line outside upstream's hunks is byte-unchanged, and every upstream line arrived verbatim — including the large auto-merges into `server.py`, `scheduler.py`, `ssd_cache.py` and `output_collector.py`.
> - **Patch #95 (`prefill-step-size-threading`) PARTIALLY RETIRED — upstream #729 (`d80db21`) merged the same fix.** Upstream threads `prefill_step_size` into `serve_command`'s `SchedulerConfig` (plus the registry clone and positive-int validation); the serve-site conflict was only our comment, resolved to upstream. The `bench_command` site remains fork-only, and our serve-path regression test stays alongside upstream's.
> - **Upstream #741 (`761abfe`, `qwen4_exp` stays on the mlx-vlm text path) — lost in the replay, re-applied in the `restore:` commit.** `e9108e8` rewrote the dispatch region, so every stop in `text_model_from_vlm.py` was resolved to the fork commit's own version (exact, because #741 is the only upstream delta in that file in this window), and the guard was re-added on top of the fork's candidate chain. Redundant today — `_import_text_model_classes` already raises for `qwen4_exp` since mlx-lm has no such module — but **load-bearing for #97**: the day mlx-lm ships a `qwen4_exp` module, the fork would build an mlx-lm TextModel with a resident ~29 GB PLE table instead of the vendored SSD-backed one. Upstream's two dispatch tests caught the omission.
> - **Upstream #740 (`d843a76`) carries four fixes; two needed fork adjustments:**
>   - *Implicit `<think>` streaming.* `_prepare_streaming_reasoning_parser` now probes the chat template and calls `reset_state(implicit_mode=...)`. **The fork's #27/#47 latch sites (Responses and Anthropic streaming) build their parser directly and would silently have missed it** — now wired, gated on thinking ON exactly like upstream (which never builds a parser with thinking off), so the #27 latch still treats untagged text as content. **Fleet impact: `GLM-4.7-Flash-4bit` changes behaviour** — its template ends the generation prompt in `<think>` (checked against the HF template), so streamed chain-of-thought now lands in `reasoning_content` / thinking blocks instead of being glued to the answer, on all three streaming APIs. `GLM-4.6V-Flash` is unaffected (its template opens no `<think>`), and only the glm4 parser reads the flag. One test stub was updated to the new `reset_state` signature (the stub was fixed, not the call). Three new tests; the two thinking-on ones fail with the probe disabled (mutation-checked).
>   - *`SSDIndex._SCHEMA_VERSION` 1 → 2 (CacheList serializer).* A version mismatch drops every row. **`system_kv_ssd.py` reuses `SSDIndex`**, so the first start after deploy would have purged every route's system-KV spills (and reconcile would then delete the data dirs as orphans) even though our MLX-native entry format did not change. Pinned via `_SystemKVIndex` (`_SCHEMA_VERSION = 1`); the test seeds a version-1 index as the deployed build leaves it and fails with the pin removed (mutation-checked). Upstream's own `SSDCacheTier` still migrates — no fleet route sets `--ssd-cache-dir`, so nothing else is purged.
>   - *`--stream-interval > 1` token loss* (collector `notify=False` gating) — inert here: no route sets `--stream-interval`. It merged next to the fork's `_merge_outputs` fields (#82 `cached_tokens`, #89 `grammar_unterminated`, `error_kind`), all intact.
>   - *bf16 `ValueError` upcast, unmaterialized-KVCache guard, CacheList spill* — BatchedEngine `ssd_cache.py` tier only; taken as-is.
> - **Net-new upstream, inert or additive here:** `d7632b0` (#713) MLLM prefix-cache percent + registry memory budgets; `37c43ab` (#739) registry-mode `/metrics` (no registry routes); `f2d3ad3` (#737) MTP install guard (MTP off fleet-wide); `ec8e493` (#767) the Anthropic adapter now uses the shared line-anchored billing-header stripper (a real fix — the old unanchored regex could delete user text mid-sentence); `acb37a5` (#751) dead-helper removal (unused in the fork too); `fe108f1` / `23fdc45` test hygiene (deselection count unchanged at 30); `a9204ad` CI auto-approve workflow.

> **2026-08-27 rebase note — rebased onto upstream `22efb47` (5 commits past `4b654c0`); suite green at 3315 passed / 31 skipped / 30 deselected, ruff clean.** 137 fork commits replayed, 6 conflict stops, all in three files. Backup: `backup/pre-rebase-2026-08-27`.
> - **Upstream #677 collides with patch #27 head-on — fork semantics kept.** `0d93f84` adds `not _thinking_disabled(request, kwargs)` to the chat-completions streaming gate, which is *precisely* the skip #27 exists to prevent: with thinking off, gemma-4 still emits `<|channel>thought` and the parser must run to strip it, or raw markers leak into `content` (the HA "model not returning a valid response" break). The clause is deliberately dropped in both places it appears. Upstream's `or output_finished` **is** kept — #677 withholds a trailing partial tag and flushes it from `finalize_stream()` on the final output, which carries no new text — as is its `_extract_streaming_reasoning_delta` helper.
> - **The Responses-path latch had to be rewired, not just re-applied.** Upstream computes `use_reasoning = parser and not thinking_off` once per output and gates on it; the fork's marker latch can engage the parser *mid-stream*, so `use_reasoning` is now derived from the latch (`not thinking_off or disabled_reasoning_latched`) and re-armed when the latch trips. Deriving it upstream's way would have silently disabled the latch — a clean-looking merge that defeats the patch.
> - **#677 is a real win independent of the collision:** the old streaming parser scanned the whole accumulated output per delta (quadratic; upstream measured 1023x cost at 50x tokens). Fork-owned `reasoning/` files were **unmodified**, so the rewrite landed free.
> - **Upstream #687 (`aclosing` on delegated streams) KEPT, not rejected.** Unlike the #541/#579 pattern, this one is a wanted delta the fork's patches do not supersede: it closes the inner generator promptly when a client disconnects. Resolved by taking upstream's `text_stream = ...` / `async with aclosing(...)` shape and re-applying the fork's `strip_effort_fallback` (#76) inside it. `aclosing` appears 9x in the post-rebase `simple.py`.
> - **One upstream test needed a fork-aware fixture, not a skip.** `test_public_stream_chat_close_cleans_nested_generate` stubs `engine._model.stream_generate`, but the fork's text route calls `mlx_lm.stream_generate` directly (to pass `prompt_cache`, #13/#18), so the real mlx-lm entry point ran and died on a MagicMock prompt before reaching any assertion. Stubbing both makes it pass — and it then **verifies fork behaviour**: closing the public generator releases `_active_requests`, `_num_running`, `_generation_lock` and `_in_tracker`. Preferred over a skip because abort cleanup is exactly the class of bug that wedges a route.
> - **Three upstream imports removed as genuinely dead**, not merge debris: `OrderedDict` (upstream's own system-KV LRU — the fork delegates to `SystemKVManager`) and `ThreadPoolExecutor` (upstream's generation-executor machinery, which the fork does not carry). Confirmed by reading upstream's uses of each before deleting.
> - **Upstream #688 (`--max-kv-size` actually bounds the cache) is inert here** — the flag is set on **0 of 21 llama-swap routes**, so the path stays unbounded exactly as before. It merged with no conflict despite +239 lines in `scheduler.py`; seams re-counted rather than trusted.
> - **Silent merges verified, not trusted:** seam counts unchanged from the previously-verified rebase — `scheduler.py` 22 `hybrid_kv` / 23 `ssd_tier`, `batched.py` 4 `raw_text` / 4 `force_text_only`, `mllm_batch_generator.py` 19 `rope_delta` / 9 `has_media`, `EFFORT_FALLBACK_KEY` (#76) in all three of `server.py`/`simple.py`/`batched.py`, #77 repetition-stop present, **#79 prompt-skip present (8 refs)**, #49's `hybrid.close()` drain intact.
> - **Net-new upstream gained:** `0d93f84` (#677) streaming reasoning correctness + linear cost, `e1f3edc` (#688) `--max-kv-size` enforcement, `22efb47` (#687) delegated-stream close, `0a6d749` (#676) DeepSeek-V4-Flash support (parsers, encoding, tool parser — additive, not on this fleet), `36deafe` restart-test robustness.

> **2026-08-23 rebase note — rebased onto upstream `4b654c0` (18 commits past `5021350`); suite green at 3044 passed / 31 skipped / 30 deselected.** Redone from current `main` rather than continuing the earlier draft branch, so #78 and #79 come along and there is no duplicate pin-documentation. 134 fork commits replayed, 6 conflict stops. Backup: `backup/pre-rebase-2026-08-23`.
> - **`engine/simple.py` wholesale reject again** (#541/#579 precedent) — post-rebase `simple.py` is byte-identical to pre-rebase `main` (verified, empty diff). `git rerere` carried most resolutions over from the 08-22 attempt.
> - **`rerere` REPLAYED A BAD RESOLUTION — new lesson.** The 08-22 attempt recorded a resolution for `mllm_batch_generator.py` that still contained a stray `>>>>>>>` marker; rerere faithfully re-applied it, and the file was *not* listed as unmerged, so nothing but a whole-tree marker scan would have caught it. Purged with `git rerere forget <path>`. **rerere caches mistakes as happily as fixes** — always scan the tree for markers before `--continue`, not just the unmerged list.
> - **Patch #44 (`engine-core-idle-backoff`) is RETIRED but its commit still replays as docs-only.** Upstream's merged `5ed6554` (#552) is a superset — one `step_interval` knob plus an event-driven idle wait that wakes on `add_request` — so every code hunk resolved to upstream and the commit now touches only `PATCHES.md`. Verified: no `idle_step_interval` anywhere in the tree.
> - **Wanted upstream delta restored again: `mx.clear_cache()` in `SimpleEngine.stop()`.** Dropping Python references frees objects but not MLX's retained Metal buffers, so an idle-unload reclaims no device memory — load-bearing since upstream #638. Upstream's `test_stop_calls_mx_clear_cache` is the guard, and it is what caught the omission both times.
> - **Upstream #669 (`4b654c0`, MLLM assistant drafters) — accepted on BatchedEngine, REFUSED on SimpleEngine.** `server.py` forwards `default_mllm_draft=` to both engines, so the rejected `simple.py` would `TypeError` on every start. Same reject-or-implement rule as `prefix_trie_cache` (#574): the constructor accepts the kwarg so shared plumbing works, and **raises if it is enabled** rather than silently ignoring it. Upstream's three SimpleEngine drafter tests are skip-marked fork-hygiene; BatchedEngine implements the feature and is what every fleet route uses. MTP/drafters are off fleet-wide regardless.
> - **Duck-typing guards for upstream tests that build partial objects** (behaviour unchanged): `_default_mllm_draft` and `_mllm_draft_model` reads in `batched.py`, `hybrid_kv` in `Scheduler.close_ssd_tier`, and `_pressure`/`prefill_batch_size` in `_select_prefill_batch`. Fork tests construct engines via `__new__` and set only what they exercise.
> - **Test-side only:** three upstream prefix-cache stubs gained `has_media=False` — **the stubs were fixed, not the guard**, since defaulting `has_media` in production would make a safety guard fail *open*. Seven fork-hygiene skips total, each with a reason.
> - **Silent merges verified, not trusted:** seam counts unchanged from the previously-verified rebase — `scheduler.py` 22 `hybrid_kv` / 23 `ssd_tier`, `batched.py` 4 `raw_text` / 4 `force_text_only`, `mllm_batch_generator.py` 19 `rope_delta` / 9 `has_media` / 12 pressure, `EFFORT_FALLBACK_KEY` (#76) in all three files, #77 repetition-stop present, **#79 prompt-skip present (8 refs)**, #49's `hybrid.close()` drain intact.
> - **Net-new upstream gained:** `4b654c0` (#669) MLLM assistant drafters on the batched path, plus everything from the 08-22 window: `b281bee` (#714) system-prefix probe from normalized messages, `bf5ccb4`/`8c814e3` MLLM prefix-cache ownership and rewind safety, `515dd14` (#636) fail-closed structured output, `ad8da1d` (#638) idle-unload memory release, `7afa61a` (#640) CLI memory-budget override, `61fab4b` (#598) Step3p5 parser, `c771d2a` (#543) VLM TextModel owner thread, `b135cd8` (#643) shield cancellation noise, `7c7232a` (#693) paged-cache bulk release.

> **2026-08-17 rebase note — rebased onto upstream `5021350` (31 commits past `b998776`, spanning the `v0.4.1` release).** The largest upstream window since v0.4.0: upstream rewrote `engine/simple.py` twice (`c65c356` thread pinning, ~619 lines; `d7c1c98` #574 SimpleEngine prefix trie cache), grew the scheduler by ~440 lines (`e846727` #683 non-trimmable prefix cache, `f16f6b1` #648 chunked prefill), and shipped finish-reason/parser-state fixes through `server.py`. 121 fork commits replayed, 1 retired, 6 conflict stops.
> - **`engine/simple.py`: wholesale reject, per the #541/#579 precedent.** Upstream's two rewrites collide head-on with the fork's serialized-worker + system-KV stack; every simple.py conflict was resolved to the fork side (verified: post-rebase simple.py is byte-identical to pre-rebase apart from the trie-flag guard below). Notable inside upstream's rejected version: it has **absorbed the fork's admission design** — `EngineBusy`/`text_generation_busy`, a `_generation_busy_rejections` counter (our attribute name), busy-probe semantics — wrapped around their own `_generation_worker` pinning. Convergence, not coincidence; their tests run against it (see skips below).
> - **Upstream #574 prefix trie: plumbing kept, engine rejected fail-closed.** The trie targets exactly the niche the fork's system-KV already owns (pure-LLM SimpleEngine chat), so the engine-side trie is not ported. Upstream's cli/registry/server plumbing forwards `prefix_trie_cache*` kwargs into `SimpleEngine(...)`, which would have been a TypeError on every start — the constructor now accepts the flags, **raises if enabled** (reject-or-implement, no silent no-op), and stays inert otherwise.
> - **Patch #41 (embedding-truncation, #626 cherry-pick) RETIRED as its own status line predicted.** Upstream merged #626 as `d7bfad0` — a superset (sentinel-aware resolution, RoBERTa position-offset safety) — and `324a98e` (#695) adds an operator-configurable ceiling that replaces our hard `MAX_LENGTH_CAP=8192`. The `## 41` section below is historical.
> - **Upstream tests targeting rejected internals: 2 modules + 4 tests skipped, 1 restored, 1 adapted.** `test_simple_engine_thread_pinning.py` and `test_simple_engine_prefix_trie_cache.py` exercise `_system_kv`/`_generation_worker`/trie attributes of upstream's simple.py — module-level skips. Three #551 (`fd45c55`) tests in `test_simple_engine.py` skipped: two owner-thread tests (same reason) and `test_mllm_media_stream_uses_fail_fast_admission`, which **deadlocks** under fork semantics (default admission is `wait`; the test expects fail-fast — this was the 10-hour suite hang). `test_mllm_nonstream_text_only_without_text_model_keeps_stream_thread_owner` was **restored to the fork's version** (the replay had taken upstream's `_generation_worker` rewrite). `test_text_model_dispatch.py` (#686) adapted: the fork reintroduces `_import_text_model_classes` with candidate-chain semantics — gemma4-family short-circuit to `gemma4_text` (covers `gemma4_unified_text`, upstream's regression) and qwen3-family fallback, but **unknown families raise instead of guessing qwen3_5** (fork semantics, fail loud).
> - **KNOWN GAP taken deliberately:** upstream #551 runs native-video MLLM generation off the event loop via its worker; the fork's wholesale-kept simple.py runs that path on the loop (measured ~2.2s block in upstream's test, now skipped). No fleet route serves native video; port the offload if one ever does.
> - **`engine_core.py` composition:** upstream's `owns_worker` teardown guard (#679/#684) + the fork's #49 SSD-flush-before-shutdown both kept; `close_ssd_tier()` calls are now `getattr`-guarded because upstream's owner-thread tests drive the loop with duck-typed schedulers.
> - **Silent merges verified, not trusted (the #662 lesson):** scheduler.py absorbed upstream's ~440 new lines with the fork's batched-system-KV delegator seams intact (4/4 `system_kv` refs, 21 `ssd_tier` refs, `test_prefix_cache_untrimmable` + fork batched-cache suite green); batched.py kept `raw_text` (#72) and `--text-only` wiring through the owner-thread refactor; `_apply_response_format_or_raise` and `_prepare_streaming_reasoning_parser` arrived from #654 — the fork's #27/#47 latch sites deliberately keep unconditional parser construction (a construction-time thinking-off gate would dead-code the marker latch).
> - **Fork bug surfaced by upstream's new tests, fixed:** the serialized worker rebinds mlx_lm/mlx_vlm's module-global `generation_stream` to its own thread's stream and never put it back — harmless until #702's parity tests became the first main-thread consumers to build a real `BatchGenerator` afterward (`RuntimeError: There is no Stream(gpu, N) in current thread` in `close()`). Fix: `_bind_worker_generation_streams` snapshots the pre-bind globals once, `SimpleEngine.stop()` restores them; the parity test module additionally got an autouse main-thread rebind fixture so it is order-independent even against fork tests that never call `stop()`. Also restored while chasing this: upstream #681's "length" finish-reason stamp at the token-budget cutoff (a wanted delta the wholesale reject had dropped).
> - **Net-new upstream gained clean:** #683 non-trimmable scheduler prefix cache + #648 chunked-prefill API (BatchedEngine-side; watch on Studio, our batched system-KV remains the active cache), #673/#629/#681 finish-reason hardening in server/batched paths, #654 parser-state isolation, #686 text-model family dispatch (folded into the fork's candidate chain), #695 embeddings ceiling, #656 native MTP counters in `/v1/status` (inert, MTP off fleet-wide), #580 Llama 3.1+/3.3 tool-parser formats (unserved family today).

> **2026-08-10 rebase note — rebased onto upstream `b998776` (2 commits past `d96458c`); suite green at 2586 passed / 29 skipped / 26 deselected.** Both new upstream commits are **our own two cherry-picks merging upstream**, so this rebase is almost entirely a retirement round: 120 fork commits replayed, 2 deliberately dropped, 3 conflicts.
> - **Patches #42 (#631 mistral `[ARGS]`) and #43 (#562 gpt-oss harmony) RETIRED — both merged upstream and are now in the base** (`57e91a9`, `b998776`). They did **not** auto-drop: both PRs gained review hardening after we cherry-picked them, so the merged versions are strict supersets of ours. Dropped explicitly (`git rebase -i` → `drop`) and upstream's versions taken; `mistral_tool_parser.py` and `harmony_tool_parser.py` are now **byte-identical to `upstream/main`** (verified). The `## 42` / `## 43` sections below are historical.
> - **What the merged versions gained over our cherry-picks (net-new hardening, now ours for free):** #631 added tool-name validation (`^[A-Za-z0-9_.-]+$`), **JSON-string-aware splitting** so a `[TOOL_CALLS]` marker inside a quoted argument value can no longer forge a second dispatchable call (a real injection vector our cherry-pick had), `[ARGS]`-vs-`{` boundary ordering so legacy calls whose JSON contains the literal `[ARGS]` still parse, a 256-char name-buffer overflow flush (withheld text is emitted as content instead of being silently lost on truncation), multi-call streaming with one id per call, and rejection of malformed-JSON args. #631 also **closes the known limitation** #42 recorded (missing streamed `id` when the name spans deltas) — the id now attaches to whichever delta first carries real content. #562 added a `<|channel|>` terminator to the commentary pattern (args can no longer glue into a later channel), streaming dedup by (name, arguments) with a `reset()` override, and completion on the final-channel transition rather than only `<|call|>`.
> - **The one hand-merge, again in `server.py` `_extract_reasoning_and_tool_calls`.** Upstream's merged #562 replaced our cherry-pick's `text_for_tool_parse = output_text` with `_strip_harmony_analysis_blocks(output_text)` — strictly better, since reasoning text no longer reaches the generic tool-parser fallback. Resolution: **upstream's stripping branch kept, patch #27's `if not allow_reasoning:` fold-not-drop block re-applied after it** (same composition as the original hand-merge, which #43's section documents). Patch #47's `_explicit_reasoning_markers_present` helper collided only on placement with upstream's new `_strip_harmony_analysis_blocks` — both kept, they are independent.
> - **`api/utils.py` checked, not regressed.** #43's section lists an `api/utils.py` `clean_output_text` commentary bypass, and upstream's merged #562 touches `tests/test_api_utils.py` but **not** `api/utils.py`. Verified our `api/utils.py` carries no harmony/commentary divergence from upstream and that upstream's new tests pass against it — the bypass was not needed in the merged design. 276 tool/harmony/api-utils tests pass.
> - **Retirement audit of every remaining cherry-pick** (upstream PR state checked live this rebase): **#41/#626** (embedding truncation) OPEN, **#44/#552** (idle backoff) OPEN, **#45/#551** (MLLM media thread) OPEN, **#49/#634** (SSD close-on-stop) OPEN — all four still load-bearing, keep. **#46/#497** (empty tool-wrapper guard) is now **CLOSED upstream without merging** — see its updated status: it is permanently ours, no longer "retire on merge".
> - **Net-new upstream gained:** nothing beyond the two retirements. Upstream added no other commits this window.

> **2026-08-03 rebase note — rebased onto upstream `d96458c` (8 commits past `0dd1157`, which had been frozen since 2026-06-29); suite green at 2563 passed / 29 skipped / 26 deselected.** Policy this rebase, per Tim's call: **take the newer upstream version and fix forward if anything breaks** — so upstream wins on convergent code rather than the usual "keep our superset" default. 119 fork commits replayed, 2 auto-dropped as already-upstream, 4 conflicts.
> - **Patches #70/#71 RETIRED — both are now in the base.** They were cherry-picks of upstream #667/#666 taken hours earlier the same day; the rebase dropped them as patch-equivalent (`f518827` skipped, `81128ca` dropped). The `## 70` / `## 71` sections below are historical. Net effect on the deployed box is nil — the code is identical, it just arrives from upstream now.
> - **mlx-vlm floor `>=0.6.2,!=0.6.4` → `>=0.6.5` (upstream #674/#675), taken.** This reverses the "do not take blind" call recorded in the 2026-08-03 review section below, on new evidence: upstream's own comment is *"0.6.5+ fixes Qwen3.5 sanitize double-run"* — i.e. 0.6.5 fixes the exact re-sanitize bug that made **0.6.4** corrupt output on converted Qwen3.5 weights. The `!=0.6.4` exclusion is subsumed, not discarded. **The Studio was on 0.6.3 and must be upgraded at deploy** — and because the whole vision fleet rides mlx-vlm, this is the one change in this rebase that needs live vision verification, not just a green suite.
> - **`94c008b` (#644, request-local Poolside parsers) — the predicted landmine, 3 of the 4 conflicts.** It refactors ~200 lines of `server.py` parser dispatch, replacing module-global `_reasoning_parser` / `_tool_parser_instance` with per-request instances built by `_build_reasoning_parser(engine)` / `_get_streaming_tool_parser(...)`. Our patches **#27** (`run-reasoning-parser-when-thinking-disabled`) and **#47** (`strip markers on Anthropic/Responses streaming`) both reached for the globals. Resolution in all three: **keep the fork's semantics** (always run the parser / latch on explicit markers when thinking is off, suppressing the reasoning output) but **bind to upstream's request-local instance**. #47's `global _tool_parser_instance` + `tool_parser = None` prelude was **dropped as superseded** — upstream's `_get_streaming_tool_parser` now supplies exactly what that prelude reached for. Three remaining `_reasoning_parser.` call sites were left alone after verifying they exist verbatim in `upstream/main` (non-streaming `_run_responses_request` / `_extract_reasoning_and_tool_calls`, where upstream still uses the global).
> - **`52b617a` (#662, sampled concurrent MLLM decoding) — the other predicted landmine, and it did NOT conflict.** It rewrites ~491 lines of `mllm_batch_generator.py`, the file patches #56/#57/#60 live in, but git auto-merged every hunk. Because a clean auto-merge is *not* evidence of preserved semantics, the fork's MLLM stack was re-verified explicitly post-rebase: #57 per-row `rope_delta` (19 refs), #56 media guard (28 refs), #60 pressure relief (19 refs) all still wired, and `test_mllm_prefix_cache_media` / `test_mllm_pressure_relief` / `test_mllm_ssd_spill` / upstream's rewritten `test_mllm_continuous_batching` pass 71/71 together. **Residual risk: the real-model VLM gates (#58, `test_vlm_batch_correctness.py`) are `slow`-marked and cannot run off-Studio — they are the actual proof and must run there.**
> - **Net-new upstream gained, inert for us:** `52b617a`/`d96458c` MTP work (MTP measured dead on M-series, no MTP route), `94c008b` Poolside parser (unserved model), `bb03785` test hygiene, `87ea13d` CI job registration.

> **2026-06-29 rebase note — rebased onto upstream `0dd1157` (`v0.4.0`, 13 commits past `a48c86c`); suite green at 2293 passed / 29 skipped / 23 deselected.** Policy this rebase: keep all fork functionality; where upstream converged on a fix we already carry, take upstream's version *unless* it would regress a fork semantic.
> - **Admission (#615) — upstream converged on our env-respecting fix; we keep our superset.** `9a75b07` (#615) fixes the env-var clobber bug the 2026-06-09 note flagged: the unconditional `self._generation_lock_admission = "fail_fast"` is now correctly indented into the invalid-input branch, so a valid `VLLM_MLX_SIMPLE_ENGINE_LOCK_ADMISSION=wait` survives. **The old "upstream merged with the env-clobber bug intact / `wait` is silently impossible upstream" warning (2026-06-09 note below) is now STALE.** Our patch #15 remains a strict superset — default `wait` (upstream defaults `fail_fast`) plus the third MLLM-text lock site, pre-stream 503 probe, and lock-wait timer — so per "keep our functionality" we keep ours (taking upstream wholesale would regress the `wait` default our tests assert). The rebase auto-merged upstream's now-fixed init block *alongside* ours (no textual conflict — different insertion point), producing a duplicate init block; the redundant upstream copy was removed and folded into patch #15. Net: one admission init block, `wait` default, env respected.
> - **Patch #26 (#597 cherry-pick) RETIRED.** Upstream `490cca0` (#597) is now in the base. Both our commits (`3639b7c` parse + `521f095` review follow-up) had **byte-identical change sets** to upstream's merged version (verified via sorted-hunk diff of `qwen3_xml_tool_parser.py`), so the conflict was resolved to upstream and both commits auto-collapsed/dropped during the rebase. Bare-`<function=>` parsing is now upstream's. The `## 26` section below is historical.
> - **Net-new upstream features gained** (landed clean — our patches don't touch these files): `edbb10f` (#581, gpt-oss harmony routing — new `utils/harmony_render.py` + simple.py/server.py hooks), `11b1359` (#623, gemma4 unfenced `tool_code = fn(...)` parsing), `523297c` (#625, gemma4 streaming tool marker from reasoning — refactors the inline `<tool_call>`/`<invoke` check into `_streaming_tool_markup_possible()`; coexists with our patch #27 fold-reasoning logic, verified different blocks), `f32670b` (#616, qwen3_5_mllm accepts current attention kwargs in batch patch), `addbf53` (#611, keep `tool_calls`/tool messages on MLLM chat path), `96b86c0` (#591, auto-extract audio from `video_url` on omni models).
> - **`e2d3d95` (#614, realize private lazy arrays before model leaves build thread)** — its `module.values()` build-thread `mx.eval` landed in `text_model_from_vlm.py` and **coexists with patch #21's warmup forward** (both materialize lazy arrays to dodge the cross-thread `Stream(gpu, N)` crash; ours additionally serves as a kernel-path warmup + refusal guard — complementary, both kept). Its new `test_build_text_model_realizes_private_lazy_arrays` is **skip-marked fork-hygiene**: the test's `FakeVlmModel` exposes an empty `parameters()`, so the fork's weight-name coverage guard refuses the build (0% coverage) before the realize block runs; the behavior is covered by the fork's gemma text-route tests with real weights.
> - **BatchedEngine improvements taken as-is** (we run SimpleEngine + system-KV, but adopted toward a possible future BatchedEngine investment): `201a8c2` (#620, honor MLX buffer cache limit), `28015c9` (#618, SSD cold tier on the MLLM prefix cache via `batched.py`/`mllm_scheduler.py`), `a97560d` (#612, ssd-cache preserve bf16 dtype across quantized spill). #612/#618 touch the BatchedEngine `ssd_cache.py`/MLLM tiers, **not** our MLX-native `system_kv_ssd.py` — no conflict (same separation noted for #605/#563 in earlier rebases).

> **2026-06-14 rebase note — rebased onto upstream `a48c86c` (15 commits past `caa8838`); suite green at 2224 passed / 16 skipped.**
> - **Upstream has converged onto our cache design.** Two of our patches are now upstream-equivalent and were adopted/retired rather than re-applied wholesale:
>   - **`59b43c4` (#576, "Fix hybrid cache snapshot aliasing") == our patch #6.** Upstream now ships `_snapshot_prompt_cache`/`_restore_prompt_cache` with the same shallow-copy semantics; the conflict call sites were resolved to upstream's helpers. (The active restore path for the meta_state-aware route is still patch #20's `apply_snapshot_states` — strictly more than #576.)
>   - **Upstream's `_probe_system_kv_cache_support` == our patch #12 denylist.** Verified equivalent: `RotatingKVCache` is **not** a `KVCache`/`ArraysCache` subclass, so upstream's `isinstance(c, (KVCache, ArraysCache))` allowlist enables hybrid ArraysCache and disables sliding-window — identical to our denylist. **The old "upstream allowlist gates off hybrids" warning (from the #541 notes below) is now STALE.** Patch #18's refactor routes this through `SystemKVManager.probe_snapshot_support`, which keeps the same behavior.
> - **Patch #23 (#606 cherry-pick) RETIRED.** Upstream `527f457` (#606) is now in the base. It did not auto-drop because our placement differs deliberately (after `inject_mtp_support`, before patch #21's warmup, so the warmup runs on the kernel path) — leaving a redundant double `train(False)`. The redundant upstream copy (just before `return`) was removed; the single load-bearing pre-warmup call is kept. The `## 23` section below is historical.
> - **Net-new upstream features gained** (no fork conflict): `a48c86c` (#599, Mistral/Ministral `[THINK]` reasoning parser — candidate to wire on Devstral/Mistral), `15b5bc3` (#596, chat logit bias), `7da8f2d` (#550, XLM-RoBERTa reranker heads), `714f3ac`/`a034853` (#548/#547, constrained non-stream→stream routing + JSON whitespace bound), `b27f89e` (#589, requires **mlx-vlm ≥ 0.6.2** — bump on the Studio at deploy; the 0.5.0 there is now below the floor).
> - **Other overlapping upstream commits** resolved to keep our superset: `02b631b` (#607, per-layer quant) and `90f759a` (#595, gemma4 text dispatch) overlap #20/#21 — our manual dispatch kept (upstream's `_import_text_model_classes` helper sits unused in `text_model_from_vlm.py`, a future-cleanup candidate). `b67edee` (#605, ssd-cache bf16) only touches the BatchedEngine `ssd_cache.py` tier, not our MLX-native `system_kv_ssd.py` — taken as-is.
> - **4 new upstream tests skip-marked as fork-hygiene** (`test_simple_engine.py` ×3, `test_text_model_from_vlm.py` ×1): their fixtures assume upstream internals (single-prefill cache, direct `self._model.stream_generate` route, `_supports_system_kv_cache` gating, `_import_text_model_classes` dispatch). Each skip carries a reason; the behaviors are covered by the fork's own green tests.

> **2026-06-09 rebase note — upstream merged PR #540 (`caa8838`) and PR #563, plus #579/#594.**
> - **`caa8838` (#540, SimpleEngine fail-fast admission) collides with our patch #15, which is the corrected port of the same PR.** Upstream merged it **with the env-var clobber bug intact** (validates `VLLM_MLX_SIMPLE_ENGINE_LOCK_ADMISSION`, then unconditionally re-assigns `fail_fast` — `wait` is silently impossible upstream) and with `fail_fast` as default. As with the #541 rebase below, upstream's `engine/simple.py` changes were **rejected wholesale**; ours is a strict superset (env respected, `wait` default, third MLLM-text lock site, pre-stream 503 probe, lock-wait timer). `engine/simple.py` is byte-identical to the pre-rebase tree except for one restored upstream delta (next bullet). `server.py`/`base.py` resolved trivially (our side is a superset of upstream's non-stream-only 503 translation).
> - **`53cfdb0` (#579, SpecPrefill `backbone_pct`)** — its `simple.py` hunks were re-applied in a dedicated `restore:` commit after the rebase (the wholesale rejection above would otherwise have dropped them while `cli.py`/`server.py`/`model_registry.py` threading came through, TypeError-ing at engine construction).
> - **`967d4f3` (#563, ssd-cache bf16 + producer-thread snapshot)** — taken as-is; it fixes the BatchedEngine SSD tier. It does **not** touch the three symbols our patch #16 `system_kv_ssd.py` imports from `ssd_cache.py` (`SSDIndex`, `_blob_to_tokens`, `_tokens_hash`) — verified. It also resolves patch #16's "file the bf16 serializer crash upstream" todo (their fix: f32 fallback at 2× disk; our MLX-native safetensors store keeps dtype-exact bf16 and is unaffected).
> - **`tests/test_simple_engine.py` was adapted to fork semantics** (this rebase). Upstream's #540 admission tests assumed the `fail_fast` default we rejected, the #523/#541 cache-path tests assumed the allowlist probe + exact-hash cache our #9/#12/#13 stack replaces, and one SpecPrefill test asserted the unconditional `mtp=` forward that our patch #17 guards against. Tests were adapted (or skip-marked with reasons) so the suite is green and meaningful against this fork — the previous "tests fail but aren't deployed" caveat no longer applies.

> **2026-05-29 rebase note — upstream PR #541 (multi-slot system-KV LRU) has now merged into our base.** Its `engine/simple.py` changes were **deliberately rejected** during this rebase in favor of our patch #13, which is a strict superset: #541 uses an allowlist probe (`all(isinstance(c, KVCache))`) that gates the cache off for hybrid ArraysCache models — the exact regression our patch #12 denylist probe fixes — plus exact-(hash, count) lookup and **no grow-on-HIT** (our patches #9/#13's core win). After the rebase `vllm_mlx/engine/simple.py` is byte-identical to the pre-rebase tree (verified), so the full cache stack #4/#6/#9/#12/#13 is intact. **Known divergence (resolved 2026-06-09):** `tests/test_simple_engine.py` carried upstream #541's tests, which asserted #541's cache API and failed against our `simple.py`. As of the 2026-06-09 rebase the suite has been adapted to fork semantics (see that rebase note above) and is green.

For Apache 2.0 attribution see [`NOTICE`](NOTICE). For the consumer side of these changes (how they're wired into the homelab) see [`TimotejLabsky/personal-infratructure`](https://github.com/TimotejLabsky/personal-infratructure) — particularly `mac-studio/README.md`, `mac-studio/llama-swap-config.yaml`, and the historical patch scripts in `mac-studio/patches/`.

---

## 1. `04d1c8e` — `patch: bugfixes`

**Files:** `vllm_mlx/utils/tokenizer.py`, `vllm_mlx/server.py`

**Fixes two pre-existing bugs in vllm-mlx 0.3.0:**

- **Missing return in `load_model_with_fallback`** — when `mlx_lm.load()` succeeded (no `ValueError`), the function fell through without returning the `(model, tokenizer)` tuple, causing `TypeError: cannot unpack non-iterable NoneType object` on ALL model loads.
- **Disable strict model-name validation** — upstream rejects requests where `model` field doesn't match the served HF id. Breaks llama-swap, which routes by config key, not HF model id. Patched to early-return from `_validate_model_name()`.

**Upstreaming:** clear bug fixes — both are PR-worthy.

---

## 2. `14e2eb5` — `patch: reasoning-effort`

**Files:** `vllm_mlx/api/models.py`, `vllm_mlx/server.py`

Adds the OpenAI `reasoning_effort` field to the chat completion request schema. Maps `reasoning_effort: "none"` → `chat_template_kwargs.enable_thinking=False`.

Without this, callers that need to disable thinking (e.g., Home Assistant's Extended OpenAI Conversation, opencode's `-fast` route) have no API-level way to do so on Qwen3-family models — the top-level `enable_thinking` field is parsed but doesn't actually suppress `<think>` tokens in 0.2.9+.

The patch routes `reasoning_effort="none"` through the working path. Applies to multiple call sites due to the master-branch `_resolve_chat_template_kwargs` refactor.

**Upstreaming:** good candidate — well-defined OpenAI-spec-compatible field.

---

## 3. `483b0e2` — `patch: stream-finish-reason`

**Files:** `vllm_mlx/engine/simple.py`

Sets `finish_reason="stop"` on the post-loop fallback in `stream_generate`. Without this, streams that end via natural EOS or `max_tokens` (without an explicit `chunk.finished=True`) emit a final chunk with `finish_reason: null` followed by `[DONE]`.

The AI SDK and opencode discard such streams as aborted — symptom is opencode showing "not responding" despite valid content chunks having arrived.

**Upstreaming:** PR-worthy bug fix.

---

## 4. `b3be37c` — `patch: llm-mode-kv-cache`

**Files:** `vllm_mlx/engine/simple.py`

Routes LLM-mode (non-MLLM) text requests through the same `_stream_generate_text` path that already implements system-prompt KV caching for MLLM models. Adds a `_text_route_resources()` helper that falls back to `self._model.model` / `self._model.tokenizer` when no parallel TextModel was built. Widens the gating in both `chat()` and `stream_chat()` so the system-KV snapshot is reused across requests.

**Measured: 52× speedup** on the second request with a 7.5k-token shared system prefix (51.5s → 0.99s).

Upstream PR #523 (`feat: extend system-prompt KV cache to pure-LLM stream_chat path`) added an in-tree equivalent on master, **but its probe gates the cache off for hybrid (ArraysCache) layers**. This patch is still load-bearing for Qwen3.5/3.6/Qwen3-Next models, which would otherwise lose all cache hits.

**Status:** retired for non-hybrid models on master (PR #523), but still needed for hybrid attention architectures we run.

---

## 5. `ba80be6` — `patch: system-kv-hybrid-guard`

**Files:** `vllm_mlx/engine/simple.py`

Adds `VLLM_MLX_DISABLE_SYSTEM_KV=1` env-var kill switch for the system-KV snapshot path. Originally added because hybrid-arch models drifted on snapshot replay (root cause was actually patch #6 — see below). Retained as defense in depth: set the env var per-model to bypass the snapshot mechanism entirely if a future regression appears.

Currently no model needs it. Kept for safety.

**Upstreaming:** unlikely — operational escape hatch specific to our deployment.

---

## 6. `eb18b87` — `patch: system-kv-hybrid-aliasing`

> **Status (2026-06-14 rebase): UPSTREAM-CONVERGED.** Upstream `59b43c4` (#576) now does the same shallow-copy via `_snapshot_prompt_cache`/`_restore_prompt_cache`; those helpers are used at the plain restore call sites. The meta_state-aware route (patch #20 `apply_snapshot_states`) remains the superset.

**Files:** `vllm_mlx/engine/simple.py`

Fixes the long-standing hybrid-arch snapshot drift. Root cause: `ArraysCache.state` returns `self.cache` (the same Python list), so `snapshot = [c.state for c in mc]` aliased the cache list into the snapshot. Request 1's continued `cache[i] = new_value` (which is `self.cache[i] = new_value`) overwrote the snapshot in place. Restore had the symmetric problem.

Fix: shallow-copy the list at both capture and restore sites. `KVCache` returns a tuple and is unaffected.

**Verified bit-identical replay** on Qwen3.6-35B-A3B-DWQ at T=0 with a 7.7k-token cached prefix across 6 consecutive requests (`cache_hits=5`, `tokens_saved=38735`). Makes patch #5's env-var workaround unnecessary on production hybrid models.

**Upstreaming:** strong candidate — real bug fix in the snapshot machinery that affects every hybrid-arch user.

---

## 7. `055ee3a` — `patch: system-kv-metrics`

**Files:** `vllm_mlx/engine/simple.py`, `vllm_mlx/metrics.py`

Wires the patched system-KV snapshot path into the `vllm_mlx_cache_*` Prometheus gauges. Adds `_system_kv_hits` / `_system_kv_misses` / `_system_kv_tokens_saved` engine counters, increments them in the HIT/MISS branches of `_stream_generate_text`, populates `stats["system_kv_cache"]` with the field names `metrics.py` reads via `.get()` fallbacks, and adds `system_kv_cache` to `metrics.py`'s cache-type candidate scan + label loop.

Without this, hybrid models silently run the cache (verified 7.86× speedup on a 2.5k-token prefix on Qwen3.6-35B-A3B-4bit) but report `cache_hits=0`, `cache_misses=0`, `cache_tokens_saved=0` and the `cache_type{cache_type="system_kv_cache"}` label is missing entirely.

**Upstreaming:** depends on whether upstream wants to expose hybrid-cache stats; the underlying counters are general enough to PR.

---

## 8. `97b4a6a` — `patch: incoming-reasoning-content`

**Files:** `vllm_mlx/api/models.py`, `vllm_mlx/api/utils.py`

Preserves `reasoning_content` on incoming assistant messages so the chat template can render prior-turn `<think>` blocks when callers set `chat_template_kwargs.preserve_thinking=true`.

Two-part fix:
- Adds `reasoning_content` (with `AliasChoices("reasoning_content", "reasoning")`) to the request `Message` pydantic model in `api/models.py`. Without it, Pydantic silently drops the field at request parse time.
- Propagates `reasoning_content` through `api/utils.py::extract_multimodal_content` (both the tool_calls and simple-text branches) so it survives into `apply_chat_template`.

**Root cause of cycling in opencode on Qwen3.6-35B-A3B-4bit:** the Qwen3.6 chat template strips `<think>` blocks from all assistant turns except the most recent unless `preserve_thinking=true` is set. On a 30-step coder run, the 3B-active MoE lost prior tool-call rationale by step ~5 and re-derived (often differently) the same calls until step cap. We set `preserve_thinking=true` server-side via LiteLLM `extra_body`, but it had no effect because the reasoning was already being dropped on the way in.

Matches upstream-documented fix in HF Qwen3.6-35B-A3B discussions #20 / #51 + opencode issues #24316 / #25129 / #4255.

**Verified:** prompt with a 450-token reasoning trace went from 59 → 517 tokens (full trace preserved end-to-end).

**Upstreaming:** strong candidate. Clear bug (missing field in request schema), fix matches what the community expects.

---

## 9. `68fd27e` — `patch: cache-extended-prefix`

**Files:** `vllm_mlx/engine/simple.py`

Extends the system-KV cache to cover the FULL conversation history (not just the literal `system` role) AND grows the cached prefix on every HIT.

**Background.** Pre-patch testing showed 89% "hit rate" but each hit only saved ~1800 tokens of prefill — every opencode turn re-prefilled the entire conversation history. Two underlying issues:

1. `_stream_generate_text`'s cache logic used a simple `full_prompt.find("<|im_start|>user\n")` to mark the system boundary. It picked the FIRST user message, so the cached prefix never extended past the system role.
2. The Qwen3.6 chat template appends `<think>\n` only to the gen prompt (not prior assistant turns), so naive "cache the full input including gen prompt tail" doesn't survive a turn — the gen-prompt tokens diverge from the next turn's mid-conversation tokens at that position.

**Three-part fix:**

- **(A) MISS branch:** cache the prompt up to the LAST `<|im_start|>assistant\n` marker (the gen prompt). Everything before is stable across turns; the gen-prompt suffix tokens (especially `<think>\n` added by Qwen3.6 with thinking enabled) must NOT be cached.
- **(B) Lookup:** replace `(system_hash + token_count)` equality with longest-prefix-match against the cached `_system_kv_token_ids`. If the new request's `full_tokens_list` starts with the cached tokens, HIT.
- **(C) HIT extension (grow-on-HIT):** after restoring the snapshot, prefill the new content beyond the cached prefix and re-snapshot. The cache grows incrementally with each turn.

**Validated on a 4-turn 6.5K → 8K-token test:**

| Turn | TTFT | Cache event |
|---|---|---|
| T1 (cold) | 37.3 s | MISS — full prefill |
| T2 | **3.3 s** | HIT + GROW (+424 tokens) |
| T3 | **3.4 s** | HIT + GROW (+423 tokens) |
| T4 | **4.5 s** | HIT + GROW (+629 tokens) |

**Real opencode session (audit task, 4 steps):** **86,027 tokens saved** across the session, ~70% of prefill work avoided per turn.

**Compaction handling:** when the new prompt no longer starts with the cached tokens, the prefix check fails → MISS → fresh prefill → cache re-anchored on the new conversation shape. One-time cost at compaction.

**Limits:** hybrid attention models can extend but never truncate (linear-attention layers' state is tied to the exact token sequence). Compaction events therefore can't be partially-matched.

**Upstreaming:** would need polish. The behavior change is significant — opt-in via a flag or runtime switch would be a more conservative PR.

---

## 10. `c4b2577` — `patch: status-system-kv`

**Files:** `vllm_mlx/server.py`

One-line fix: add `stats.get("system_kv_cache")` to the cache fallback chain in the `/v1/status` endpoint. Without this, models using the system-KV cache returned `cache: null` from `/v1/status`, and downstream Prometheus exporters (e.g., `mac-studio-llm-exporter`) couldn't populate cache-hit/miss/saved metrics.

**Upstreaming:** trivial, clear bug. One-line PR.

---

## 11. `30198aa` + `2a27820` — `patch: mx-compile` (+ inner-model traversal fix)

**Files:** `vllm_mlx/compile.py` (new), `vllm_mlx/cli.py`, `vllm_mlx/server.py`, `vllm_mlx/engine/batched.py`

Adds the `--compile` flag wiring `mx.compile(shapeless=True)` around the model forward pass. Off by default. New `compile.py` module with `apply_compile()` and `is_compiled()`; the engines call it after weights load.

**Ported from upstream [PR #270](https://github.com/waybarrios/vllm-mlx/pull/270) (jackneil)**, which is currently DIRTY against upstream main, so the diff was applied by hand. Skipped the docs/tests deltas since our deployment doesn't need them and they'd add churn against the next rebase.

**Why bother:** fuses elementwise Metal kernels in the model forward pass, reducing kernel launch overhead. PR #270 reported +33 % prefill on Qwen3-8B-4bit, decode unchanged (decode is memory-bandwidth-bound on Apple Silicon, not kernel-launch-bound). Effect is per-model — bigger attention shapes may see less benefit.

**Follow-up commit `2a27820`** fixes the inner-model traversal in the SimpleEngine path. The original wiring grabbed `_engine._model`, which on `SimpleEngine` is the `MLXMultimodalLM` / `MLXLanguageModel` *wrapper*, not the MLX `nn.Module`. `mx.compile` threw `'MLXMultimodalLM' object has no attribute '__call__'`; `apply_compile`'s try/except swallowed it and the server logged `compiled` when nothing was actually compiled. The fix walks down to `_engine._model.model`, falls through to bare `._model`, then `._text_model`, and re-checks `is_compiled()` so the success log only fires when the wrap took.

**Verified on mac-studio (2026-05-19):**

- Boot with `--compile`: server starts, `Model forward pass compiled with mx.compile(shapeless=True)` log line confirms wrap.

Two A/B runs on different models, same harness (warmup + 3 timed cold-prefill requests at T=0.0, max_tokens=30):

**Qwen3.5-4B-4bit, 2347-token prompt:**

| Run | --compile off | --compile on |
|-----|---------------|--------------|
| 1   | 2.603 s       | 2.454 s |
| 2   | 2.466 s       | 2.464 s |
| 3   | 2.464 s       | 2.471 s |
| avg | 2.51 s        | 2.46 s |

Decode-dominated workload (≈30 × 60 ms = 1.8 s of decode in a 2.5 s total). Within noise.

**Qwen3.6-27B-4bit (our opencode dense model), 4K-token prompt — prefill-heavy:**

| Run    | --compile off | --compile on |
|--------|---------------|--------------|
| warmup | 31.39 s       | 31.36 s |
| 1      | 30.893 s      | 30.898 s |
| 2      | 30.901 s      | 30.891 s |
| 3      | 30.886 s      | 30.888 s |
| **avg of 3** | **30.893 s** | **30.892 s** |

**Δ = 1 ms (0.003 %)**. Decode in this run is ≈ 30 tok × ~70 tok/s ≈ 0.43 s, so ~99 % of every request is prefill — yet the compile wrap provides **no measurable speedup**. System-KV snapshot was also disabled by the probe on this run (`model returned non-KVCache entries (['ArraysCache', 'KVCache'])`) so every request did full uncached prefill, isolating compile from cache effects.

**Conclusion:** PR #270's published +33 % prefill on Qwen3-8B-4bit does **not transfer** to Qwen3.6-27B-4bit. Likely reasons:

- At 4-bit on a 27B dense model, the elementwise kernel-launch overhead is no longer the bottleneck — Metal command-buffer dispatch is small relative to the per-layer matmul + dequant work.
- The hybrid attention layout (Gated DeltaNet + standard) means a chunk of forward-pass time is in op shapes that don't fuse via `mx.compile(shapeless=True)`.

Patch is left in the fork because it's non-destructive when off, the +33 % on smaller models is real per upstream, and it's the cleanest entry point for future MLX compile improvements. **Don't add `--compile` to llama-swap config for Qwen3.6-27B-4bit (or the 35B MoE without first re-measuring) — there's nothing to gain.**

**How to use:** add `--compile` to a llama-swap entry's `cmd:`. Verify it engaged by grepping the model's stdout/log for `Model forward pass compiled with mx.compile(shapeless=True)`.

**Upstreaming:** the underlying PR is the upstream candidate; our copy is just a port to keep us moving while #270 sits open. The `2a27820` inner-model traversal fix would also need to go upstream as part of the same PR (the original PR's wiring assumed `_engine._model` was already an `nn.Module`).

---

## 12. `5bdc0cb` — `patch: hybrid-probe-denylist`

> **Status (2026-06-14 rebase): UPSTREAM-CONVERGED.** Upstream's `_probe_system_kv_cache_support` (`isinstance(c, (KVCache, ArraysCache))`) is functionally identical — `RotatingKVCache` is not a `KVCache`/`ArraysCache` subclass, so hybrid ArraysCache stays enabled and sliding-window stays disabled. Patch #18 routes this through `SystemKVManager.probe_snapshot_support` (same behavior). The earlier "upstream allowlist gates off hybrids" warning is stale.

**Files:** `vllm_mlx/engine/simple.py`

Reframes the SimpleEngine LLM-path system-KV probe from an **allowlist** (every cache entry must be a plain `KVCache`) to a **denylist** (no entry may be a `RotatingKVCache`).

**The bug:** patch #6 (`system-kv-hybrid-aliasing`) already made `ArraysCache` snapshot-safe by shallow-copying lists at capture and restore. But the start-of-engine probe was still using the old allowlist logic — any model that mixed `KVCache + ArraysCache` (Qwen3.6-27B-4bit, Qwen3.5-27B, every Gated DeltaNet hybrid) tripped the allowlist and got the entire snapshot path disabled. Result: opencode workloads on the 27B dense model were doing full uncached prefill on **every turn**, ~30 s of wasted prefill the cache should have saved.

**The fix:** new probe explicitly checks `isinstance(c, RotatingKVCache)` and only disables for those. `RotatingKVCache` (sliding-window — gemma3_text, olmo3, recurrent_gemma) is genuinely unsafe because `.state` aliases in-place-mutated ring buffers, so the snapshot/restore can't capture it without drift. Pure `KVCache` and `ArraysCache` are both safe under patch #6's shallow-copy semantics.

Also added an explicit `snapshot enabled` log line on the success path so a future regression surfaces as a missing log line, not a silent fallback.

**Verified on Qwen3.6-27B-4bit (2026-05-19), 4-turn multi-turn test, 4.2K-token system prompt:**

| Turn | Latency | Cache event | Cached tokens before | Prefilled new tokens |
|------|---------|-------------|---------------------|----------------------|
| T1 (cold) | **25.19 s** | MISS → store 4223-token snapshot | — | 4208 sys + 22 user |
| T2 (+50 tok history) | **1.92 s** | HIT + GROW 4223→4273 | 4223 | 57 |
| T3 (+50 tok history) | **1.91 s** | HIT + GROW 4273→4325 | 4273 | 59 |
| T4 (+60 tok history) | **1.94 s** | HIT + GROW 4325→… | 4325 | 66 |

**13× speedup on warm turns (25 s → 1.9 s).** Patch #9's grow-on-HIT semantics are now alive on the 27B dense: every turn after the first reuses the full conversation cache and only prefills the previous assistant reply + new user message + gen-prompt tail (~60 tokens vs ~4200 cold). This is the model behind opencode for us, so this is the highest-impact patch in the fork for daily use.

**Upstreaming:** strong candidate. The original allowlist was over-conservative; the denylist is the correct semantics once aliasing in `ArraysCache` is fixed (which the underlying patch in PR #523 / upstream HEAD does NOT do — that's patch #6's contribution, also a PR candidate).

---

## 13. `024f58b` — `patch: system-kv-multi-slot-lru`

**Files:** `vllm_mlx/engine/simple.py`

Extends patch #9 from a single active slot to N slots via a side-stash LRU. Capacity defaults to 4 (env var `VLLM_MLX_SYSTEM_KV_SLOTS=N` to tune; `=1` restores the single-slot behavior).

**Design (minimal-invasion):**

- Keep the legacy 4 single-slot ivars exactly as-is (`_system_kv_snapshot`, `_system_kv_hash`, `_system_kv_token_count`, `_system_kv_token_ids`). They describe the "active" slot.
- Add `_system_kv_lru: OrderedDict[hash, dict]` as a side-stash for inactive slots (capacity-1 entries max).
- Two helpers (always inside `_generation_lock`):
  - **`_lru_promote(system_hash)`** — if a matching slot is in the bag, swap it with the active slot. Now the legacy hash-equality checks and grow-on-HIT logic at the existing call sites Just Work.
  - **`_lru_demote_active_to_bag()`** — before overwriting active with a new MISS for a different hash, push the displaced active into the bag. Evicts oldest if (bag + 1) would exceed capacity-1.
- `mx.clear_cache()` only fires on the eviction path (PR #541 optimization), not the common store path.

**Touch points (3 in `stream_chat`, 3 in `_stream_generate_text`):**

- After computing `system_hash` at lookup: call `_lru_promote`.
- Before each MISS store (replacing active for a different hash): call `_lru_demote_active_to_bag`.
- Grow-on-HIT does NOT demote — it extends the same active slot in place.

**TOCTOU:** same gate-time reference-capture contract as patch #9. A concurrent MISS that evicts a slot whose snapshot ref is held in a closure can't corrupt the in-flight restore — Python refcount keeps the list alive even after dict removal.

**Stats backward compat (`/v1/status`, Prometheus exporter):**

- Legacy fields (`tokens`, `hash`) still describe the ACTIVE slot.
- Aggregate fields (`memory_mb`, `current_memory_mb`, `entry_count`) sum over active + bag. `entry_count` is now 0..capacity (was 0/1) — documented semantic shift.
- New fields: `evictions`, `capacity`, `slots: [{hash, tokens, memory_mb, active}, ...]`.

**Validated 2026-05-20 overnight on Qwen3.6-27B-4bit dense, capacity=4:**

| Phase | Pattern | Result | Time / req |
|---|---|---|---|
| 1 | 4 cold MISSes (distinct prefixes) | 4 MISSes | ~24.3 s each |
| 2 | 3 rounds × 4 prefixes, identical query | **12 HITs, 0 MISSes** | **~0.77 s each** |
| 3 | 5th distinct prefix (forces eviction) | 1 MISS, 1 eviction | ~24.4 s |
| 4 | Re-request evicted prefix | 1 cold MISS | ~24.3 s |

Total: 12 HITs / 6 MISSes / 2 evictions / 50,517 tokens saved. **~32× speedup on hits** (24.3 s → 0.77 s). Without the LRU the same sequence would be 18 MISSes — ~7 minutes of cold prefill instead of 12 HITs at ~9 seconds.

**Targets the opencode multi-agent thrash** observed live the same day on the 35B-A3B MoE: 3 distinct `system_hash` values appeared in a single session as opencode dispatched parallel sub-agents, each switch evicting the previous → cold prefill every turn. With capacity=4 default all 3 coexist.

Memory cost: each slot ~430 MB on the 27B-4bit dense (4K-token prompt), ~340 MB on the 35B-MoE. Four slots = ~1.7 GB / ~1.4 GB peak — well within Mac Studio's 64 GB envelope alongside the model weights.

**Design doc:** [`docs/fork/DESIGN-system-kv-lru.md`](docs/fork/DESIGN-system-kv-lru.md).

**Upstreaming candidate:** strong. PR #541 upstream attempts the same direction but starts from PR #523's single-slot system-prefix cache (no grow-on-HIT). This patch is the equivalent layered on patch #9. Open question whether upstream prefers the simpler per-system-prefix slot or our grow-on-HIT semantics — discussion needed.

---

## 14. `33df3be` — `patch: mllm-detect-via-hf-cache`

**Files:** `vllm_mlx/api/utils.py`

Fixes `Qwen3.5-27B-4bit-DWQ` (and any text-only Qwen3.5 variant) failing to load with `Missing 393 parameters: vision_tower.blocks.0.*` on every startup.

**Root cause:** `_try_read_config_json()` only handled local directory paths. When `is_mllm_model()` was called with the HF repo ID (which is what llama-swap passes in the launch command), the function returned `None` unconditionally and `is_mllm_model()` fell through to the legacy `MLLM_PATTERNS` substring matcher. That matcher includes `"qwen3_5"` (added upstream by PR #520 for the actual multimodal Qwen3.5 variants), so DWQ — whose checkpoint contains only text-only weights — got classified as MLLM. The MLLM loader then crashed mid-init with the missing-vision-weights error and the process exited (`exit 1`), which llama-swap surfaced as `process exited but not StateStopping`. 16 historical occurrences of this in our llama-swap log.

**Fix:** when the input looks like an HF repo ID (`owner/repo` form with a slash, not a local dir), resolve it via `huggingface_hub.try_to_load_from_cache(repo_id, filename="config.json")` so the actual config.json gets inspected. The DWQ's config has `architectures: ["Qwen3_5ForConditionalGeneration"]` but **no `vision_config` key** — so `_config_indicates_vlm()` correctly returns False, the MLLM loader is never attempted, and the text-only path loads cleanly.

Defensively wrapped in try/except so the fork keeps working if `huggingface_hub` is missing, the cache is unreachable, or the model isn't yet downloaded — falls through to the existing legacy matcher in those cases.

**Verified end-to-end (2026-05-20):**

- Before: `Loading MLLM: ... → Failed to load MLLM: Missing 393 parameters ... → exit 1`
- After: `Loading model: ... → Model loaded successfully → SimpleEngine loaded (MLLM=False) → Uvicorn running`. `/v1/status` responds normally, system-KV cache enabled with hybrid `[ArraysCache, KVCache]` types.

**Upstreaming:** clean bug fix, PR-worthy. The root issue affects every text-only quantization of an originally-multimodal model (Qwen3.5, Qwen2-VL DWQ derivatives, etc.) — upstream would benefit too.

---

## 15. `patch: simpleengine-busy-admission` — serialized-route admission control (port of upstream PR #540)

**Files:** `vllm_mlx/engine/base.py`, `vllm_mlx/engine/simple.py`, `vllm_mlx/server.py`

Ports [upstream PR #540](https://github.com/waybarrios/vllm-mlx/pull/540) (open, branch `604/simpleengine-admission-telemetry`, closes #495): adds admission control to `SimpleEngine`'s serialized MLX `_generation_lock` so a second concurrent request can fail fast with `EngineBusy` → retryable **HTTP 503** (`error=text_generation_busy`) instead of piling up behind the 120 s-bounded lock under heavy agent traffic.

**What it adds:**
- `EngineBusy(RuntimeError)` (code `text_generation_busy`) in `engine/base.py`.
- An `_acquire_generation_slot(request_id, kind)` async context manager that replaces all **three** of our `async with self._generation_lock:` entry points (`_run_blocking_serialized`, `_stream_generate_impl`, and the MLLM text-only `stream_chat` fallback — upstream only had the first two; the MLLM-text site is our fork's addition from patch #4). Tracks `_generation_waiters`, `_generation_busy_rejections`, and a best-effort `_generation_lock_holder` summary surfaced in `get_stats()["generation_lock"]` and `num_waiting`.
- Server-side: `EngineBusy` → 503 translation on the non-stream `/v1/completions`, `/v1/chat/completions`, and `/v1/messages` (Anthropic) paths, plus a pre-stream `raise_if_serialized_busy()` probe so `fail_fast` can also reject **streaming** requests with a clean 503 before the SSE headers are sent (upstream #540 only covered non-stream).

**Two deliberate divergences from upstream:**
1. **Default `wait`, not `fail_fast`.** Upstream defaults to `fail_fast`. We default to `wait` (legacy serialize-and-queue, **zero behavior change**) because OpenCode and similar agents fire a *title + main* request simultaneously (see the note at `_stream_chat_impl`), and the queue path handles that correctly — `fail_fast`-by-default would 503 one of every such pair. Opt into load shedding per-deployment with `VLLM_MLX_SIMPLE_ENGINE_LOCK_ADMISSION=fail_fast`.
2. **Fixed an upstream bug.** Upstream's `__init__` reads the env var, validates it, then unconditionally re-assigns `self._generation_lock_admission = "fail_fast"` — silently ignoring `wait` and the env entirely. Our port respects the configured value and only falls back to the default on an invalid string.

**Verified (2026-06-02, standalone algorithm replica — full engine import needs the Mac Studio venv):** `fail_fast` rejects the 2nd concurrent acquire with the right code + holder annotation and increments `busy_rejections`; waiter accounting returns to 0; holder clears on release; `wait` mode serializes 3 concurrent requests with no rejection. All three edited modules byte-compile.

**Upstreaming:** upstream merged #540 on 2026-06-09 (`caa8838`) **with the env-clobber bug intact** — `wait` is silently impossible upstream. Filed the same day as a [comment on #540](https://github.com/waybarrios/vllm-mlx/pull/540#issuecomment-4662810334) (env-respect fix + `wait`-default rationale + streaming-503 gap); the one-line fix + regression test sit ready on our [`fix/admission-env-respected`](https://github.com/TimotejLabsky/vllm-mlx/tree/fix/admission-env-respected) branch — upstream PR creation is currently collaborator-restricted, so open the PR if/when that lifts. Our version was kept wholesale during the rebase.

---

## 16. `patch: system-kv-ssd-persistence` — SSD-backed system-KV snapshot (survive restart)

**Files:** `vllm_mlx/system_kv_ssd.py` (new), `vllm_mlx/engine/simple.py`, `tests/test_system_kv_ssd.py` (new)

The SimpleEngine system-KV snapshot (#4/#6/#9/#12/#13) lives only in the serving process: TTL eviction, llama-swap model swap, manual restart, or OOM throws away every warm slot, and the next request pays a full cold prefill (~25 s on a 4 K-token dense prompt, ~70 s on a 13 K-token MoE workload). We bumped `Qwen3.6-27B-4bit`'s `ttl` 600→3600 purely to paper over this. This patch persists snapshots to NVMe so the next process **promotes** a stored prefix (~100 ms–1.5 s disk read) instead of recomputing it.

**Opt-in, off by default.** Enabled per-model via `VLLM_MLX_SSD_SYSTEM_KV_DIR=<base>` (+ optional `VLLM_MLX_SSD_SYSTEM_KV_GB`, default 50). Gated on the same `_supports_system_kv_cache` probe as the in-RAM cache, so RotatingKVCache (sliding-window) models never persist.

**Why a dedicated store, not `ssd_cache.SSDCacheTier` (PR #309) as the DESIGN-doc assumed:** the existing tier serializes via numpy (`np.array(layer.keys)`), which **raises** on MLX `bfloat16` (`Item size 2 ... does not match dtype B item size 1` — verified on the box). Our snapshots are unquantized bf16 KV interleaved with possibly-f32 recurrent `ArraysCache` state, so a numpy/float32 bridge can't round-trip them losslessly either. `system_kv_ssd.SystemKVSSDStore` uses **MLX-native safetensors** (`mx.save_safetensors`/`mx.load`) for dtype-exact data while **reusing the tier's tested `SSDIndex`** (SQLite, prefix-searchable) for metadata.

**How it works (all inside the serialized generation worker, so the LRU/demote contract holds):**
- *Promote (read):* at the top of the `_stream_generate_text` MISS block, before the cold prefill, `lookup_prefix(extended_tokens)` finds the longest stored entry whose tokens are a **prefix** of the request (`num_tokens <= len`), restores it whole into a fresh `make_prompt_cache`, and prefills only the delta forward. Prefix-only ⇒ **never a trim** ⇒ hybrid-safe (recurrent state restored at a boundary, exactly like the in-RAM path).
- *Spill (write-through):* on a fresh MISS store, `enqueue_spill` writes the new prefix asynchronously (background writer thread). One write per distinct system prefix at creation; the grow path does **not** re-spill (a restart promotes the stored prefix and re-grows cheaply). Write-through (not eviction-triggered, as the DESIGN doc proposed) so the resident working set survives a SIGKILL from llama-swap, not just graceful eviction.
- *Lifecycle:* store built in `start()`, drained + closed in `stop()`. Capacity-bounded LRU eviction on disk.

**Verified (2026-06-07, Mac Studio):** `tests/test_system_kv_ssd.py` — **bit-identical round-trip** of a hybrid snapshot (bf16 KV tuples + f32 recurrent `ArraysCache` lists) through disk; prefix-lookup semantics (superset query hits, shorter query never matches); async-writer round-trip; capacity eviction; corrupt-entry quarantine + de-index. All pass. Both modules `py_compile` clean.

**End-to-end A/B verified (2026-06-07, Mac Studio, real `Qwen3.6-27B-4bit`, out-of-band on :8123, MLLM-text-routed):** 3,718-token prompt.
- **Cold prefill (first request): 36–39 s.** Spills a 397 MB snapshot to disk asynchronously.
- **Kill serve (simulate restart) → relaunch → same prompt: 1.28–1.51 s** — `[system_kv_ssd] promoted ... (397 MB, 63 ms)` disk read, `restored 3711 tokens, prefilling 0 delta`. **~26–28× faster than cold.**
- **Correctness:** promoted output is **byte-identical** to cold at T=0 (`sha=483607cd…` matched); subsequent in-RAM HIT (0.70 s) confirms the promoted slot grows normally.
- Bugfix found during the A/B: the store must gate on `_is_system_kv_safe()`, **not** `_supports_system_kv_cache` — the latter is only set on the non-MLLM probe path, but Qwen3.6-27B loads `MLLM=True` and routes text through the LLM path, so gating on it skipped SSD init entirely.

**Spill scheduling fix (2026-06-12, defer-until-idle):** write-through spills of deep-session snapshots (an 80K-token 27B chain is ~5 GB) used to serialize + write on the writer thread WHILE the next generation ran — unified-memory spikes and I/O degraded decode and contributed to a Metal abort under tight memory. The store now takes an ``idle_check`` callable (engine passes a generation-lock probe) and the writer holds heavy work until no generation is in flight; ``close()`` flips to drain mode so shutdown never deadlocks on a busy engine. Spills land in the gaps between turns.

**Upstreaming:** strong candidate — brings persistence to the pure-LLM path. ~~The bf16 numpy-serializer crash is worth a standalone upstream bug report regardless.~~ **Resolved upstream 2026-06-09 by PR #563 (`967d4f3`)** — they fixed the BatchedEngine tier with an f32-fallback cast (2× disk for bf16); our MLX-native safetensors store remains dtype-exact and is unaffected (verified #563 doesn't touch the `ssd_cache.py` symbols we import).

---

## 17. `patch: perf-observability-and-guards`

**Files:** `vllm_mlx/engine/simple.py`, `vllm_mlx/server.py`, `vllm_mlx/cli.py`, `vllm_mlx/bench_serve.py`, `tests/test_bench_serve.py`

A batch of low-risk observability fixes + correctness guards from a multi-agent, adversarially-verified performance study (2026-06-08/09). The study's honest top-line: the system-KV prefix cache already captured the big win (13–32×), and decode is at the 4-bit memory-bandwidth floor (`mx.compile` measured 0% — patch #11), so the real near-term opportunities are (a) making the cache *observable* and (b) closing silent-degradation traps. This patch ships those; the larger bets (native-MTP-on-SimpleEngine port, BatchedEngine-for-MoE A/B) are tracked in Future work.

**Observability fixes:**

- **`bench_serve` cache metrics read the wrong name.** `parse_metrics_text` greped `vllm_prefix_cache_{hits,misses,tokens_saved}_total` — names the server emits *nowhere*. The server exposes `vllm_mlx_cache_*` gauges (`metrics.py`). Every bench run silently recorded `hit_rate=0, tokens_saved=0` into its SQLite results even on a genuinely ~89%-hit agent workload. Fixed the three names + made `_extract` tolerate float gauge values; updated the mirrored test fixture.
- **`system_kv_cache.hit_rate` was never emitted on the production path.** `metrics.py` reads a `hit_rate` key, but the only one populated was on the MLLM `memory_aware_cache` block — absent for the non-MLLM / LLM-route path the heavy models actually use, so the `vllm_mlx_cache_hit_rate` gauge sat at a constant 0. Added the one-line field to `get_stats`'s `system_kv_cache` dict.
- **Per-request lock-wait timer.** TTFT conflated queue-wait + cold-prefill + warm-hit into one unlabeled number. Added a `perf_counter` wait timer in `_acquire_generation_slot`, exposed as `generation_lock.{wait_count,wait_avg_ms,wait_max_ms}` — the one TTFT component not derivable from hit/miss counts. `/v1/status` previously dropped the whole `generation_lock` block (and the `mllm_text_route_degraded` flag); both are now surfaced there too.
- **`VLLM_MLX_DEBUG_PROMPT_CAPTURE=1`** (server.py, OpenAI path) dumps the *untruncated* system prefix + tool-list ordering, so two consecutive opencode turns can be diffed to confirm/deny volatile content (timestamps, session ids, reordered tools) defeating the longest-prefix HIT — resolves the canonicalization findings empirically instead of by guess. (Existing `VLLM_MLX_DEBUG_MESSAGES` truncates content; the `[REQUEST]` dump is Anthropic-only.)

**Correctness guards:**

- **Loud MLLM text-route degradation.** When `build_text_model` returns `None` or raises (swallowed before), an `_is_mllm` model silently falls back to the cacheless `mlx_vlm` path — full cold prefill (~25–70 s) *every turn*, with the 13–32× system-KV win invisibly gone. Now logs a loud warning and surfaces `mllm_text_route_degraded` in `/v1/status`. `--text-only` remains the manual mitigation (forces the pure-LLM route).
- **SpecPrefill + native-MTP TypeError guard.** The SpecPrefill content-phase resume passed `mtp=use_mtp` unconditionally to `mlx_lm.stream_generate`. Verified against the deployed **mlx_lm 0.31.3**: `stream_generate` takes `**kwargs` but forwards to `generate_step`, which has *no* `**kwargs` and *no* `mtp` param — so the kwarg raises `TypeError` downstream (latent on every SpecPrefill request, not just when MTP is co-enabled). Now forwards `mtp` only when `inspect.signature(stream_generate)` actually exposes it (version-agnostic; degrades with a warning otherwise). The regular text route signals MTP via `num_draft_tokens` and never hits this site.
- **Honest MTP banner.** `cli.py` printed "MTP: enabled (native speculative decoding)" under SimpleEngine, where native mlx_lm MTP self-speculation is inert (the text route calls `stream_generate` with no `draft_model`; effective draft depth 1, matching the engine's own runtime warning). Reworded to say so.

**O(n²) hygiene:**

- The per-token stop-string scan re-scanned the entire accumulated output every token (`any(seq in accumulated_text ...)`). Bounded it to the tail window that could contain a *newly* completed stop sequence (`len(new_text)+max_stop_len-1` chars). Semantically identical (earlier matches were already caught on prior iterations); O(len(new_text)) per token. **Hygiene, not a tok/s claim** — it runs on the asyncio consumer, off the GPU critical path.

**Verified:** all five files `py_compile` clean; the `mtp` guard and the bf16/`mtp` signature facts confirmed against the installed mlx_lm 0.31.3; instrumentation validated end-to-end on an M1 Pro with a local model (hit_rate / lock-wait / prompt-capture fields populate, bench reads nonzero cache stats). Perf A/Bs that need the production 27B/35B at scale run on the Mac Studio.

**Follow-up (2026-06-14, `SystemKVManager.stats()` idle-enabled block).** `stats()` returned `None` whenever the manager was idle (no snapshot/hits/misses), so `/v1/status` reported `cache: null` before the first request even when the system-KV path was live — the exact blind spot that previously hid `VLLM_MLX_DISABLE_SYSTEM_KV` / a degraded route (a live 35B HA backend showed `cache: null` after 5.75 h up). Now `stats()` returns a **zeroed block carrying `enabled: True`** when idle, and `None` only when the kill switch genuinely disables the path (`is_safe() == False`); the active block also carries `enabled: True`. The zeroed block has no hit/miss/tokens_saved activity, so neither the `/v1/status` cache selection nor `metrics.py`'s activity-preferring scan lets it mask an active `memory_aware_cache` (both gate on those three fields — verified). Consumed by the `mac-studio-exporter` `llm_cache_enabled` gauge. 3 new tests (idle→enabled block; kill-switch→None; active→enabled); full suite 2215 passed.

**Upstreaming:** the bench-metric-name fix, the `hit_rate` field, and the SpecPrefill `mtp` TypeError guard are clean, isolated bug fixes — all PR-worthy. The debug-capture flag and lock-wait timer are general-purpose observability.

---

## 18. `refactor: system-kv-module-extraction`

**Files:** `vllm_mlx/system_kv.py` (new), `vllm_mlx/engine/simple.py`

**Pure code motion, zero behavior change.** Extracts the system-KV snapshot cache stack (patches #4/#6/#9/#12/#13 state + helpers + probe + stats, and patch #16's SSD-store lifecycle) out of `engine/simple.py` into a `SystemKVManager` class in `vllm_mlx/system_kv.py` — the same containment pattern patch #16 proved with `system_kv_ssd.py`. Motivation: `engine/simple.py` is the file upstream churns hardest; before this refactor our diff there was ~1,100 lines and every rebase conflicted in the cache regions. After: simple.py shrinks by 213 lines (3232 → 3019), the cache internals live in a fork-owned module upstream never touches, and the remaining simple.py surface is thin orchestration calls plus a stable delegation block.

**What moved:** all slot/LRU/counter state, `lru_promote`/`lru_demote_active_to_bag`, the `VLLM_MLX_DISABLE_SYSTEM_KV` kill switch, the start()-time RotatingKVCache denylist probe, SSD store start/drain/close, the stop() reset, the full `get_stats()["system_kv_cache"]` assembly, and the gate/store bookkeeping (`lookup_active`, `match_extended_prefix`, `record_hit`, `store_snapshot`, `store_extended`). Log strings byte-identical (the "snapshot enabled" canary line and friends).

**What stayed in simple.py:** the generation-interleaved code — grow-on-HIT closure, MISS prefill loop, SSD promote-from-disk restore (they drive `model(...)`/`mx.eval` mid-worker) — and the request-site log lines that format request-local values.

**Compatibility surface:** `SimpleEngine` keeps the full legacy attribute API via 13 property+setter pairs (`_system_kv_snapshot`, `_system_kv_lru`, counters, `_supports_system_kv_cache`, `_ssd_store`, …) plus one-line delegating methods (`_lru_promote`, `_lru_demote_active_to_bag`, `_is_system_kv_safe`). The TOCTOU gate-time contract is unchanged: snapshots are captured under the generation lock (`lookup_active`) and passed explicitly into worker closures.

**Verified:** full suite at exact pre-refactor baseline (2173 passed, 12 skipped, 0 failed) with **zero test edits** — the suite adapted on 2026-06-09 pins these semantics (TOCTOU, denylist probe, counters, stats shape) and was used as the behavioral oracle.

**Rebase impact:** upstream changes to simple.py's cache regions should now be rejected as before, but conflicts will be smaller and rarer; `system_kv.py` is fork-owned and conflict-free by construction.

**Upstreaming:** n/a (fork infrastructure), though the module boundary would make the eventual #6+#12 upstream PR easier to cut.

---

## 19. `patch: system-kv-partial-restore` — checkpointed partial-prefix restore (divergent chains)

**Files:** `vllm_mlx/system_kv.py`, `vllm_mlx/system_kv_ssd.py`, `vllm_mlx/ssd_cache.py`, `vllm_mlx/engine/simple.py`, `vllm_mlx/metrics.py`, `tests/test_system_kv_partial.py` (new), `tests/test_system_kv_ssd.py` (adapted)

The system-KV cache (#4/#9/#13/#16) restores only **exact prefix extensions**: when a new prompt shares the first D tokens with a cached chain but diverges after (opencode compaction, retried/edited turns, identical-request resends, interleaved sessions on one system prompt), the whole warm state is useless and the request pays a full cold prefill. This is the one workload shape where vLLM-style paged/block caches beat the snapshot design — but blocks can't hold recurrent (`ArraysCache`) state, which is why mlx-lm's own prefix cache refuses hybrids entirely (mlx-lm#980). This patch closes the gap with the llama.cpp #19408 idea adapted to our snapshot architecture: **position-indexed recurrent checkpoints + trimmable attention KV.**

**Key insight:** only recurrent layers need per-position checkpoints. Attention KV at any position p is recoverable from the final snapshot by slicing `keys[..., :p, :]` — `KVCache.state`'s setter re-derives `offset` from the shape, so a sliced assignment is position-exact. So a checkpoint is just the (fixed-size) recurrent-layer states at a chunk boundary — cheap. Pure-attention models need **no checkpoints at all**: any divergence point is restorable by slicing alone.

**How it works:**
- *Capture:* during the MISS cold-prefill loop and the grow-on-HIT loop, after each prefill chunk, shallow-copy the list-state (recurrent) layers (`capture_recurrent_states` — same rebind-not-mutate aliasing discipline patch #6 verified bit-identical) into `{"pos", "states"}` checkpoints. Bounded per slot by `VLLM_MLX_SYSTEM_KV_CHECKPOINTS` (default 8) with drop-every-other geometric thinning. The grow path captures lazily (references only) to preserve the profiled eval-only-at-end pattern.
- *Plan (gate time):* when `match_extended_prefix` fails, `plan_partial_restore` computes the divergence point D vs the active slot and hands gate-time references into the worker (same TOCTOU pattern as `lookup_active`). Floor: `VLLM_MLX_SYSTEM_KV_PARTIAL_MIN` (default 256 tokens).
- *Restore (worker MISS block):* ordered candidates by restore position — in-RAM partial, SSD full-prefix promote (#16, unchanged semantics), SSD shared-prefix partial — first clean apply wins, failures fall through to the next source and ultimately cold prefill. Restore = sliced attention KV + checkpoint recurrent state, prefill forward from there. **Never trims `ArraysCache`** — restores only at positions where recurrent state was captured (avoiding exactly the trim-path crash that killed the parked trimmable experiment). `d == donor_len` fast path: the snapshot itself is the checkpoint (identical-request resend).
- *SSD format v2:* checkpoints ride along in the entry's safetensors (`c{n}_l{i}_s{j}` keys) + meta; v1 entries read back with `checkpoints == []`. New `SSDIndex.lookup_shared_prefix` finds divergent stored entries via the existing `prefix_hash` column (first-16-token hash) + exact common-prefix from the token blob — so partial restore works **across restarts** too.
- *Observability:* `partial_hits` / `partial_tokens_saved` in `system_kv_cache` stats + new `vllm_mlx_cache_partial_{hits,tokens_saved}` Prometheus gauges; restored tokens also count in the aggregate `tokens_saved`.

**Verified (2026-06-10, M1 Pro):** unit suite `tests/test_system_kv_partial.py` (13 tests: helpers, real-KVCache trim offset semantics, aliasing, per-slot checkpoint LRU, SSD v2 round-trip bit-identical, v1 back-compat, shared-prefix lookup); full suite 2186 passed / 0 failed. End-to-end on a real served model (`Qwen3-0.6B-8bit`, T=0): divergent chains hit both live paths — `PARTIAL restore (RAM): 54 of 54 shared tokens, prefilling 16` and, after a process restart with empty RAM, `PARTIAL restore (SSD): 54 of 54 shared tokens from divergent entry, prefilling 18`. All three warm outputs (RAM partial, restored-chain continuation, SSD partial) **byte-identical** to a cache-disabled cold server. Hybrid checkpoint capture/restore is unit-tested; live hybrid A/B runs on the Mac Studio at deploy (no small hybrid model on the dev box).

**Upstreaming:** the strongest candidate yet — upstream has no partial-prefix story for the pure-LLM path and nothing at all for hybrids.

---

## 20. `patch: template-family-prefix-markers` — extend the system-KV cache beyond ChatML

**Files:** `vllm_mlx/system_kv.py`, `vllm_mlx/engine/simple.py`, `tests/test_system_kv_partial.py`

The extended-prefix cache's two prompt anchors — the system-prefix boundary (first user-turn marker) and the generation-prompt boundary (rfind of the gen marker) — were hard-coded ChatML strings (`<|im_start|>user\n` / `<|im_start|>assistant\n`). Every non-ChatML family silently bypassed the entire caching stack (#4/#9/#13/#16/#19): **measured 2026-06-10 on gemma-4-31b (warm TTFT 24.2 s == cold 23.7 s) and gemma-4-26b-a4b (3.6 s == 3.6 s)** — identical re-sent prompts paid full prefill every turn, and the SSD env was inert.

Replaced with a `TEMPLATE_MARKERS` table + `detect_template_markers()` in `system_kv.py`, detected once per request from the rendered prompt. Families and markers were **verified against each deployed model's actual `apply_chat_template` output**, not guessed:

| Family | Boundary marker | Gen marker | Models in lineup |
|---|---|---|---|
| chatml | `<\|im_start\|>user\n` | `<\|im_start\|>assistant\n` | all Qwen (unchanged — byte-identical behavior) |
| phi4 | `<\|im_start\|>user<\|im_sep\|>` | `<\|im_start\|>assistant<\|im_sep\|>` | Phi-4 reasoning/mini |
| gemma4 | `<\|turn>user\n` | `<\|turn>model\n` | gemma-4-31b, gemma-4-26b-a4b (NEW format — not Gemma 3's `<start_of_turn>`) |
| llama3 | `<\|start_header_id\|>user<\|end_header_id\|>` | `…assistant…` | Nemotron-Super-49B |
| glm4 | `<\|user\|>` | `<\|assistant\|>` | GLM-4.7-Flash |
| harmony | `<\|start\|>user<\|message\|>` | `<\|start\|>assistant` | gpt-oss-20b |
| mistral | `[INST]` | `[/INST]` | Devstral, Mistral-Small-3.2 (gen boundary = last `[/INST]`, which holds a stable position across turns) |

Unknown templates fall back to the uncached path exactly as before. The existing `prefix_valid` token-prefix validation remains the safety net for any family whose tokenizer breaks the text-prefix ⇒ token-prefix assumption.

**Verified:** marker unit tests against real rendered-template fixtures (boundary contains the system content, never leaks the user turn; gen marker anchors the final generation prompt); full suite 2187 passed / 0 failed. Live A/B on gemma-4 recorded in the infra deploy table.

**Upstreaming:** pairs with #19 — together they make the pure-LLM cache path template-portable.

---

## 21. `patch: rotating-safe-snapshots` — meta_state-aware caching + arch-agnostic MLLM text route

**Files:** `vllm_mlx/system_kv.py`, `vllm_mlx/system_kv_ssd.py`, `vllm_mlx/engine/simple.py`, `vllm_mlx/text_model_from_vlm.py`, `tests/test_system_kv_partial.py`

Completes the Gemma 4 caching fix that #20 (template markers) started. Two independent blockers remained, found by walking the live path on the box:

**(a) `build_text_model` hard-coded the Qwen3.5 TextModel class.** Feeding gemma-4's `text_config` into `qwen3_5.TextModelArgs` crashed ("float division by zero"), and the caller's None fallback silently routed all gemma text requests through the **cacheless mlx_vlm path** (caught by patch #17's loud-degradation warning). Now resolves the mlx_lm class dynamically from `text_config.model_type` (gemma4 → `mlx_lm.models.gemma4_text`); the Qwen3.5/3.6 family keeps its MTP-capable path. A weight-name **coverage guard (≥90%)** fails closed if a vlm/mlx_lm namespace mismatch would otherwise produce a silently half-loaded model. Side benefit: gemma keeps vision (no `--text-only` needed).

**(b) Snapshots only captured `.state` — RotatingKVCache needs `meta_state` too.** The sliding-window ring's indices (`keep, max_size, offset, _idx`) live in `meta_state`; state-only restore desynchronizes the ring (the original reason patch #12 denylisted these models — and a **latent text-route hazard**: that probe only ever gated `stream_chat`, so a `--text-only` Rotating model would have cached unsafely). Snapshots, checkpoints, and SSD entries (format v3) now carry per-layer `meta_state` + a **kind** classification (`trim` / `ckpt` / `opaque`) captured from the live cache classes — state shape alone cannot distinguish a Rotating tuple from a trimmable KVCache tuple:

- `trim` (plain KVCache): partial restore slices to any position, as in #19.
- `ckpt` (ArraysCache recurrent + RotatingKVCache sliding-window): restorable only at checkpoint positions, with meta applied after state (mirroring mlx-lm's own `save_prompt_cache`/`from_state` round-trip).
- `opaque` (e.g. QuantizedKVCache): whole-snapshot restore round-trips via state+meta; partial restore refuses.

v1/v2 SSD entries and pre-existing in-RAM slots load with `meta/kinds = None` and fall back to shape-based classification — correct for everything that could have produced them (Rotating models could not cache before v3).

**Verified (2026-06-10, M1 Pro):** real-RotatingKVCache round-trip test — restore past the rotation point continues **bit-identically** to the uninterrupted cache, plus a negative control documenting that state-only restore desyncs (`offset/_idx` mismatch). Full suite 2190 passed / 0 failed. Live gemma-4 A/B recorded in the infra deploy table.

**Three more gotchas surfaced by the live gemma bring-up (same patch series):**
1. **Per-layer quantization overrides** — gemma-4's config carries 120 per-layer entries (8-bit MLP/router on select layers) keyed in the **VLM namespace** (`language_model.<path>`); uniform `nn.quantize` produced `[quantized_matmul] shapes incompatible`. The class predicate now returns the override dict (mlx-lm loader convention), checking both namespaces.
2. **Thread-local stream pinning** — lazy init-time module buffers (gemma's rope tables; NOT in `parameters()`, so the coverage guard can't see them) pin to the build thread's stream; the first worker-thread forward died with `There is no Stream(gpu, 1) in current thread`. `build_text_model` runs a **one-token warmup forward** on the build thread. Qwen3.5 never hit this — it computes rope per forward. **(Updated 2026-06-29 rebase.)** Upstream `e2d3d95` (#614) added an explicit module-walk `mx.eval` that realizes every array — incl. underscore-private buffers like `RoPE._freqs` — directly, which is the **authoritative lazy-array realizer** now (more reliable than hoping a forward touches every private buffer). The warmup forward is **kept** for the two jobs #614 doesn't do: (i) fail-closed guard — refuse a TextModel that can't actually run a forward, and (ii) kernel-path warmup after `train(False)`. The redundant `mx.eval(text_model.mtp.parameters())` was dropped (mtp is a registered submodule, so #614's walk covers it).
3. **Multi-eos termination** — gemma-4's `generation_config.json` declares **three** eos ids (`end_of_text`, `<turn|>`, end-of-channel); the MLLM text route handed `stream_generate` a bare HF tokenizer carrying one, so `<turn|>` leaked into content and generation ran to max_tokens. The text-route tokenizer is now pre-wrapped in mlx_lm's `TokenizerWrapper` with the full declared eos set (`wrap_tokenizer_with_eos`) — generalizing the old hard-coded Qwen3.5 `<|im_end|>` special case.

Post-fix probe (26B, served): correct short answers with `finish_reason=stop`, and the first-ever gemma cache HIT: `reusing 32 cached tokens, prefilling 3`.

**Upstreaming:** (a) is a clean bug fix — strong PR candidate. (b) extends the #19/#20 series; together they make the pure-LLM cache path cover every mlx-lm cache class except quantized partial-restore.

---

## 22. `patch: dry-sampler` — sequence-level repetition penalty (loop breaker)

**Files:** `vllm_mlx/dry_sampler.py` (new), `vllm_mlx/engine/simple.py`, `vllm_mlx/server.py`, `vllm_mlx/api/models.py`, `tests/test_dry_sampler.py` (new)

Long agentic sessions on quantized models hit **block-level repetition collapse** (Qwen3.6-27B-4bit at deep context emits the same paragraph indefinitely at T=0). Token-level penalties can't break these loops — each token is locally optimal; the loop is a sequence phenomenon. DRY (p-e-w's sampler, community-proven in koboldcpp/llama.cpp/text-generation-webui; vLLM PR #11368 died stale, so no upstream to borrow from) penalizes the token that would **extend a repeated suffix**, exponentially in the repeat length: `multiplier * base^(match_len − allowed_length)`. An 8-token loop at defaults eats a ~27-logit penalty — breaks argmax at T=0; incidental short repeats stay free.

**Implementation:**
- `DRYLogitsProcessor` rides mlx-lm's standard logits-processor chain (`processor(tokens, logits)`), appended in `_stream_generate_text` next to the existing penalty processors. Match lengths for all positions come from a **Z-array over the reversed window** — O(window) per token. That's load-bearing: the pathological repetitive context is exactly where naive per-occurrence scans degrade to O(window²).
- **Sequence breakers** (default `\n : " *`) cap matches at structural boundaries and are never penalized themselves (they're the escape hatch). This makes tool-call JSON near-immune — content between quotes/colons rarely clears `allowed_length`.
- Config: request fields `dry_multiplier/base/allowed_length/range/sequence_breakers` (OpenAI + completions APIs) override per-model `VLLM_MLX_DRY_*` env defaults; off unless a multiplier > 0 arrives from either. Exponent capped at 18 (fp16-safe).
- Interaction: any custom logits processor **disables MTP** for the request (existing engine rule) — don't enable DRY defaults on the MTP heavies casually.

**Verified:** 10 unit tests including a randomized cross-check against an independent O(n²) reference implementation (breaker semantics included), fp16 overflow guard, env/request precedence. Full suite 2200 passed / 0 failed.

**Deployment intent:** enabled via the LiteLLM route for `Qwen3.6-27B-4bit` (`extra_body`: multiplier 0.8, base 1.75, allowed_length 16, range 2048).

**Production incident (2026-06-12) → GENERATION-ONLY matching.** The first live session with whole-context matching corrupted repeated shell tool-calls: re-running a command from earlier in the conversation is a long verbatim repeat with **no sequence breakers inside bash text**, so the exponential penalty forced mid-command divergence (`...llama-swap-config.yaml | head -20` came out as `...llama-swap-defaultconfig.yaml | headdefault-20`). Fix (deliberate divergence from the original DRY): the processor records the prompt length on its first invocation and **matches only within the current generation** — re-emitting prompt content (prior commands, filenames, history) is legitimate agentic behavior, while the loops DRY exists to break repeat within one generation by definition. Deployment `allowed_length` also raised 3 → 16: within-generation echoes of identifiers/code lines up to ~16 tokens are normal in coding output; collapse loops repeat 50+-token blocks and still get a decisive penalty. Regression-tested (prompt-region repeats unpenalized; generation-internal repeats caught).

**Upstreaming:** vLLM rejected/preferred not to merge DRY upstream; for vllm-mlx it's a natural fit (single-stream serving is where loops hurt most). PR-worthy.

---

## 23. `fix(text-model-from-vlm): eval() the derived TextModel` — cherry-pick of upstream #606

> **Status (2026-06-14 rebase): RETIRED.** Upstream `527f457` (#606) is now in the base. Our cherry-pick did not auto-drop (different placement: ours is before patch #21's warmup so the warmup runs on the kernel path). The redundant upstream `train(False)` before `return` was removed (commit `6d69dd0`); the single load-bearing pre-warmup call is kept. Section retained for history.

**Files:** `vllm_mlx/text_model_from_vlm.py`

Cherry-picks upstream [`527f457` (#606)](https://github.com/waybarrios/vllm-mlx/commit/527f457) ahead of our next rebase. `build_text_model` constructs a fresh mlx_lm TextModel for the MLLM→text route but left it in mlx's default `training=True`. Hybrid gated-delta layers (Qwen3.5/3.6 linear attention) select their compute path with `use_kernel = not self.training`, so **every gated-delta forward on our Qwen3.6-27B-4bit and 35B-A3B text routes ran the slow Python `for t in range(T)` recurrence instead of the Metal kernel** — a context-scaling prefill penalty plus a decode hit on every token of the primary coding workload AND the always-loaded HA voice model. `mlx_lm.load` / `mlx_vlm.load` both eval() their models, so the regular routes never hit this; this VLM→text path was the one that didn't.

One line — `text_model.train(False)` — but placed AFTER `inject_mtp_support` (so it recurses into the injected `mtp` submodule) and BEFORE patch #21's warmup forward (so the warmup materializes lazy buffers on the *actual* kernel compute path), vs upstream's placement just before `return`. Numerically identical output; only the compute path changes.

**Upstream-measured (Qwen3.6-35B-A3B 4-bit, M-series):** prefill ~2k 2.78→0.47 s, ~5k 6.92→1.13 s (≈6×); decode 116.8→133.8 tok/s (+15%). **Pending local A/B on the Studio 27B** (cold prefill tok/s, decode tok/s, T=0 warm-vs-cold byte-identity).

**Status:** TEMPORARY cherry-pick — **retire on the next rebase past upstream `527f457`** (the rebase will collide on this one line; drop ours). Unaffected: gpt-oss/gemma/GLM/Phi (no gated-delta); Qwen3-Next-80B / Qwen3-Coder-Next (loaded via `mlx_lm.load`, already eval()'d).

---

## 24. `patch: system-kv-ram-budget` — cap the resident slot set (memory-abort guard)

**Files:** `vllm_mlx/system_kv.py`, `tests/test_system_kv_partial.py`

The system-KV slot snapshots are the only **unbounded** RAM term in the serving process: a grown deep-context slot is multi-GB (a ~80K-token 27B chain ≈ 5 GB), so the default 4 slots can hold ~14 GB beside ~15 GB of weights on the 64 GB box — implicated in the live jetsam / Metal-abort cluster on the 27B coding route.

Adds `VLLM_MLX_SYSTEM_KV_RAM_MB` (MB; **0/unset = unlimited, exactly the prior unbounded behavior** — a no-op until enabled per-model). When set, a new `enforce_ram_budget()` runs at every store site (inside `_generation_lock`) and evicts LRU-bag entries until the resident set (active + bag + checkpoints) fits:

- **Never evicts the active slot** — the in-flight request needs it. The budget caps the BAG overhang (slots that exist only to skip a future cold prefill). If the active slot alone exceeds the budget, it is kept with a warning.
- **SSD-spilled bag entries first** (re-acquiring them is a ~1.3 s promote, not a ~25-39 s cold prefill), then oldest-first within each class. A per-slot `spilled` flag (set from the `enqueue_spill` accept / promote result) and cached `bytes` ride into the bag dict on demote.
- `mx.clear_cache()` fires once after eviction (same discipline as the capacity-eviction path).

TOCTOU contract unchanged from patch #13: a worker holding an evicted snapshot ref keeps it alive by refcount after the dict drop. The `_entry_bytes` / `_ckpt_bytes` accounting helpers were hoisted from `stats()` to module scope (`entry_bytes` / `ckpt_bytes`) for reuse — pure code motion, byte-identical numbers.

**Verified:** 4 new unit tests (no-op at budget 0; bag-evicted / active-kept under budget; spilled-first ordering; oversized-active retained). Full suite 2212 passed.

**Deployment intent:** `VLLM_MLX_SYSTEM_KV_RAM_MB=6144` on the Qwen3.6-27B-4bit route ONLY, after correlating slot-RAM with the crash timestamps; then watch `llm_backend_crashes_total` for two weeks.

**Upstreaming:** plausible — an unbounded snapshot set is a general risk on memory-constrained single-box deployments; gated behind an env so the default is unchanged.

---

## 25. `patch: ssd-tier-hardening` — real-disk-byte cap, startup reconcile, queued-spill byte cap

**Files:** `vllm_mlx/system_kv_ssd.py`, `vllm_mlx/ssd_cache.py`, `tests/test_system_kv_ssd.py`

Three protections for the SSD persistence tier (patches #16/#19), all confirmed against the live 27B dir:

- **Index the actual on-disk size, not the snapshot's in-RAM `nbytes`.** The safetensors file also holds the flattened partial-restore checkpoint tensors, which `nbytes` excludes — so the cap **under-counted** (~37% live: 23.3 GB on disk vs 16.9 GB indexed) and never fired. `_write_entry` now indexes `disk_bytes` (`os.path.getsize`).
- **Startup reconcile** (`_reconcile`, runs once in `start_writer`): removes stale `*.tmp` dirs from interrupted writes (a SIGKILL mid multi-GB serialize leaves them); reconciles the SQLite index against the on-disk `data/` dirs (drops rows whose dir is gone, deletes orphan dirs); backfills `memory_bytes` from the real file size for rows written before the byte-cap fix. New `SSDIndex.update_memory_bytes` does a targeted UPDATE that **preserves LRU timestamps**. After reconcile, `_enforce_capacity` evicts down to the now-honest cap.
- **Queued-spill byte cap** (`max_queued_gb`, default 12 GB): the spill queue holds references to flattened (still-resident) mx arrays, so a defer-until-idle backlog of deep-context snapshots pins unified memory — the residual vector behind the Metal-abort class the 2026-06-12 defer-until-idle change otherwise addressed. A spill that would push queued bytes over the cap is dropped (a sub-prefix is usually already on disk; the loss costs at most one re-grow); an **empty queue always admits one** spill so huge prefixes still persist. `_queued_bytes` is tracked under the existing lock and released when the writer pops an item.
- **`close()` join 10 s → 4 s**: bounded below llama-swap's ~5 s SIGTERM→SIGKILL grace so the index commit reliably runs before a kill. The resident working set is already on disk via idle-window write-through, so the drain is a best-effort tail; interrupted writes are recovered by the next startup reconcile.

**Verified:** 4 new unit tests (disk-byte accounting incl. checkpoints; queue byte cap drop + empty-admits-oversized; reconcile orphan-sweep + byte backfill). Full suite 2212 passed.

**Upstreaming:** the disk-byte accounting and reconcile are general SSD-tier robustness; `ssd_cache.update_memory_bytes` is a small additive index method (PR-friendly).

---

## 26. `fix(qwen3-xml): parse bare <function=> without <tool_call> wrapper` — cherry-pick of upstream #597 — **RETIRED (in base as of `0dd1157`)**

> **RETIRED on the 2026-06-29 rebase.** Upstream `490cca0` (#597) merged into the base; our cherry-pick (`3639b7c` + `521f095`) had a byte-identical change set and auto-collapsed during the rebase. Section kept for history.


**Files:** `vllm_mlx/tool_parsers/qwen3_xml_tool_parser.py`

Cherry-picks upstream open PR [#597](https://github.com/waybarrios/vllm-mlx/pull/597) (commits `55f2296` + `03164f2`) — the backport of vLLM #26345, broadened. Under load (large system prompt + many tools) **Qwen3-Coder drops the outer `<tool_call></tool_call>` wrapper and emits only the inner `<function=NAME><parameter=…>…</function>` block.** The wrapper-gated `StreamingXMLToolCallParser` leaked these as raw text → `<function=Agent>` printed as prose followed by a hung 0-token subagent. Three coordinated changes: (1) buffer-wait on partial `<function=`/`<parameter=` tags (avoids text leak + expat "not well-formed" crash); (2) deferred commitment on bare `<function=Name>` — held until `<parameter=` opens or `</function>` closes, rolled back to content if prose char-data arrives (keeps `test_streaming_plain_text_is_not_misclassified` green); (3) implicit-wrapper close on `</function>` so sequential bare calls get independent ids.

**Affects only the `qwen3_xml`/`qwen3.5`/`qwen3_coder` parser** (registered in `qwen3_xml_tool_parser.py`) — in our lineup that's **`Qwen3-Coder-Next-4bit`** (`--tool-call-parser qwen3_coder`). The hermes-parser Qwen3.6/3.5 routes (the opencode primary) are a different parser and unaffected.

**Verified:** PR test plan 52 passed (incl. new bare-function + prose-safety streaming tests); full suite 2239 passed / 16 skipped; direct parse demo confirmed bare `<function=>` → `tools_called=True` and prose `<function=` stays content.

**Status:** TEMPORARY cherry-pick — **retire on the next rebase past upstream `#597`** (the rebase will collide on `qwen3_xml_tool_parser.py`; drop ours).

---

## 27. `f7499a9` — `patch: run-reasoning-parser-when-thinking-disabled`

> **RETIRED on the 2026-10-04 rebase** onto upstream #610/#815's explicit-marker latch (see the rebase note at the top). Its last delta (the non-stream empty-content fold) was removed by #124 on 2026-10-05. Section kept for history.

**Files:** `vllm_mlx/server.py` (`stream_chat_completion` gate + `_extract_reasoning_and_tool_calls`)

When `enable_thinking=False`, the server **skipped the reasoning parser entirely** on both chat-completion paths (`stream_chat_completion` gated on `... and not _thinking_disabled(...)`; non-stream via `allow_reasoning=not _thinking_disabled(...)` in `_extract_reasoning_and_tool_calls`). That assumes thinking-off output carries no reasoning-protocol markers — **false for gemma-4.**

**Root cause:** gemma-4's chat template *prefills* `<|channel>thought\n<channel|>` into the prompt when thinking is disabled (its native skip-thinking mechanism, template lines ~263-264). That prefill is echoed into the completion. With the parser skipped, the raw `<|channel>thought\n<channel|>` markers leaked into `content`. Home Assistant (hass_local_openai_llm) rejected the reply on the post-tool-result turn: *"Last content in chat log is not an AssistantContent … model not returning a valid response."* Qwen MoE/dense were unaffected — their thinking-off path emits no markers, so skipping the parser was harmless there.

**Fix:** always run the reasoning parser when one is configured; when thinking is disabled, **fold any reasoning output back into content** (do not surface a separate reasoning stream). The `gemma4` reasoning parser already strips the empty-thought prefill correctly — unit-verified that both `extract_reasoning()` and token-by-token `extract_reasoning_streaming()` return clean content for `<|channel>thought\n<channel|>ANSWER`.

> **2026-06-17 follow-up fix (commit `80bb05b`): fold, don't drop.** The first cut *discarded* reasoning when thinking was off. That broke Qwen in the STREAMING path: the `qwen3` parser routes markerless thinking-off output (no `<think>` tags) to `reasoning`, so discarding it emptied the response entirely (`ha-qwen-moe` / `ha-llm` returned `''`). gemma was unaffected because its prefill markers delimit the answer into `content`. The fix folds `reasoning` into `content` instead of dropping it (in both `stream_chat_completion` and `_extract_reasoning_and_tool_calls`), recovering Qwen markerless text while remaining a no-op for gemma. Lesson: thinking-off output is not always markerless — the parser's content/reasoning split is model-specific, so never assume "thinking off ⇒ no reasoning field".

**Safe across the lineup:** for models whose thinking-off output has no markers (Qwen `<think>` family, plain models), `extract_reasoning` returns the content unchanged, so running it is a no-op on content; only the now-suppressed reasoning differs. This makes gemma-4 (and any channel/prefill-style template) usable with thinking on **and** off — e.g. the HA `ha-gemma` route.

**Upstreaming:** candidate — the skip-when-disabled optimization is incorrect for any template that prefills a reasoning frame; running the parser and dropping reasoning is the correct general behavior.

> **2026-07-07 follow-up (patch #47): Anthropic-messages + Responses STREAMING paths.** This patch only fixed the non-stream and chat-completion-streaming paths; `_stream_anthropic_messages` and `_stream_responses_request` kept their `not _thinking_disabled(...)` gates, so gemma-4/gpt-oss markers still leaked there when thinking was off. Closed by patch #47 (see below) using upstream #610's latch design rather than this patch's fold (those two paths route reasoning-branch deltas past the tool parser, so an unconditional always-run would have broken thinking-off tool streaming).

---

## 28. `fix(llm): realize lazy init-time arrays on the load thread (gpt-oss serialized-route stream crash)`

**Files:** `vllm_mlx/models/llm.py` (`MLXLanguageModel.load`), `vllm_mlx/models/mllm.py` (`MLXMultimodalLM.load`)

**Symptom:** every `/v1/chat/completions` to **gpt-oss-20b-MXFP4-Q4** returned HTTP 500. Traceback bottomed out in mlx-lm's `generate_step` at `mx.eval([c.state for c in prompt_cache])` with `RuntimeError: There is no Stream(gpu, 1) in current thread`. Surfaced while deploying the `0dd1157`/v0.4.0 rebase, but **pre-existing** — independent of that rebase (worker-thread generation code byte-identical) and independent of upstream #581 harmony rendering (crashed identically on the no-harmony fallback path and with `VLLM_MLX_DISABLE_SYSTEM_KV=1`).

**Root cause:** MLX lazy graphs are tagged to the stream of the thread that *recorded* them, and (mlx-lm >= 0.31) generation runs on a SimpleEngine serialized **worker thread** (`_run_blocking_serialized` → `to_thread`), not the load thread. gpt-oss's attention **`sinks = mx.zeros((num_heads,))`** (`mlx_lm/models/gpt_oss.py`) is an *init-time* array created on the load thread and left lazy; the first worker-thread forward evaluates it off its home thread and dies. Qwen3.5/3.6 have no such init-time buffer (rope is computed per forward), so they never hit it — which is why only gpt-oss broke. Reproduced in isolation: a worker-thread `stream_generate` crashes before any realize and **succeeds after** `mx.eval`-ing the model's module arrays on the load thread.

This is the same class of bug as the gemma-4 RoPE crash — fixed for the VLM→text route by patch #21's warmup + upstream #614's module-walk realize in `build_text_model`. Plain `mlx_lm.load` models (gpt-oss et al.) never went through that path and so were unprotected.

**Fix:** after `load_model_with_fallback`, walk `self.model.modules()` and `mx.eval` every `mx.array` value — realizing all init-time arrays on the load thread before any worker forward. Mirrors the #614 block. Harmless no-op for models whose arrays are already realized (verified: full suite 2293 passed / 29 skipped unchanged; Qwen unaffected).

**Defensive parity (same patch):** `MLXMultimodalLM.load()` (the mlx-vlm path) gets the identical realize. Its multimodal generation runs on the *same* `to_thread` serialized worker (`_run_blocking_serialized`), so a future mlx-vlm model with a lazy init buffer would crash the same way. Current VLMs don't trip it — verified live that the guard doesn't regress them: GLM-4.6V vision (`"A yellow circle."` on a synthetic probe) and the VLM text route both return `finish_reason=stop`. The guard keeps both load paths symmetric with the LLM path. (The MLLM *text* route was already covered separately by `build_text_model`'s #614/#21 realize.)

**Verified live on the Studio:** gpt-oss-20b returns clean completions on both the fallback path and the `#581` harmony-rendering path (`openai-harmony` installed) — `finish_reason=stop`. Investigated and **rejected** a `mlx_streams.py` change: with mlx-lm >= 0.31 `generation_stream` is already a cross-thread-safe `ThreadLocalStream`, so `bind_generation_streams` was not the culprit; the realize is the whole fix.

**Upstreaming:** candidate — mlx-lm's own `generate` realizes nothing at load time, so any embedding host that generates off the load thread is exposed; a load-time realize (or lazy-array warmup) belongs upstream.

---

## 29. `patch: batched-lazy-realize` — realize lazy init-time arrays on the batched LLM load path

**Files:** `vllm_mlx/lazy_realize.py` (new), `vllm_mlx/engine/batched.py`, `vllm_mlx/models/llm.py`, `vllm_mlx/models/mllm.py`, `tests/test_lazy_realize.py` (new)

First of the **BatchedEngine parity series (#29–#33)** toward parallel-request serving. The gate that unblocked the series: a 2026-07-02 spike on `Qwen3.5-0.8B-8bit` (same qwen3_5 hybrid family as the production 27B/35B) proved mlx-lm 0.31.3's `BatchGenerator` merges a **snapshot-restored mid-sequence hybrid cache** (attention KV at offset p>0 + recurrent `ArraysCache` state, round-tripped through `classify_layers`/`apply_snapshot_states`) **bit-identically** into a concurrent batch — including insertion mid-flight into an already-decoding batch (9/9 rows identical to single-stream references, T=0). That closes the `continuous-batching-hybrid-caching.md` doc's last open item (D, concurrent recurrent-merge validation).

**This patch:** BatchedEngine's LLM path loads via `load_model_with_fallback` on the event-loop thread (the issue-#407 inline load) but steps the model on the engine-core executor thread. Patch #28's realize only covered `MLXLanguageModel`/`MLXMultimodalLM`, both bypassed here — so a gpt-oss-style lazy init-time array (attention `sinks`) makes the **first batched step** die with "There is no Stream(gpu, N) in current thread", and the engine limps through `engine_core`'s stream-error self-heal (`_is_stream_thread_error` → model-thread stepping + cache recovery) instead of starting clean.

Fix: extract #28's module-walk `mx.eval` into fork-owned `vllm_mlx/lazy_realize.py::realize_module_arrays` and call it in `_prepare_llm_model` immediately after load (before `apply_compile`). `models/llm.py` / `models/mllm.py` now delegate to the helper — pure code motion there, and it shrinks our diff in those upstream-owned files (same containment rationale as #18).

**Verified:** 3 new tests (cross-thread evaluability of a private lazy buffer after the direct call; no-`modules()` no-op; `_prepare_llm_model` wiring end-to-end with a monkeypatched loader). Engine suites green.

**Upstreaming:** pairs with #28's candidate — the batched LLM load path is upstream's own gap; the self-heal in `engine_core` masks rather than prevents it.

---

## 30. `patch: batched-text-only` — thread `--text-only` into BatchedEngine

**Files:** `vllm_mlx/engine/batched.py`, `vllm_mlx/server.py`, `tests/test_batched_engine_mllm_config.py`

BatchedEngine parity series (#29–#33). `force_text_only` previously reached only the SimpleEngine constructor (`server.py`); under `--continuous-batching` the flag was silently ignored and any checkpoint that classifies MLLM (vision weights present — Qwen3.6-27B, gemma-4) routed **all** requests, text included, through `MLLMScheduler`/`MLLMBatchGenerator`. BatchedEngine has no per-request text split and no `build_text_model` route, so that path forfeits the LLM scheduler (worker-thread stepping, the prefix cache the #33 system-KV port targets, per-sequence `caches=` injection).

Fix: `BatchedEngine.__init__` takes `force_text_only` with SimpleEngine's exact precedence — `(force_mllm or is_mllm_model(...)) and not force_text_only` — and `server.py` forwards it in the batched branch. With the flag, the model loads via `load_model_with_fallback` (mlx_lm `strict=False` discards `vision_tower.*`) and text serves on the LLM scheduler.

**Verified:** routing unit test (auto-detect / text-only / text-only-beats-force-mllm / force-mllm). Suite file green.

**Upstreaming:** trivial parity fix, PR-worthy alongside the flag's existing SimpleEngine documentation.

---

## 31. `patch: batched-dry-sampler` — DRY rides the batched per-sequence processor chain

**Files:** `vllm_mlx/engine/batched.py`, `tests/test_batched_dry.py` (new)

BatchedEngine parity series (#29–#33). The `dry_*` request fields (patch #22) reached `BatchedEngine.chat`/`stream_chat` in `**kwargs` and **silently vanished** — never popped into `SamplingParams`, never forwarded to either scheduler. mlx-lm's `BatchGenerator.insert()` already takes per-sequence `logits_processors` and applies each row's chain to that row's logit slice, and the LLM scheduler already threads `sampling_params.logits_processors` through (`scheduler.py` `_schedule_waiting`); the MLLM scheduler carries per-request processors too. Only the pop-and-build was missing.

Fix: `_merge_dry_processor(kwargs)` in `batched.py` pops the `dry_*` kwargs + external `logits_processors` once, before the MLLM/LLM branch in `generate()`/`stream_generate()` (which `chat`/`stream_chat` delegate to), builds `DRYLogitsProcessor` via the same `build_dry_processor` env-default resolution as SimpleEngine, and passes the merged list to both branches. One fresh processor instance per request = per-sequence state isolation in the batch.

Two behavior notes: (a) the scheduler passes no `all_tokens` into `insert()`, so the batched token context contains only *generated* tokens — DRY's generation-only matching (the 2026-06-12 incident fix) holds by construction; (b) the batched MTP patches (`patches/qwen3_next_mtp.py`/`qwen3_5_mtp.py`) never run logits processors during draft acceptance (verified by grep), so DRY + `--enable-mtp` on this engine would be silently bypassed — same "don't combine" guidance as SimpleEngine, now noted in the helper docstring.

**Verified:** 6 new tests pinning all four entry paths (LLM/MLLM × generate/stream) plus off-by-default and external-processor coexistence. DRY + engine suites green.

**Upstreaming:** rides with #22 if that ever goes; the helper is fork-shaped (env defaults).

---

## 32. `patch: batched-stop-strings` — enforce stop strings under `--continuous-batching`

**Files:** `vllm_mlx/stop_strings.py` (new), `vllm_mlx/engine/batched.py`, `tests/test_batched_stop_strings.py` (new)

BatchedEngine parity series (#29–#33). The batched schedulers only honor stop **token ids** (`sampling_params.stop_token_ids` → `BatchGenerator` stop machinery); `sampling_params.stop` — where the server puts API stop params AND tool-parser stop strings (`server.py` merges both into `chat_kwargs["stop"]`) — was **never read** on either batched path. Under `--continuous-batching`, stop strings silently ran through to `max_tokens`.

Fix: fork-owned `vllm_mlx/stop_strings.py` with two helpers, wired at the engine layer in `batched.py` (all four paths: LLM/MLLM × generate/stream):

- `StopStringScanner` (streaming): bounded-tail scan — patch #17's discipline, O(len(new_text)) per chunk, `max(len(stop))-1` chars carried across chunk boundaries. On a hit the final chunk is **cut at the earliest match start** and the underlying request is aborted via `abort_request` (frees the batch slot instead of decoding to `max_tokens`). This is deliberately *stricter* than SimpleEngine, which finishes at chunk granularity and can leak stop text into the last chunk — the cut matches OpenAI semantics (stop sequence not returned).
- `truncate_at_stop` (non-stream): earliest-match truncation of the complete text. Runs **before** `clean_output_text` — stop strings are frequently special tokens (`<|im_end|>`) that cleaning strips, which would blind the scan (caught by the test suite during development).

Residual gap (documented, not a regression): text preceding a stop match that was already emitted in an *earlier* chunk cannot be unsent; stop markers are normally single tokens so the window is one chunk.

**Verified:** 9 new tests — scanner unit level (within-chunk / spanning-chunks / single-char / inactive), earliest-of-multiple truncation, and wiring level (stream cut + abort called + post-stop chunk suppressed; passthrough when no stop; non-stream truncation; both LLM and MLLM branches). Batched suites green.

**Upstreaming:** strong candidate — upstream's batched path has the same hole; the helper module is dependency-free.

---

## 33. `patch: batched-per-request-sampling` — per-request samplers on the batched LLM path

**Files:** `vllm_mlx/scheduler.py`, `tests/test_batched_per_request_sampling.py` (new)

BatchedEngine parity series (#29–#33). The LLM scheduler built ONE `make_sampler(temp, top_p, min_p)` per `BatchGenerator` from the **first** request's params: `top_k` was dropped entirely, `presence_penalty` never became a processor, and a request whose params differed from the running batch either sampled with stale settings (mid-batch) or forced a generator recreation (idle). mlx-lm's `BatchGenerator.insert()` accepts per-sequence `samplers=` and applies them row-wise (`generate.py` `_step` loops rows, falling back to the shared sampler only where a row has none).

Fix, in `_schedule_waiting`: build the request's own `make_sampler(temp, top_p, min_p, top_k)` and pass `samplers=[sampler]` on insert; convert `presence_penalty` to a `make_logits_processors(presence_penalty=…)` entry in the same per-request chain that already carried `repetition_penalty`. `_ensure_batch_generator`'s recreate-when-idle dance is kept (it still refreshes the fallback sampler + stop tokens, and a test pins the close-on-replace discipline), but its mid-batch warning is rewritten — per-request samplers now apply immediately regardless.

**Residual gap (documented):** per-request `stop_token_ids` still bake into the generator at creation (both before and after this patch — recreation only triggers on sampler-param changes). A per-sequence `SequenceStateMachine` on insert would close it; deferred since stop ids are constant per deployment (tokenizer EOS + parser). Note the per-row sampler loop in mlx-lm is Python-level — negligible at our `max_num_seqs`, worth knowing at 32+.

**Verified:** 3 new tests (sampler kwargs incl. top_k captured + `samplers=` on insert; presence_penalty→processor; empty-chain default preserved). Scheduler suites green.

**Upstreaming:** strong candidate — upstream's batched path drops `top_k`/`presence_penalty` today.

---

## 34. `patch: batched-system-kv` — hybrid-safe checkpoint prefix cache for the batched LLM scheduler

**Files:** `vllm_mlx/batched_system_kv.py` (new), `vllm_mlx/scheduler.py`, `tests/test_batched_system_kv.py` (new)

The **item-B port** from `docs/fork/continuous-batching-hybrid-caching.md`, closing the "batching forfeits our cache" objection. The default batched prefix cache (`MemoryAwarePrefixCache`) gets **zero hits on hybrids** — its supersequence/LCP paths need rewind, recurrent `ArraysCache` state can't rewind, and the `has_non_trimmable` gates correctly skip — so every Qwen3.5/3.6-class request under `--continuous-batching` paid full prefill (measured 2026-05-09: 4 identical 7.7K-token requests → `hits=0 misses=4`).

**Design** — reuses the engine-agnostic checkpoint engine (`system_kv.py`, #19/#21) unchanged:

- *Capture:* `_schedule_waiting` inserts via `insert_segments` with the prompt split at `VLLM_MLX_BATCHED_KV_CKPT_INTERVAL` (default 2048) boundaries; the generator stops exactly there. `step()` watches `end_of_segment` prompt responses and `_capture_hybrid_checkpoints` extracts the row (`BatchGenerator.extract_cache`, same executor thread), keeps only the recurrent-layer states (`capture_checkpoint_states`, eval'd off the batch views), and appends to the request's ladder (`append_checkpoint`, geometric thinning). mlx-lm's own last-token split means every insert also yields a free checkpoint at prompt-boundary−1 — exactly what an identical re-send needs.
- *Store:* on finish, the full snapshot (state+meta+`classify_layers` kinds) + the ladder become an LRU entry (`VLLM_MLX_SYSTEM_KV_SLOTS`=4, `VLLM_MLX_SYSTEM_KV_RAM_MB` budget, same envs as the SimpleEngine stack). **Identical-token chains replace their older entry with ladders merged** — otherwise an exact re-send (which prefills only the kickoff token) stores a duplicate whose one checkpoint sits above the usable cap and shadows the rich original in the LCP scan (found by the e2e concurrent scenario, not by unit tests).
- *Fetch (`add_request`):* token LCP over entries → `select_restore_pos` (nearest checkpoint ≤ divergence; attention KV slices to any position; `d == donor_len` fast path for pure extensions) → `build_partial_restore_states` → fresh `make_prompt_cache` + `apply_snapshot_states` → `request.prompt_cache`/`remaining_tokens`, flowing into `BatchGenerator.insert(caches=…)` per the seam. **A hit seeds the new request's ladder with the donor's checkpoints ≤ restore-pos** — the restored request continues the same chain, so its eventual entry stays divergence-restorable.
- *Off by default*, enabled per-model via `VLLM_MLX_BATCHED_SYSTEM_KV=1`; when active it **replaces** the memory-aware cache on this scheduler (double-storing wastes RAM; the replaced paths were hybrid-dead anyway). Stats surface under the existing `system_kv_cache` key — `/v1/status` + Prometheus pick them up with zero changes (#7/#17 plumbing).

**Verified (2026-07-02, M1 Pro, real `Qwen3.5-0.8B-8bit` — same qwen3_5 hybrid family as the production 27B/35B):**
- *Gate spike* (recorded under #29): snapshot-restored mid-sequence hybrid caches merge **bit-identically** into concurrent batches in mlx-lm 0.31.3, incl. mid-flight insertion (9/9 rows, T=0).
- *End-to-end against the real Scheduler+BatchGenerator:* cold MISS→store; identical re-send **HIT at N−1** (599/600 saved); divergent chain (shared 450) **partial HIT** at the 256-token checkpoint; **two restored requests decoding concurrently in one batch** — all outputs byte-identical to a cache-disabled control run.
- 20 unit/wiring tests (real `KVCache`+`ArraysCache` slice/apply semantics; ladder inheritance; duplicate-chain merge; LRU eviction; floor; pure-attention any-position restore; cross-thread-realized fetch; scheduler init/fetch/insert_segments/capture/store/stats hooks). Full suite green.
- **Studio A/B finding (2026-07-02, real 27B):** the first live run exposed a cross-thread hazard the single-threaded dev e2e could not see — `fetch()` (event-loop thread) sliced trim-layer KV **lazily**; the first executor-thread step evaluated the slices and hit the MLX stream/thread mismatch (patch #28's crash class), which `engine_core` self-healed by switching to model-thread stepping while the request **silently re-prefilled cold** (32 s "warm" re-send despite a logged restore; divergent restores then worked only because stepping had moved to the model thread). Fix folded in: `fetch()` now `mx.eval`s the restored states on its own thread before handing them over — concrete buffers cross threads safely, and the restored copy detaches from the donor snapshot. Fourth instance of this class in the fork (#21/#28/#29/#34): **any MLX arrays created on one thread and consumed on another must be realized on the creating thread.**
- **Second live finding (gpt-oss batched smoke, same day):** sliding-window models (gpt-oss, gemma text) carry `RotatingKVCache` — ckpt-class like recurrent layers but with **tuple** states, and `capture_segment`'s realize loop only unpacked **lists** (deltanet `ArraysCache`). Rotating checkpoint states stayed lazy on the executor stream; `fetch`'s cross-thread eval then raised "no Stream(gpu, 2)" — streaming requests died pre-first-token, non-stream 500'd, and only on the long-prompt shape (short prompts stayed under `partial_min`, so fetch never ran). One-line fix (`isinstance(st, (list, tuple))`, matching `store()`); regression test with real `RotatingKVCache` round-trip + cross-thread eval.

**Not in v1 (deliberate):** no SSD tier (the batched `ssd_cache.py` cold tier stays memory-aware-only; our `system_kv_ssd.py` store is SimpleEngine-wired), no grow-on-HIT re-store of unfinished chains (entries only at request end), completion-region checkpoints (ladder covers prefill positions; divergence inside a prior completion restores at the last prompt-side checkpoint). Each is an incremental follow-up if the Studio A/B shows the gap matters.

**Deployment intent:** Studio A/B behind the env on the 27B route with `--continuous-batching --text-only` (#30) before any llama-swap change; SimpleEngine + system-KV remains the default until concurrent traffic is routine ([[speculative-decoding-dead-on-mseries]] measured the ~1.2× aggregate ceiling — this port buys *non-blocking concurrency*, not throughput).

**Upstreaming:** the strongest batched-path candidate — upstream has no hybrid prefix-cache story at all; the module is self-contained and the scheduler hooks are ~60 lines.

---

## 35. `patch: batched-kv-prompt-boundary-store` — abort resilience for the batched cache

**Files:** `vllm_mlx/batched_system_kv.py`, `vllm_mlx/scheduler.py`, `tests/test_batched_system_kv.py`, `tests/test_batched_system_kv_threading.py`

Patch #34 stored entries only at request **end** — an aborted request (client disconnects and agent cancels are routine in opencode) lost its entire prompt prefill: the pending ladder was discarded and no entry existed. Now the scheduler's `end_of_prompt` capture (where the row's cache is already being extracted for the boundary checkpoint) also calls `store_prompt_boundary`: the full prompt-position snapshot becomes an entry **mid-request**, so a cancel after prefill still leaves a warm prefix.

Mechanics: the boundary store *copies* the pending ladder (generation continues; the final `store` still owns it). Entry insertion is generalized to **prefix subsumption**: a new entry absorbs every existing entry whose tokens are a (proper or equal) prefix of its chain — ladders merge in (same token chain ⇒ checkpoint states valid), subsumed entries drop. That covers both the old identical-re-send dedup case and the boundary entry being replaced by its own finished chain (steady state stays one entry per chain). Guard: skipped when the request added `< partial_min` new tokens beyond its restored prefix (a near-full re-send would only duplicate the donor). Runs on the executor thread — the realize contract from #34's live findings holds by construction, and the cross-thread harness pins it.

**Verified:** 4 new unit tests (ladder kept + absorbed-on-finish; aborted chain served; below-floor skip; wiring at `end_of_prompt` incl. not-called on mid-segment responses) + a threaded lifecycle test (boundary store on the stream-bound executor, abort, fetch on main, consume on executor). Suite green. New `boundary_stores` counter in `system_kv_cache` stats.

**Upstreaming:** rides with #34.

---

## 36. `patch: batched-kv-ssd-tier` — the batched cache survives restarts and model swaps

**Files:** `vllm_mlx/batched_system_kv.py`, `vllm_mlx/scheduler.py`, `tests/test_batched_system_kv.py`, `tests/test_batched_system_kv_threading.py`

Patch #34's cache was RAM-only: every llama-swap TTL eviction, model swap, or restart threw away all warm entries and the next request paid a full cold prefill (~32 s on the 27B) — the exact gap patch #16 closed for SimpleEngine (26–28× faster recovery). This wires the **same store module** (`system_kv_ssd.SystemKVSSDStore` — MLX-native safetensors, dtype-exact bf16, SQLite prefix index, checkpoint format v3, defer-until-idle writer, reconcile-on-start, #25 hardening) into `BatchedSystemKV`:

- *Spill:* write-through on every entry insert — full chains AND #35's prompt-boundary entries (abort resilience now holds **across restarts**). The post-subsumption entry spills, so the richest merged ladder is what persists.
- *Promote:* two-stage, mirroring the scheduler's existing `ssd_pending` pattern so **blob I/O never touches the event loop** — `check_ssd` in `add_request` is index-only (SQLite + tiny json; full-prefix via `lookup_prefix`, divergent via `lookup_shared`), then `_try_promote_hybrid_ssd_pending` in `_schedule_waiting` (executor thread) does `read_entry` → RAM entry → normal `fetch` restore. `read_entry` realizes loaded arrays on the calling thread, so the cross-thread realize contract holds by construction — pinned by a threaded lifecycle test (spill on executor → restart → promote on executor → fetch on main → consume on executor).
- *Config:* same envs as SimpleEngine (`VLLM_MLX_SSD_SYSTEM_KV_DIR`/`_GB`) — one llama-swap env block serves either engine. Per-model subdir is `batched-<slug>` (tokenizer-derived), deliberately distinct from SimpleEngine's model-name subdir: the store is single-writer and the two engines must never share a directory. `idle_check` = scheduler-running probe (heavy spills wait for gaps between generations, the 2026-06-12 lesson). Writer closes on scheduler `reset()`/`deep_reset()` (shutdown path only — cache-error recovery doesn't reset, verified).

**Verified:** 4 SSD unit tests (restart round-trip bit-exact incl. recurrent state; divergent shared-prefix promote restoring at a checkpoint; boundary-entry restart resilience; env-off no-op), 3 scheduler wiring tests (miss→`ssd_pending` marker; promote→restore fields; failed-promote→cold fallback with no fetch), 1 threaded lifecycle test. Full suite 2356 passed / 0 failed.

**Upstreaming:** rides with #34/#35; the store module itself is unchanged.

---

## 37. `patch: batched-kv-grow-on-hit` — segmented snapshots kill the per-turn O(context) store copy

**Files:** `vllm_mlx/batched_system_kv.py`, `tests/test_batched_system_kv.py`, `tests/test_batched_system_kv_threading.py`

The last economic gap vs SimpleEngine: its grow-on-HIT re-snapshot is reference-rebinding (~free), while #34 stored a **full materialized copy of the whole chain at every request end** — multi-GB per turn at deep context (an 80K-token 27B chain ≈ 5 GB of memcpy + transient double-residency per turn, plus the same again for the boundary store and the SSD re-serialize).

**Design — segment lists.** Trim-layer (plain KV) entry state becomes a list of `(keys, values)` segments; ckpt-class layers (recurrent/rotating — fixed-size) copy whole as before. `fetch` records the donor entry per request (`_restore_source`); `store`/`store_prompt_boundary` then build the new entry as **donor segments by reference + one O(delta) evaluated slice** of the finished row (`_build_snapshot`). The boundary→final sequence cascades the linkage (the boundary entry absorbs the donor and becomes the final store's donor), so the original cold arrays flow through a whole session untouched — #35's prefix subsumption becomes literal segment reuse. Restore assembles `[:pos]` with whole-segment references + one lazy concat (`_slice_segments`), evaluated on the fetch thread as before — same single materialization the unsegmented slice paid, and the pure-extension single-segment case now passes donor arrays through zero-copy. Segment lists consolidate to one array past 16 pieces (one O(chain) concat per ~16 turns, amortized). **Grown entries skip the SSD re-spill** — SimpleEngine's policy (#16): a restart promotes the stored prefix and re-grows cheaply.

Bounds honesty: a *divergent* grow from a single-segment (cold) donor slices that segment at the divergence — an O(common-prefix) copy once; thereafter the chain is segmented and subsequent grows are O(delta). Budget accounting counts shared segments in full for every holder (conservative overcount → earlier eviction, the safe direction). Token-identical prefixes guarantee state validity for reuse (KV at position i is a function of the token prefix only), which also keeps the grow correct when a restored insert had to retry cacheless.

**Verified:** 4 new unit tests (donor arrays shared **by identity** + O(delta) tail segment; divergent grow reuses exactly the common prefix with restore values equal to a straight-stored control across the segment seam; boundary→final cascade preserves the original array through two grows; grown entries don't re-spill) + a threaded lifecycle test (grow on the executor, seam restore consumed cross-thread). Real-model e2e (0.8B) byte-identical through re-send/divergent/concurrent grow paths. Full suite 2362 passed / 0 failed. New `grown_stores` stats counter.

**Upstreaming:** rides with the #34–#36 series.

---

## 38. `refactor: scheduler-seam extraction` + upstreaming branches + gemma verification (hygiene round)

**Files:** `vllm_mlx/scheduler.py`, `vllm_mlx/batched_system_kv.py` (extraction); branches `fix/batched-stop-strings`, `fix/batched-per-request-sampling`, `feat/batched-system-kv` (upstreaming prep)

- **Scheduler-seam extraction (`0e7b298`)** — the #18 containment pattern applied to `scheduler.py`: the bodies of the fork's system-KV hooks (init, add_request fetch + SSD probe, ssd-pending promote, checkpoint capture + boundary store, cleanup store, segmented insert) moved into fork-owned `batched_system_kv.py`; scheduler keeps one-line delegators. **−139 net lines** from upstream's churniest batched file. Pure code motion: full suite green with zero test edits (the #18 oracle).
- **Upstreaming branches cut and pushed**, based on `upstream/main` (`0dd1157`), each with its feature tests passing against upstream code, ready the day PR access opens:
  - [`fix/batched-stop-strings`](https://github.com/TimotejLabsky/vllm-mlx/tree/fix/batched-stop-strings) — #32, 11 tests, zero fork leakage (verified no DRY/#31 references).
  - [`fix/batched-per-request-sampling`](https://github.com/TimotejLabsky/vllm-mlx/tree/fix/batched-per-request-sampling) — #33, 3 tests, fork-internal comments reworded.
  - [`feat/batched-system-kv`](https://github.com/TimotejLabsky/vllm-mlx/tree/feat/batched-system-kv) — the #34–#37 series as one assembled feature (checkpoint engine `system_kv.py`, SSD store `system_kv_ssd.py`, `ssd_cache.py` additive index methods, `batched_system_kv.py`, stream harness, thin scheduler seam) — **80 tests green on upstream+seam**.
- **Gemma sliding-window verified under batched** (closing the last unverified architecture): mlx-lm `gemma4_text.make_cache` uses `RotatingKVCache(keep=0)` — the merge-supported variant — and the live Studio smoke on `gemma-4-26B-A4B-it-qat-4bit` (`--continuous-batching --text-only` + cache env) passed: warm TTFT 82 ms, 66 tok/s, both concurrent requests restored, grow-on-HIT active, zero errors.

---

## 39. `patch: batched-flip-enablement` — co-batching guard, queue-cap 503, observability completion

**Files:** `vllm_mlx/batched_system_kv.py`, `vllm_mlx/scheduler.py`, `vllm_mlx/engine/batched.py`, `vllm_mlx/metrics.py`, `vllm_mlx/server.py`, `tests/test_batched_flip_enablement.py` (new)

The three safety rails identified for flipping a production route to `--continuous-batching` (batch-of-guards patch, #17 precedent). All inert by default.

- **Length-aware co-batching guard** (`VLLM_MLX_BATCHED_PAD_WASTE_MB`, 0 = off). mlx-lm's `BatchKVCache.merge` right-justifies every row to the longest chain in the batch, so admitting a short request beside an 80K-token chain transiently allocates ~5 GB of padded KV at 27B scale — on the box with the jetsam history. `should_defer_cobatch` (fork-owned seam) estimates waste = Σ(L_max−L_i) × bytes/token — the per-token footprint *learned from the newest cache entry* (≈200 KB/token on the 27B-4bit), so no per-model config — and defers admission (`appendleft` + break, FCFS preserved) while over budget: brief queueing instead of a memory spike. Inert on a cold cache (first request runs solo anyway); logs once per deferred request.
- **Queue-cap overload shedding** (`VLLM_MLX_BATCHED_MAX_QUEUE`, 0 = unbounded/upstream). `Scheduler.add_request` raises `EngineBusy` past the cap → the server's existing translation returns retryable 503s on non-stream paths, and a new `BatchedEngine.raise_if_serialized_busy` lets the server's **pre-stream probe** (the same `getattr` seam SimpleEngine's #15 admission uses) reject streaming requests before SSE headers. `queue_cap`/`queue_rejections` in scheduler stats.
- **Observability completion:** `grown_stores` / `boundary_stores` / `ssd_promotes` become Prometheus gauges (`vllm_mlx_cache_*`, additive `metrics.py` block per the #7 precedent); `/v1/status` now carries the top-level `engine_type` bench-serve's `auto_detect_runtime` reads (both engines emit it in `get_stats`, the payload dropped it); the cache stats block carries `type: batched_system_kv` for the bench's cache label. Fixes the empty `Runtime: engine= cache=` provenance line in stored bench results.

**Verified:** 11 tests after the day-one incident fix (guard: inert-by-default / cold-cache / no-running, defers extreme mixes + logs once, admits similar lengths, scheduler FCFS defer wiring; cap: reject-over-capacity + counter, unbounded default, pre-stream probe raise/no-op **called with the server's positional request_id** + a signature-contract test over both engines). Live 503 + gauge checks in the deploy revalidation.

> **Day-one canary incident (2026-07-02, fixed same day, folded into this patch):** the pre-stream probe shipped as `raise_if_serialized_busy(self)` but the server calls `probe(request_id)` (SimpleEngine's signature) — the TypeError became a **500 on every streaming request** while non-stream worked, so the first real opencode session against the flipped route failed entirely. Two process lessons encoded: (1) the probe's calling convention is a cross-engine CONTRACT — now pinned by a signature test over both engines, and the unit tests call it the way the server does; (2) the #39 revalidation had actually hit this (the A/B's streaming scenario failed) but the result was read by grepping for expected lines instead of checking the script's exit code — the failure was invisible. Revalidations now assert exit codes.

**Deployment intent (the canary flip config):** `--continuous-batching --text-only --max-num-seqs 3` + `VLLM_MLX_BATCHED_SYSTEM_KV=1`, `VLLM_MLX_SYSTEM_KV_RAM_MB=6144`, `VLLM_MLX_BATCHED_PAD_WASTE_MB=4096`, `VLLM_MLX_BATCHED_MAX_QUEUE=8`, SSD envs as deployed.

**Upstreaming:** the queue cap and the status `engine_type` field are clean candidates; the guard is fork-shaped (depends on the #34 cache for its bytes/token estimate).

---

## 40. `patch: batched-dynamic-concurrency` — seats float on a KV-byte budget, not a fixed count

**Files:** `vllm_mlx/batched_system_kv.py`, `vllm_mlx/metrics.py`, `tests/test_batched_flip_enablement.py`

`--max-num-seqs` is a crude proxy for the real constraint: three deep-context sequences are ~15 GB of padded KV while eight short ones are ~2 GB. This extends #39's admission gate into three independent, env-gated checks (any one defers; solo requests are never deferred, so progress is guaranteed; all inert by default):

1. **Pad waste** (#39, unchanged): Σ(L_max−L_i) × bytes/token vs `VLLM_MLX_BATCHED_PAD_WASTE_MB` — the mixing penalty.
2. **Total padded-KV budget** (`VLLM_MLX_BATCHED_KV_BUDGET_MB`): (B+1) × L_max × bytes/token vs the budget — **the dynamic max-num-seqs**. Effective concurrency floats on the live request mix: deep contexts serialize themselves, short ones batch up to the hard `--max-num-seqs` cap (which becomes a generous upper bound, e.g. 8, instead of the safety limit).
3. **Memory watermark** (`VLLM_MLX_BATCHED_MEM_WATERMARK_PCT`): ground-truth backstop — defer while `mx.get_active_memory()` exceeds the percentage of the device's recommended working set. Works on a cold cache (no bytes/token needed) and catches pressure the estimates can't see (spill queue backlog, cache entries, other processes' unified-memory share).

Checks 1–2 use the bytes/token footprint learned from the newest cache entry (≈200 KB/token on the 27B-4bit). New `admission_deferrals` counter + `vllm_mlx_cache_admission_deferrals` gauge for the soak.

**Verified:** 6 new tests (budget defers over-total / floats seats upward on short contexts / inert by default; watermark defers above and admits below, cold-cache capable; counter + stats). Full suite 2375 passed / 0 failed. Live validation in the deploy revalidation (budget sized to force 2-seat serialization of 4 concurrent 5.4K requests, then floating back up).

**Canary flip config (updated):** `--continuous-batching --text-only --max-num-seqs 8` + `VLLM_MLX_BATCHED_SYSTEM_KV=1`, `VLLM_MLX_SYSTEM_KV_RAM_MB=6144`, `VLLM_MLX_BATCHED_KV_BUDGET_MB=8192`, `VLLM_MLX_BATCHED_PAD_WASTE_MB=4096`, `VLLM_MLX_BATCHED_MEM_WATERMARK_PCT=85`, `VLLM_MLX_BATCHED_MAX_QUEUE=8`, SSD envs as deployed.

**Upstreaming:** rides with the #34-series branch; the watermark check is the most upstream-general piece.

---

## 41. `patch: embedding-truncation-from-config` — cherry-pick of upstream #626 — **RETIRED (in base as of `5021350`)**

> **RETIRED on the 2026-08-17 rebase.** Upstream #626 merged as `d7bfad0` (superset) and #695 (`324a98e`) adds an operator-configurable ceiling superseding our `MAX_LENGTH_CAP=8192`. Section kept for history.

**Files:** `vllm_mlx/utils/truncation.py` (new), `vllm_mlx/embedding.py`, `vllm_mlx/rerank.py`, `vllm_mlx/utils/__init__.py`, `tests/test_truncation.py` (new), `tests/test_embeddings.py`, `tests/test_rerank.py`

Cherry-picks upstream open PR [#626](https://github.com/waybarrios/vllm-mlx/pull/626) (brandy975). `EmbeddingEngine.embed()` hard-coded `max_length=512` with `truncation=True` — **every embedding request for Qwen3-Embedding-4B (native 32k) was silently truncated at 512 tokens**, degrading all RAG embeddings on the exact `--embedding-model` path we deploy. The PR adds `resolve_max_length(config, tokenizer, *, cap, default)`: `config.max_position_embeddings` → `tokenizer.model_max_length` → default 512, clamped to `cap=8192`, with bool/int/≤0/HF-1e30-sentinel guards. Same fix wired into the reranker (which we don't currently serve — harmless).

**Deployment note:** the effective embedding window becomes **8192, not 32k** (the PR's cap). Chunks between 8k and 32k tokens still truncate; irrelevant for our RAG chunk sizes. `padding=True` pads to the longest actual sequence in the batch, so short inputs cost nothing extra.

**Conflict surface:** zero — `embedding.py`/`rerank.py`/`utils/__init__.py` carried no fork patches (verified byte-identical to upstream's "before" side).

**Status:** TEMPORARY cherry-pick — **retire on the next rebase past upstream #626** if/when it merges (MERGEABLE, no reviews yet as of 2026-07-07).

---

## 42. `fix(mistral-parser): parse the [ARGS]-marker tool format` — cherry-pick of upstream #631 — **RETIRED (in base as of `b998776`)**

> **RETIRED on the 2026-08-10 rebase.** Upstream `57e91a9` (#631) merged into the base. Our cherry-pick did **not** auto-drop: the PR gained review hardening after we took it (head `98d4f83`), so upstream's merged version is a strict superset. Ours was dropped explicitly and `mistral_tool_parser.py` is now byte-identical to `upstream/main`. Net gain over what we carried: JSON-string-aware call splitting (closes a marker-in-arguments call-forging vector), tool-name validation, `[ARGS]`-vs-`{` boundary ordering, name-buffer overflow flush, malformed-args rejection, and multi-call streaming — which also **closes the known `id` limitation recorded below**. Section kept for history.

**Files:** `vllm_mlx/tool_parsers/mistral_tool_parser.py`, `tests/test_tool_parsers.py`

Cherry-picks upstream open PR [#631](https://github.com/waybarrios/vllm-mlx/pull/631) (mabaeyens). Dec-2025 Mistral tokenizers (Ministral 3, **Devstral Small 2** — which we serve with `--tool-call-parser mistral`) emit `[TOOL_CALLS]name[ARGS]{json}`. The parser had no `[ARGS]` awareness: non-streaming parsed the function name as `get_weather[ARGS]` (matches no tool → call dropped); streaming re-classified deltas by leading punctuation and appended JSON fragments to the name. **Devstral Small 2 tool calling was fully broken on our tree.** The fix adds an `[ARGS]`-gated branch (older `[TOOL_CALLS]name{...}` and JSON-array formats untouched) plus persistent `_args_started`/`_name_buffer` streaming state with a `reset()` override chaining `super().reset()` (framework calls `reset()` at stream start — no cross-request leak). Mistral-Small-3.2-2506 predates the marker and is unaffected.

**Known pre-existing limitation (not introduced here):** the streamed tool-call `id` may be omitted on the first delta when the name spans multiple deltas before `[ARGS]`.

**Conflict surface:** zero — no fork patches touch `mistral_tool_parser.py`.

**Status:** ~~TEMPORARY cherry-pick — retire on the next rebase past upstream #631~~ — **DONE: retired on the 2026-08-10 rebase** (#631 merged as `57e91a9` 2026-08-03). See the retirement note at the top of this section.

---

## 43. `fix(gpt-oss): plumb harmony tool calls through to response` — cherry-pick of upstream #562 — **RETIRED (in base as of `b998776`)**

> **RETIRED on the 2026-08-10 rebase.** Upstream `b998776` (#562) merged into the base. As with #42 it did **not** auto-drop — the merged version is a superset of the `98d4f83` head we took. Ours was dropped explicitly and `harmony_tool_parser.py` is now byte-identical to `upstream/main`. Net gain: `<|channel|>` added as a pattern terminator (arguments can no longer glue into a later channel), streaming dedup by (name, arguments) with a `reset()` override, and block completion on the final-channel transition rather than only `<|call|>`. **Two carry-forwards:** (1) the server.py hand-merge below still applies, except upstream now hands the parser `_strip_harmony_analysis_blocks(output_text)` instead of raw `output_text` — patch #27's fold block sits after it exactly as before; (2) the `api/utils.py` `clean_output_text` bypass is **not** in upstream's merged design and was **not** re-applied — verified unnecessary (our `api/utils.py` has no harmony divergence from upstream and upstream's new `test_api_utils.py` passes). Section kept for history.

**Files:** `vllm_mlx/server.py`, `vllm_mlx/tool_parsers/harmony_tool_parser.py`, `vllm_mlx/api/utils.py`, `tests/test_harmony_parsers.py`, `tests/test_server.py`

Cherry-picks upstream open PR [#562](https://github.com/waybarrios/vllm-mlx/pull/562) (CBribiescas, head `98d4f83` incl. the owner-review fix). **gpt-oss-20b tool calling was broken on our tree** — `--tool-call-parser harmony` returned no `tool_calls`; arguments came back glued into `content` with `finish_reason: "stop"`. Two independent layers, both fixed:

1. **server.py `_extract_reasoning_and_tool_calls`:** when harmony reasoning was extracted but there was no `<|channel|>final` block (i.e. *every* gpt-oss tool call — the model jumps from analysis straight to `commentary to=functions.*`), the tool-parser input was blanked to `""`. Now preserves raw `output_text` for the parser, gated on `request.tools` (without tools the parser is skipped and raw harmony tokens would leak into content — the owner's flagged regression, fixed in `98d4f83`).
2. **harmony_tool_parser.py:** `_COMMENTARY_BLOCK_PATTERN` hard-required a `<|call|>` terminator, which is consumed as a stop sequence and never appears in `output.text`. Now also matches at EOS (named `terminator` group; `matched_at_eos` drops silently-truncated JSON instead of emitting raw-args garbage).

Plus a defensive `clean_output_text` bypass for commentary tool blocks in `api/utils.py` (load-bearing on the streaming-Responses/Anthropic paths).

**Hand-merge note:** the server.py hunk collided with patch #27's `if not allow_reasoning:` fold block (inserted right after the replaced line). Resolution: PR's tools-gated assignment first, #27's fold kept after it — they compose (when raw output is preserved, the fold's empty-content condition doesn't fire; with tools absent, #27 semantics unchanged).

**Conflict surface:** only that one server.py region; `harmony_tool_parser.py`/`api/utils.py` carried no fork patches.

**Status:** ~~TEMPORARY cherry-pick — retire on the next rebase past upstream #562~~ — **DONE: retired on the 2026-08-10 rebase** (#562 merged as `b998776` 2026-08-04). See the retirement note at the top of this section.

---

## 44. `patch: engine-core-idle-backoff` — cherry-pick of upstream #552 + abort symmetry — **RETIRED (in base as of `4b654c0`)**

**Files:** `vllm_mlx/engine_core.py`, `tests/test_engine_core_idle_polling.py` (new)

Cherry-picks upstream open PR [#552](https://github.com/waybarrios/vllm-mlx/pull/552) (Thump604) — the clean implementation of [Issue #508](https://github.com/waybarrios/vllm-mlx/issues/508) (adaptive idle polling) this file's future-work list was waiting for. The batched `_engine_loop` busy-waited at `step_interval` (~1 kHz) when the scheduler was empty — wasted CPU/power on the always-on Studio now that Qwen3.6-27B runs `--continuous-batching` in production. The PR adds `EngineConfig.idle_step_interval` (100 ms), an `asyncio.Event` set by `add_request()` and awaited via `_wait_for_idle_or_request()` — idle wakes immediately on new work, otherwise polls at 10 Hz instead of 1 kHz. The active-generation path is untouched.

**Two fork additions on top of the PR** (both from the owner's blocking review of #552, unaddressed upstream):
- `abort_request()` also sets the event (symmetry — an abort re-evaluates scheduler state promptly instead of finishing the backoff window).
- Real event-path tests: the PR's own tests only exercised the `_request_event = None` fallback; added `test_wait_for_idle_returns_immediately_when_event_fires` (event at 50 ms under a 5 s timeout must return <1 s and clear the event) and `test_abort_request_wakes_idle_engine_loop`.

**Conflict surface:** none — every hunk anchored verbatim; the fork's engine_core patches (worker-thread stepping, #29 stream self-heal) live in the `has_requests()` branch, orthogonal to the idle else-branch.

**Status:** TEMPORARY cherry-pick for the PR's portion — **retire on the next rebase past upstream #552** (collaborator-approved but owner requested tests+benchmarks and the author has been stale ~4 weeks; our two additions are exactly what the owner asked for, so fold them into the upstream discussion if it revives). The abort-symmetry + tests additions are ours to keep if upstream merges without them.

---

## 45. `fix(simple): keep media-bearing MLLM requests on the owner thread` — cherry-pick of upstream #551 — **RETIRED (in base as of `5021350`)**

> **RETIRED (recorded 2026-10-06; effective on the 2026-08-17 rebase).** Upstream merged #551 as `fd45c557` (2026-08-12), first in base `5021350`. The routing condition now lives in the fork's own reshaped `stream_chat` branch (`0ea1dbc`); `tests/test_simple_engine_mllm_media_thread.py` is kept as a fork regression test. Section kept for history.

**Files:** `vllm_mlx/engine/simple.py` (one condition), `tests/test_simple_engine_mllm_media_thread.py` (new)

Cherry-picks upstream open PR [#551](https://github.com/waybarrios/vllm-mlx/pull/551) (Thump604). The MLLM stream_chat routing condition `self._text_model is None and not has_media_content(messages)` sent **media-bearing requests with a TextModel present** (the Qwen3.6 case: text route built, user sends an image) through `_run_blocking_serialized` → `mlx_vlm.stream_chat` on a foreign worker thread — the [#535](https://github.com/waybarrios/vllm-mlx/issues/535) `Stream(gpu, N)` crash shape. Flipped to `has_media_content(messages) or self._text_model is None`: media always stays on the current thread. This is the **runtime thread-affinity** facet that patches #21/#28's load-time realizes don't cover.

Low urgency for us (VLM traffic runs through the separate vlm-server script; this only bites images sent to a Qwen3.6 SimpleEngine via vllm_mlx) — taken as cheap insurance. Note: our branch body already satisfies the upstream owner's blocking request on #551 (it uses `_acquire_generation_slot` from patch #15, not the raw lock).

**Conflict surface:** the one-line flip; the PR's surrounding-context drift against our patch #15 block was resolved by hand.

**Status:** RETIRED — upstream #551 is in base (see note above). Was: TEMPORARY cherry-pick — retire on the next rebase past upstream #551 (collaborator-approved, owner requested the admission-slot change we already have; author stale since 2026-06-11).

---

## 46. `fix(qwen3-xml): suppress empty tool-call wrappers` — subset of upstream #497

**Files:** `vllm_mlx/tool_parsers/qwen3_xml_tool_parser.py`, `tests/test_qwen3_xml_parser.py`

Ports **only the `_is_empty_tool_wrapper` guard** from upstream open PR [#497](https://github.com/waybarrios/vllm-mlx/pull/497) (kylejeske). Under load, Qwen3-Coder occasionally emits a bare `<tool_call></tool_call>` (or `<tool_call/>`, `<tool_call></>`). Non-streaming `extract_tool_calls` found no tool calls and fell back to `content=model_output` — **the literal wrapper markup leaked to the client as assistant content** on our `qwen3_coder` models (Qwen3-Coder-Next, Ornith). The guard returns empty content with a warning log; streaming gets the matching early-return (it already suppressed the markup end-to-end, this just short-circuits + logs).

**Deliberately NOT taken from #497:** the scheduler.py/server.py "post-tool cumulative-text" piece — it's under unaddressed owner CHANGES-REQUESTED upstream (O(n²) per-chunk `list()` copy, full `model_dump()` per stream), collides with our scheduler finalization block (#34-series) and patch #27's streaming loop, and its symptom is unconfirmed on our SimpleEngine routes. Re-evaluate when it merges upstream in a reworked form.

**Status:** **PERMANENT as of the 2026-08-10 rebase — upstream #497 is now CLOSED without merging**, so the "auto-collapses if #497 ever merges" path is dead and this guard is ours to carry indefinitely. (It remains byte-compatible with #497's version, which is now only of historical interest.)

---

## 47. `fix(reasoning): strip markers on Anthropic/Responses streaming when thinking disabled` — patch #27 follow-up

> **RETIRED on the 2026-10-04 rebase** — upstream #610 merged; the hunks were byte-equivalent and auto-collapsed. Only the Responses-path test remains fork-owned.

**Files:** `vllm_mlx/server.py`, `tests/test_chat_template_kwargs.py`

Closes the two streaming gaps patch #27 left open: `_stream_anthropic_messages` and `_stream_responses_request` still skipped the reasoning parser entirely when thinking was disabled, so gemma-4's echoed `<|channel>thought\n<channel|>` prefill (and gpt-oss channel markers) leaked raw into the text stream on those two APIs.

**Design: upstream [#610](https://github.com/waybarrios/vllm-mlx/pull/610)'s explicit-marker latch, not patch #27's fold.** On these two paths the reasoning branch `continue`s past the tool parser, so unconditionally running the parser (patch #27 style) would have routed *all* thinking-off deltas away from tool streaming — a regression for markerless models (Qwen + tools + thinking off). The latch keeps the parser off until an explicit reasoning marker appears in the accumulated raw text (`_explicit_reasoning_markers_present`, checking the active parser's `start_token`/`end_token`); markerless streams keep the old code path untouched, marker-emitting streams get parsed from that point on with reasoning suppressed (thinking was disabled — only cleaned content is emitted, no thinking block/reasoning item is started). The three server.py hunks are taken verbatim from #610 (they anchored cleanly); its simple.py/non-stream/chat-completion hunks were **not** taken — patches #21/#27 supersede those (see the #610 assessment in Future work).

**Tests:** #610's Anthropic streaming test ported as-is + a fork-written equivalent for the Responses path (gemma-4 delta sequence with `enable_thinking=False`: no raw markers, no thought text, no thinking block/reasoning item, cleaned content present). #610's non-stream and chat-completion tests were NOT ported — they assert suppress-thought semantics where patch #27 deliberately folds (documented divergence).

**Status:** the three hunks are byte-equivalent to #610's — they auto-collapse when #610 merges (it's collaborator-approved with owner participation, so likely soon). At that rebase, also adopt #610's `mllm_scheduler.py` + `utils/tokenizer.py` refactors and reject its simple.py hunks per the standing policy.

---

## 48. `patch: batched-memory-pressure-relief` — the canary crash fix (GPU OOM under deep-context prefill)

**Files:** `vllm_mlx/batched_system_kv.py`, `vllm_mlx/scheduler.py` (one hook), `vllm_mlx/metrics.py`, `tests/test_batched_flip_enablement.py`

**The crash (root-caused 2026-07-08, 8 crashes since the 07-02 flip, 4 in one opencode session):** Metal `Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)` → `std::runtime_error` thrown inside `mlx::core::gpu::check_error` in a command-buffer **completion handler** → uncatchable → SIGABRT. llama-swap masks the death as an empty HTTP 200 (`recovered from upstream disconnection`), which opencode reads as a normal end-of-turn — sessions just stop silently. Evidence chain: unified log (`/usr/bin/log show`) kept the Metal error string the `.ips` reports drop; Prometheus gauges show every crash as the same ramp — ~35–41 GB baseline → **55–59 GB** in 60–90 s (solo deep-context prefill, ~20 GB/min) against the 62.9 GB ceiling (`max_recommended_working_set_size` tracks `iogpu.wired_limit_mb=60000`), with the snapshot bag jumping ~1.9 → ~5.5 GB right at the peak (a boundary store landing at end-of-prefill).

**Why #40's rails couldn't stop it:** all three admission checks gate **co-batching** only — solo requests are never deferred (progress guarantee), and an admission gate can't stop a request that's already ramping. The batched path also carries ~6–10 GB SimpleEngine doesn't: the RAM bag holds *copies* of chains (SimpleEngine's active slot aliases the live cache), plus padded-merge and restore-copy transients — which is exactly the headroom the 2026-06-30 deep-ctx revalidation (52 GB peak at 71K solo) said we had.

Three env-gated changes, all under the existing `VLLM_MLX_BATCHED_MEM_WATERMARK_PCT` (inert when unset):

1. **Per-step pressure relief** (`relieve_pressure`, hooked at the top of `Scheduler.step`): when the **peak memory since the last step** crossed the watermark, evict bag entries LRU-first (stopping early once instantaneous active is back under; whole bag if needed) + `mx.clear_cache()` after each drop. Runs once per step — each step is one 2048-token prompt chunk — so it fires **mid-prefill**, returning up to ~6 GB before the ramp tops out. Cost when idle-below-watermark: one peak read + reset per step (ceiling cached after the first `device_info` query). The bag is pure cache: non-grown entries reached SSD via write-through; grown entries re-grow from their spilled prefix. Side effect worth knowing: on watermark-armed routes the scheduler-stats peak gauge becomes *peak-since-last-step* (the recent transient max — the number that actually kills the process).
2. **Boundary stores skip under pressure:** the end-of-prompt store is pure abort insurance and lands at the observed crash peak by construction. Skipped when active is over the watermark **or** the copy itself would cross it (entry size ≈ tokens × learned bytes/token). Counted, logged, gone.
3. **Final stores skip under pressure unless grow-able:** a non-grown final store materializes a full-chain copy (multi-GB at deep context); the gate prices that copy in (`_store_would_overshoot`) — instantaneous active alone lies here, because the batch KV was just freed when the store runs. Grown stores are O(delta) and proceed (`_may_grow` pre-checks the donor without building the snapshot), so the multi-turn agent hit path keeps working even under sustained pressure.

`should_defer_cobatch`'s watermark branch now reads the shared `watermark_status()` (same semantics, ceiling cached). New counters `pressure_evictions` (also folded into the existing `evictions` gauge) and `pressure_skipped_stores`, exported as `vllm_mlx_cache_pressure_*` gauges for the soak.

> **Why peak-based, not active-based (found by the 2026-07-09 deploy smoke, fixed pre-soak):** the first cut triggered on `mx.get_active_memory()` at step time. A staged reproduction on the Studio (bag seeded to 5.4 GB by two ~40–48K requests, then a divergent 94K prefill — the crash recipe) ramped to a **59.6 GB intra-chunk peak with zero relief firing**: each prefill chunk's attention transients (up to ~9 GB) are freed before the step hook runs, so every inter-chunk active reading sat just *under* the 50.3 GB threshold while the true peak lived in the death zone. Same blindness on the final store: it passed the gate at 48.9 GB (batch KV just freed) then materialized a 7 GB copy. Trigger is now `get_peak_memory()` (read+reset per step) and store gates price the copy in. **Round 2** on the corrected build: relief fired mid-prefill (`pressure_evictions=1`, bag dropped mid-ramp), the same 94K recipe peaked at **~51.6 GB instead of 59.6** and completed clean — but its final store still landed 7 GB, because relief had just *emptied* the bag and `bytes_per_token()` returned 0 (gate inert at exactly the wrong moment). Fix: the last-known bytes/token estimate persists across an emptied bag (`_bpt_hint`). **Round 3** (final build, SSD-promoted seed + fresh 94K): relief fired again mid-ramp, peak **50.1 GB** — the relief now effectively caps the ramp at the watermark itself — and exposed that the hint must be learned at INSERT time, not lazily on read (a serial workload never reads bytes/token before relief empties the bag); fixed and unit-pinned. Note the store-overshoot skip is defense-in-depth that triggers near the same threshold (est+active ≈ threshold on the 94K recipe) — the mechanism that prevents the crash is the mid-prefill relief, proven live twice (59.6 → 51.6 → 50.1 GB peaks, zero crashes, crash-report count flat at 21). The staged reproduction is the regression scenario for any future rework of this patch.

**Verified:** 12 new tests (relief: inert without watermark / needs a peak spike / triggers on intra-step peak + LRU-first + stops when active clears + resets the window / empties bag under sustained pressure; stores: boundary skipped, non-grown final skipped at high active, non-grown final skipped when the copy would overshoot, overshoot gate survives an emptied bag, grown final proceeds at peak; wiring: module hook None-safe + swallows errors, `Scheduler.step` calls relief; stats keys). Full suite 2422 passed / 0 failed. Live: staged crash-recipe reproduction + round-2 rerun on the Studio (above): `pressure_evictions=1` mid-ramp, peak 59.6 → ~51.6 GB, zero crashes.

**Deployment intent:** no new envs — the deployed routes already set `VLLM_MLX_BATCHED_MEM_WATERMARK_PCT=80` (relief threshold ≈50 GB of 62.9). If the soak still shows >55 GB peaks, drop to 75 before reaching for bigger hammers. Rollback of the whole canary remains: revert the infra config commits.

**Upstreaming:** rides with the #34-series branch; the completion-handler-abort analysis is worth an upstream issue on its own (any BatchedEngine user near their wired limit dies the same way).

---

## 49. `patch: ssd-close-on-stop` — cherry-pick of upstream #634 + batched-tier extension — **PARTIALLY RETIRED (#634 in base as of `4b654c0`)**

> **PARTIALLY RETIRED (recorded 2026-10-06; effective on the 2026-08-23 rebase).** Upstream merged #634 as `2cd22301` (2026-08-20), first in base `4b654c0`; `Scheduler.close_ssd_tier()` and the `EngineCore.stop()` calls are upstream's code. **Still fork-only:** the batched-tier extension — `close_ssd_tier()` also drains `hybrid_kv` (patch #36's writer) and must not early-return when there is no memory-aware tier — plus the `getattr` guards on the `EngineCore` call sites (2026-08-27 rebase note). The `mlx-vlm != 0.6.4` exclusion is superseded by upstream's `mlx-vlm>=0.6.5`.

**Files:** `vllm_mlx/engine_core.py`, `vllm_mlx/scheduler.py`, `vllm_mlx/mllm_scheduler.py`, `vllm_mlx/pyproject.toml` (dep exclusion), `tests/test_ssd_shutdown_wiring.py` (new), `tests/test_engine_core_thread_streams.py`, `tests/test_engine_core_idle_polling.py`

Cherry-picks upstream open PR [#634](https://github.com/waybarrios/vllm-mlx/pull/634) (djacobsmeyer): `close_ssd_tier()` was only reachable from `Scheduler.reset()` — neither `EngineCore.stop()` nor `MLLMScheduler.stop()` ever closed the SSD tier, so every normal shutdown leaked the writer thread and silently dropped queued spills. **On our deployment this fires on every llama-swap model swap**, and since the 2026-07 fleet flip every route runs the batched SSD tier — in-flight spills at swap time were lost warm-restart entries. The engine_core.py hunks are verbatim #634 (auto-collapse at rebase); mllm_scheduler.py gets the `__init__` `_ssd_tier = None` + `stop()` close.

**Fork extension:** `Scheduler.close_ssd_tier()` also drains the batched system-KV cache's own writer (`hybrid_kv.close()`, patch #36's tier) on the same lifecycle; `reset()`'s separate hybrid close folds into it.

**Also folded in (upstream [#633](https://github.com/waybarrios/vllm-mlx/pull/633) intel):** `mlx-vlm != 0.6.4` in pyproject — 0.6.4 re-sanitizes already-converted Qwen3.5 weights (corrupt output; Blaizzy/mlx-vlm#1521). The Studio venv is on 0.6.3 (safe); this prevents an accidental upgrade. Kills the "0.6.4+ might fix ministral3" hope recorded 2026-07-07 — moot anyway, the fleet is `--text-only`.

**Verified:** 13 tests — #634's suite ported (writer joined + tier cleared on both engines' stop, queued spill flushed not dropped, no-op without tier, `_ssd_tier` exists pre-first-request) + fork extras (engine stop drains the batched writer; `close_ssd_tier` covers both tiers; no-op safety). Two test fakes gained `close_ssd_tier` no-ops. Full suite 2433 passed / 0 failed.

**Upstreaming:** #634 merged (see note above); only the batched-tier extension remains, riding with the #34-series branch.

---

## 50. `patch: prompt-token-ceiling` — non-retryable 400 for prompts past the measured envelope

**Files:** `vllm_mlx/engine/base.py`, `vllm_mlx/scheduler.py`, `vllm_mlx/server.py`, `tests/test_batched_flip_enablement.py`

The 2026-07 fleet ladder campaign found the 45GB-weight class (Qwen3-Next-80B / Coder-Next) dies with the uncatchable Metal OOM at ~160K context — and gateway caps (litellm/opencode/openclaw, set to the measured 144K) only protect gateway traffic. A raw request straight to llama-swap could still kill the process. `VLLM_MLX_MAX_PROMPT_TOKENS` (0/unset = off) now rejects oversized prompts at `Scheduler.add_request`, BEFORE the cache fetch (no multi-GB restore for a doomed request), with a new `PromptTooLong` → HTTP 400 `error=prompt_too_long` (contrast `EngineBusy`'s retryable 503 — this request can never succeed). `prompt_rejections` / `max_prompt_tokens` in scheduler stats. Deliberately a config-declared cap, not a memory-estimate heuristic: the killer term is per-chunk attention transients, which admission-time KV estimates cannot see (the #48 lesson), while the measured envelope is exact and already lives in the route config.

**Verified:** 2 tests (rejects over-cap with counter + stats + not admitted; exact-cap admits; inert by default) + live e2e (0.6B with a tiny cap → 400 `prompt_too_long` on the wire; normal request unaffected). Full suite 2435 passed / 0 failed.

**Deployment:** `VLLM_MLX_MAX_PROMPT_TOKENS=150000` on the two 45GB routes (below the 160K wall, above the 144K gateway caps so the gateway stays the UX limiter). Other routes are timeout-bound, not crash-bound — left unarmed.

**Upstreaming:** generic and upstream-safe (env-gated, off by default) — good candidate alongside the queue cap.

---

## 51. `patch: server-root-route` — GET / answers llama-swap's preload probe

**Files:** `vllm_mlx/server.py`, `tests/test_server.py`

llama-swap v234's `hooks.on_startup.preload` fires a background `GET /` at each preloaded model after the swap + health check and treats any status ≥400 as failure (`internal/server/api.go`, `startPreload`). Our FastAPI app served no `/` route, so **every config reload** logged a spurious `[ERROR] failed to preload model Qwen3.6-35B-A3B-4bit: status 404` (16 occurrences by 2026-07-13, tracking our deploy cadence) — noise that trains you to ignore real preload failures. New unauthenticated `GET /` returns `{"service": "vllm-mlx", "model": <name>}`; no engine access, safe before load completes.

**Verified:** 1 test (200 without an API key even when auth is armed — the probe carries none); live check at deploy = config reload on the Studio produces no preload ERROR line.

**Upstreaming:** trivially upstream-safe; anyone fronting vllm-mlx with llama-swap preload hits this.

---

## 52. `patch: measured-kv-admission` — ground-truth bytes/token for the #40 gate + budget stats keys

**Files:** `vllm_mlx/batched_system_kv.py`, `tests/test_batched_flip_enablement.py`

The #39/#40 admission checks (pad-waste, total padded-KV budget) priced tokens with a bytes/token estimate learned from the newest cache snapshot — a proxy that is ABSENT on a cold process (gates inert until the first store completes, i.e. exactly when a fresh spawn serves its first deep request) and stale when a different-shaped chain warmed the bag. mlx-lm's `BatchGenerator.prompt_cache_nbytes` (verified in the installed 2026-07 wheel, deep-research 2026-07-03 recommendation) sums the actually-allocated cache arrays — right-justified padding, quantized layers, hybrid SSM state — across its unprocessed/prompt/generation stages. New `_measured_bytes_per_token(scheduler)` divides that by the running set's tracked tokens and both checks now prefer it, falling back to the learned estimate (then inert) when unavailable. Biases are conservative by construction (padding charged to logical tokens → defer sooner). Defer log lines carry `[bpt N KB/tok, measured|learned]` for soak attribution. Same commit: `stats()` gains `max_memory_mb` (= `VLLM_MLX_SYSTEM_KV_RAM_MB`) and `memory_utilization` — the keys mac-studio-exporter already decodes from `/v1/status → cache` (its `llm_cache_max_memory_mb` / `llm_cache_utilization` gauges read 0 on every batched route because the batched stats never carried them; no Go change needed).

**Verified:** 3 new tests (cold-cache gate arms on measured bytes + falls back on empty measurement; helper guards — missing generator / raising property / zero tokens; stats expose budget + utilization, 0 when unlimited). One scaffolding fix: the FCFS test's bare `MagicMock` generator floats to a nonsense 1.0-byte measurement, pinned to `prompt_cache_nbytes = 0` to stay on the learned path. Full suite green.

**Deployment:** no config change — the measured path arms itself wherever the #39/#40 rails are already set (all 19 batched routes).

**Upstreaming:** fork-only (upstream has neither the admission gate nor the batched system-KV).

---

## 53. `patch: relief-clears-buffer-cache` — pressure relief works on a bagless process

**Files:** `vllm_mlx/batched_system_kv.py`, `tests/test_batched_flip_enablement.py`

Found live 2026-07-13 during the needle-at-depth test: Coder-Next (45GB class) served a cold 137K prefill cleanly (relief armed, peak 52.0 GB, final store correctly skipped under pressure) — then SIGABRTed (`std::runtime_error` → terminate, the uncatchable Metal allocation failure) 7m55s into the **identical repeat prefill on the same process** (crash report `Python-2026-07-13-170236.ips`). Root cause: `relieve_pressure()` only called `mx.clear_cache()` *after evicting an entry*, so on an empty bag — exactly what pressure-skipped stores produce — a watermark breach took the no-op path while the allocator retained the first request's multi-GB transient buffers as wired memory, eating round two's headroom. Fix: on any watermark breach, drop the MLX buffer cache before (and regardless of) the eviction loop. New `pressure_cache_clears` counter in stats. Step-hook cost unchanged when under the watermark.

**Verified:** 1 test (over-watermark + empty bag → clear_cache fires + counter; under-watermark → no clear). Live crash-recipe rerun on the Studio (repeat 137K cold prefill on one process) — see the deploy row. Full suite green.

**Deployment:** no config; active wherever the watermark env is set (all batched routes).

**Upstreaming:** fork-only (#48 relief is fork-only).

---

## 54. `fix(mllm): clear_runtime_caches/reset target the generator's vision cache`

**Files:** `vllm_mlx/mllm_scheduler.py`, `tests/test_mllm_scheduler_runtime_caches.py` (new)

First patch of the vision-support series (plan 2026-07-28). `MLLMScheduler.clear_runtime_caches()` and `reset()` dereferenced `self.vision_cache` — an attribute the scheduler **never sets** (the `VisionEmbeddingCache` lives on the batch generator, `mllm_batch_generator.py` `__init__`). Any batched MLLM engine 500'd with `AttributeError` on the cache-clear route (`server.py` → `BatchedEngine.clear_runtime_caches`), and `reset()` raised after closing the generator. Latent until now because the fleet runs `--text-only` (LLM branch); it fires the moment a vision route lands on BatchedEngine.

Fix: both methods resolve the cache via `self.batch_generator.vision_cache` (guarded for the pre-`_ensure_batch_generator` state); `reset()` grabs the reference **before** closing and dropping the generator.

**Verified:** 5 new model-free tests (recording-fake generator/caches): clear-with-generator (both flags true + clear() called), no-generator, generator-without-prefix-cache, reset clears vision cache + closes generator, reset without generator. Full suite green.

**Upstreaming:** clean bug fix, PR-worthy — upstream has the identical dead dereference.

---

## 55. `fix(mllm): audio is media; convert video_url parts for the processor`

**Files:** `vllm_mlx/mllm_batch_generator.py`, `vllm_mlx/engine/batched.py`, `tests/test_mllm_media_classification.py` (new)

Vision-series #2 (plan 2026-07-28). Two holes in batched-MLLM media classification, one class of bug:

- **Audio-bearing requests were classified text-only** by the mid-batch-extend and chunked-prefill interleave filters (`not r.images and not r.videos`) — those paths prefill through `language_model` alone, silently dropping the audio. New `MLLMBatchRequest.has_media` property counts images, videos, AND audio; both filters use it. (Also the classification seam patch #56's cache guard builds on — an audio row misclassified as text would sail through a media-store filter.)
- **`video_url` content parts were never converted** to the HuggingFace `{"type": "video"}` form: the `_prepare_mllm_messages` gate counted only `num_images`/`num_audios`, so a video-only request reached the processor with raw OpenAI parts and got no video placeholder tokens. `_apply_chat_template` gains `num_videos`, both `chat`/`stream_chat` call sites pass it, and the converter maps `video_url`.

**Verified:** 9 new model-free tests (has_media semantics incl. empty-list edge; video_url/image_url/audio_url conversion; conversion-gate fires on video-only and stays off for pure text). Full suite green.

**Upstreaming:** PR-worthy — upstream has both holes.

---

## 56. `patch: mllm-prefix-cache-media-guard` — image-safe prefix caching (phase A)

> **2026-10-04 rebase:** merged with upstream #744 (text-only gate + owned exact replay); the fork helper and media guards are kept around it. See the rebase note.

**Files:** `vllm_mlx/mllm_batch_generator.py`, `vllm_mlx/mllm_scheduler.py`, `tests/test_mllm_prefix_cache_media.py` (new), `tests/test_mllm_ssd_spill.py`

Vision-series #3 (plan 2026-07-28). **Live correctness bug on the batched MLLM path:** the prefix cache (`MemoryAwarePrefixCache`) is keyed on raw token ids, but a media prompt's KV depends on pixel/audio content the placeholder tokens don't encode. The store site (`_maybe_store_prefix_cache`) had **no media check at all** (its "text-only" docstring lied), and the fetch guard only inspected the *remaining* (uncached) ids for `image_token_index` — on an **exact match** `remaining_ids == []` and the guard never ran, and `video_token_index` was never checked. Net: two different images whose prompts tokenize identically could serve each other's vision KV; the SSD tier persisted such entries across restarts.

Fix (phase A — correctness rail; composite media-hash keys are a later perf follow-up):
- Media-bearing requests (`has_media`, from #55) **neither store nor fetch**. The fetch skip + think-suffix + placeholder-guard logic is extracted into `_prefix_cache_lookup()` (unit-testable; pure code motion otherwise).
- The remaining-ids guard (now defense-in-depth) checks all of `image_token_index`/`image_token_id`/`video_token_index`/`video_token_id`.
- The MLLM SSD tier writes to a **namespaced subdir** (`<ssd_dir>/mllm-v2`) so pre-fix aliased entries can never promote back after an upgrade.
- Text-only requests are unaffected (store/fetch/think-suffix semantics unchanged; the chunked-prefill interleave sites only see `not has_media` rows since #55).

**Verified:** 12 new model-free tests (media/audio never fetch nor store; exact-match hole closed; per-attr placeholder guard; think-suffix strip/restore preserved; text store/fetch unregressed; two-identical-prompts-different-images end-to-end guard) + SSD wiring test updated to pin the namespaced dir. Full suite green.

**Upstreaming:** strong candidate — upstream's batched MLLM path has the identical aliasing bug (`mllm_cache.py`'s image-hash keying protects only the SimpleEngine path).

---

## 57. `patch: mllm-per-row-rope-deltas` — MRoPE correctness for batched decode (glm4v/qwen3_vl families)

> **RETIRED on the 2026-10-04 rebase** onto upstream #744's request-local mRoPE kwargs. Gate before deploy: #58's real-model suite on the Studio.

**Files:** `vllm_mlx/mllm_batch_generator.py`, `tests/test_mllm_rope_deltas.py` (new)

Vision-series #4 (plan 2026-07-28). **Correctness bug for the target VLM arches under continuous batching.** mlx-vlm's glm4v/glm4v_moe/qwen3_vl/qwen3_vl_moe language models keep ONE mutable `_rope_deltas` + `_position_ids` instance attribute, set by whichever prefill ran last (e.g. `glm4v/language.py` `:514-541`); the fork's `_step` called `language_model(tokens, cache=cache)` with no delta at all. Three contamination vectors:

1. **Decode:** request B's prefill overwrites the delta request A's decode math needs (`delta = offsets + rope_deltas`) → wrong RoPE positions for A for the rest of its generation.
2. **Fresh text prefill:** a stale `_position_ids` from an earlier image request gets **sliced into the new row's prefill** (the `self._position_ids is not None` shortcut in the models' prefill branch).
3. **Restored/resumed forwards (prefix-cache hit, exact hit, resumed chunked-prefill chunks):** cache offset > 0 puts the model in its decode-style branch, which applies whatever stale delta is lying around; clearing to `None` instead would trigger the recompute branch and restart positions at 0 — equally wrong.

Fix, generator-side only (no mlx-vlm patches): `MLLMBatchRequest.rope_delta` captured at each request's prefill end (`_capture_rope_delta`); `_arm_rope_state(continuation=…)` resets the shared state before every single-row prefill forward — `False` (fresh cache) forces a clean `get_rope_index`, `True` (restored KV / resumed chunk) arms a zero delta so positions continue from the cache offset (zero is correct there: only text rows take restored/resumed paths, and text prompts have delta 0); `_arm_decode_rope_deltas(batch)` re-broadcasts the per-row stack (None → 0) before every decode step in both `_next` and the chunked-prefill variant's `_generation_step`, deriving row order from `batch.requests` each step so `filter()`/`extend()` churn can't desynchronize. Models without the attribute (gemma4, qwen3_5 — the deployed fleet) are never touched, and the MTP path (qwen3_5-only) is unaffected. Also swept the last `images or videos` filter (chunked-prefill inline-short picker) onto `has_media` (#55 discipline).

**Verified:** 9 new model-free tests (arm semantics fresh/continuation/plain-model; capture; batch-order stacking with zero default; restack-after-filter; `_next` wiring — fake LM records the delta visible at forward time: media row 37 + text row 0). Real-model divergent-offset byte-compare lands with the #58 correctness suite. Full suite green.

**Upstreaming:** strong candidate — upstream's `MLLMBatchGenerator`-equivalent (their server drives `mlx_vlm.generate.ar` instead) is unaffected, but any consumer of these model classes with per-row batching hits this; the capture/re-broadcast pattern mirrors what mlx-vlm's own `ar.py:2058-2085` does internally.

---

## 58. `tests: vlm-batch-correctness` — real-model batched-decode gates for the VLM families

**Files:** `tests/test_vlm_batch_correctness.py` (new)

Vision-series #5 (plan 2026-07-28). Slow-gated real-model suite (`RUN_SLOW_TESTS=1 … -m slow --run-slow`, model via `VLM_TEST_MODEL`, default `Qwen2.5-VL-3B-Instruct-4bit` — same rope-delta family/outer-wrapper structure as the deploy targets). Three gates: **co-batched divergent images** (different sizes → different MRoPE deltas) byte-compare vs solo runs; **mid-decode text join** (both #57 non-decode vectors) strict-prefix compare; **multi-image smoke**.

**Verified 2026-07-28 (M-series dev box, Qwen2.5-VL-3B-4bit):** all 3 green with #57 in place. Two A/B negative controls (arming monkeypatched out):

- **Stale-`_position_ids` vector: PROVEN.** A text row joining an active image batch with a prompt long enough to reach the vision-position region diverges **from token 0** without the fix, and is byte-identical to its solo run with it. The suite's join test uses this exact discriminating scenario.
- **Decode-delta clobber vector: benign on short smoke outputs.** With every row decoding under the last prefill's delta, outputs stayed identical at 24 tokens — a uniform Q-position shift leaves the decode continuation internally consistent and only pushes the prompt block "further away" (attention-decay/quality damage at range, not immediate corruption). The fix is still correct (matches mlx-vlm's own `ar.py` mechanism); the suite pins the mechanism (delta captured + rows re-broadcast) rather than reproducing that slow-burn vector.
- **Comparison discipline:** batched and solo forwards run different Metal kernels (GEMM vs GEMV), so logits are not bit-identical and low-entropy continuations tie-flip late (observed at token 10 on a counting prompt). Cross-shape comparisons therefore gate on a strict 8-token prefix; the co-batch test's full byte-compare has been stable.

**`patches/glm4v_moe_mllm.py` verdict: dead-but-faithful via our call path — RETIRED 2026-07-29.** The fork calls the outer `LanguageModel.__call__`, which always passes `position_ids` down (no 4-D mask on any fork path), so the patched inner fallback was unreachable. The removal gate was met on the dev box: this suite passed with `VLM_TEST_MODEL=mlx-community/GLM-4.6V-Flash-4bit` both with and without the patch, plus a 14/14 live server e2e on the same model (see #64 follow-ups — which also caught and fixed the REAL launch blocker, the `model.visual.*` detection miss). Deploy step still reruns the suite on the Studio before the route flip. Video stays in the manual Studio e2e protocol.

**Upstreaming:** n/a (fork test infrastructure).

---

## 59. `refactor: memory-pressure-seam` — extract watermark/relief into a cache-agnostic module

**Files:** `vllm_mlx/memory_pressure.py` (new), `vllm_mlx/batched_system_kv.py`

Vision-series #6 (plan 2026-07-28), pure code motion — the #38 scheduler-seam precedent. The #48/#53 relief discipline (threshold from `max_recommended_working_set_size × VLLM_MLX_BATCHED_MEM_WATERMARK_PCT`, PEAK-since-last-check trigger, buffer-cache drop on any breach even with nothing to evict, LRU-evict-until-under with a clear after each drop) was welded to `BatchedSystemKV`'s snapshot bag, so the batched MLLM branch — whose cache is a `MemoryAwarePrefixCache` — had no way to reuse it.

Extraction: `memory_pressure.PressureManager` owns the watermark math (`threshold_bytes`/`watermark_status`/`under_pressure`) and the relief loop (`relieve(drop_lru, log_label=…, on_cache_clear=…)`), generic over a `drop_lru() -> bool` provider. `BatchedSystemKV` constructs one, delegates the four methods, contributes `_drop_lru_entry()` (LRU pop + `evictions`/`pressure_evictions` counters under its lock), and counts `pressure_cache_clears` via the `on_cache_clear` hook — which fires at exactly the pre-extraction point, so even exception-path counter semantics are unchanged. Env parsing, counters, stats keys, and log lines are byte-identical.

**Verified:** zero test edits — the #48/#53 relief suites (`test_batched_flip_enablement.py`), `test_batched_system_kv.py`, and the threading suite pass unmodified (76 tests). Full suite green.

**Upstreaming:** fork-only (#48 relief is fork-only).

---

## 60. `patch: mllm-memory-pressure-relief` — the crash rail for the vision path

**Files:** `vllm_mlx/mllm_batch_generator.py`, `vllm_mlx/mllm_scheduler.py`, `tests/test_mllm_pressure_relief.py` (new)

Vision-series #7 (plan 2026-07-28). The batched MLLM branch had **none** of the LLM branch's #48/#53 protection: no watermark hook anywhere, an unbounded atomic vision encode (full VLM forward — vision tower + full-length language attention transients, no chunk boundary for a hook to fire on), and a wired limit pinned to the FULL recommended working set (`set_wired_limit(max_recommended)` unconditionally), which is precisely the #53 failure mode — freed transients stay wired and starve the next ramp.

Wiring (same `VLLM_MLX_BATCHED_MEM_WATERMARK_PCT` env; inert unset; all via the #59 `PressureManager` seam):
- **Step head** (`MLLMScheduler.step`, after `process_pending_removals`): decode-phase drift. Step-level alone is blind mid-ramp — this branch runs the whole batch prefill inside ONE step (the #48 round-1 lesson), hence:
- **Mid-prefill hooks** on the existing clear-every-4-chunks cadence in all three chunked loops (`_run_chunked_text_prefill`, the prefix-hit chunk loop, the interleaved chunked-prefill variant).
- **Vision-encode bracket**: `maybe_relieve_pressure()` immediately before each atomic encode (don't launch the ramp into a hot allocator — the only control point is before it starts) + `mx.clear_cache()` after (return the ramp's transients before the next row's encode stacks on top). Deferring admission of media rows while hot lands with #62 (admission seats), where the defer decision mechanically belongs.
- **Eviction providers**: prefix-cache LRU entries first (`MemoryAwarePrefixCache._evict_lru` — an attached SSD tier spills instead of discarding), then the vision embedding cache in one shot. Both pure caches.
- **Wired limit**: `VLLM_MLX_MLLM_WIRED_LIMIT_PCT` (default **90**, was effectively 100) of the recommended working set; 100 restores old behavior. Only affects the MLLM branch — the deployed `--text-only` fleet never constructs this generator.
- Counters: `pressure_cache_clears`, `pressure_evictions`, `vision_encodes_deferred` (bumped by #62); surfaced in stats/metrics with #63.

**Verified:** 6 new tests (fake-allocator pattern from `test_batched_flip_enablement.py`): inert without watermark; no-op under; peak breach → clear counter + LRU eviction stopping once active recovers; #53 clear-on-empty-caches; vision cache dropped after prefix exhausted; step-head wiring order. Wired-limit change is exercised by the Studio e2e (pressure-burst gate in the deploy protocol). Full suite green.

**Upstreaming:** fork-only (rides on #48/#53/#59).

---

## 61. `patch: mllm-queue-cap-and-stream-probe` — 503 parity for the MLLM branch

**Files:** `vllm_mlx/mllm_scheduler.py`, `vllm_mlx/engine/batched.py`, `tests/test_mllm_queue_cap.py` (new)

Vision-series #8 (plan 2026-07-28). `VLLM_MLX_BATCHED_MAX_QUEUE` was never read on the MLLM branch — `MLLMScheduler.add_request` appended unconditionally, so a flood filled the queue without bound. Worse, the pre-stream probe `raise_if_serialized_busy` returned early when `self._engine is None`, so a streaming request on an MLLM engine could **never** be rejected before SSE headers went out (the 503-before-stream seam existed only for the LLM stack).

Fix: `MLLMScheduler` reads the same env (`queue_cap`, 0 = off), `add_request` raises `EngineBusy` (→ retryable 503 via the existing `server.py` translation) **before creating any request state** (`add_request_async` delegates, so both paths are covered); the probe falls through to `self._mllm_scheduler` when the LLM engine is absent, with identical cap semantics and the positional-`request_id` signature contract intact.

**Verified:** 8 new tests — cap reject (+ counter, no stale state), admit-below, inert-unset, env parse at init, probe 503 on MLLM queue, probe no-op below cap / without schedulers, and the positional-signature regression pin (day-one-incident precedent). Full suite green.

**Upstreaming:** the probe seam is fork-shaped; the queue cap itself would be a reasonable upstream PR alongside the LLM-side one.

---

## 62. `patch: mllm-prompt-token-ceiling` — 400 parity for the MLLM branch

**Files:** `vllm_mlx/mllm_scheduler.py`, `vllm_mlx/mllm_batch_generator.py`, `vllm_mlx/request.py` (one field), `tests/test_mllm_prompt_ceiling.py` (new)

Vision-series #9 (plan 2026-07-28). `VLLM_MLX_MAX_PROMPT_TOKENS` (#50) only existed on the LLM scheduler — the MLLM branch had no ceiling at all, and its `add_request` token count was computed under `except Exception: pass`, so any ceiling built on it could be **silently inert**. Two gates, same env:

- **Text-estimate gate** (`MLLMScheduler.add_request`): load-bearing tokenize (failure now logs loudly instead of silently zeroing), breach raises `PromptTooLong` → existing server translation → non-retryable 400. Covers both sync and async entry (delegation).
- **Media-aware gate** (`MLLMBatchGenerator._check_prompt_ceiling`, at preprocess end incl. the pixel-cache-hit path): the only point where the TRUE post-processor token count exists — vision placeholder tokens dominate multi-image prompts, so the text estimate badly under-counts. A breach there is mid-generator: it becomes an error response carrying the new `error_kind="prompt_too_long"` (`MLLMBatchResponse`/`RequestOutput` field), and `MLLMScheduler.generate` translates that back into a raised `PromptTooLong` — so **non-stream** callers still get a real 400.

**Residuals (documented):** a stream that already sent SSE headers cannot become a 400 when the *media-aware* gate fires (error finish chunk instead) — same limitation as the LLM branch's #50; the pre-stream text-estimate probe extension (server-side token estimate before SSE) is deferred as a both-branches follow-up. Counters: `prompt_rejections` on both scheduler and generator (surfaced with #64).

**Verified:** 11 new tests — add_request reject/admit/inert + loud-not-silent tokenizer failure; generator gate over/at/inert; `_error_kind_for` mapping; `generate()` translating `prompt_too_long` and passing through generic errors. Full suite green.

**Upstreaming:** rides with #50 (fork-shaped envs); the `except: pass` fix is upstream-worthy on its own.

---

## 63. `patch: mllm-admission-seats` — prefill_batch_size becomes load-bearing

**Files:** `vllm_mlx/mllm_batch_generator.py`, `tests/test_mllm_admission_seats.py` (new)

Vision-series #10 (plan 2026-07-28). `prefill_batch_size` (default 4) was **dead config**: stored, used only to raise `completion_batch_size`, and never bounding anything — `_next` sliced by `completion_batch_size` (16), so up to 16 back-to-back ATOMIC vision encodes (each a full VLM forward with unbounded transients) could stack in one step. That multiplier is exactly what turns one survivable ramp into a Metal SIGABRT.

Fix: `_select_prefill_batch()` — FCFS admission for a new prefill batch with two constraints on media rows: at most `prefill_batch_size` per batch start, and none co-admitted while the allocator is over the watermark (`should_defer_cobatch` spirit, #60's pressure seam; inert when the env is unset). The queue head is ALWAYS admitted (the LLM branch's "solo requests are never deferred" progress rule); text rows are unconstrained. The `num_active == 0` branch now consumes the queue **by uid** instead of by count, so deferred rows keep their place for the next step. Hot deferrals bump `vision_encodes_deferred` (#60's counter; surfaced with #64).

**Verified:** 7 new tests — text unconstrained; budget clip; hot defers non-head media (text still admitted); head-always-admitted under pressure; empty; `_next` uid-consumption with deferred media staying queued in place (hot + budget variants). Full suite green.

**Upstreaming:** the dead-config fix is upstream-worthy; the pressure deferral is fork-shaped.

---

## 64. `patch: mllm-stats-parity` — rail counters reach /v1/status and Prometheus

**Files:** `vllm_mlx/mllm_scheduler.py`, `vllm_mlx/engine/batched.py`, `vllm_mlx/metrics.py`, `tests/test_mllm_stats_parity.py` (new)

Vision-series #11 (plan 2026-07-28). The #60–#63 rails were dark: `MLLMScheduler.get_stats` exposed none of the new counters, the engine promote-list didn't copy them, and `pressure_cache_clears` (#53) was **never exported in metrics.py on either branch**.

- Scheduler stats gain `steps_executed`, `queue_cap`, `queue_rejections`, `max_prompt_tokens`, `prompt_rejections` (scheduler gate + generator's media-aware gate summed), `vision_encodes_deferred`.
- The pressure counters are folded into the `memory_aware_cache` block — the dict `metrics.py` selects as the active cache — with `vision_encodes_deferred` mapped onto the existing `admission_deferrals` key, so `vllm_mlx_cache_pressure_evictions` / `vllm_mlx_cache_admission_deferrals` light up on vision routes with zero exporter changes.
- New gauge `vllm_mlx_cache_pressure_clears` reads `pressure_cache_clears` — covers BOTH branches (the LLM `system_kv_cache` block already carried the key; it just never had a gauge).
- Engine promote-list copies the six scheduler keys so `/v1/status` shows them top-level.

**Verified:** 3 new tests (scheduler keys incl. summed rejections; cache-block folding; engine promotion) + metrics suite green. Full suite green.

**Follow-up 2 (2026-07-29, found by the live GLM canary smoke):** `is_mllm_model`'s DWQ-guard weight heuristic (`_checkpoint_has_vision_weights`) only recognized `vision_tower`/`vision_model`/`mm_vision`/`audio_*` names — but the GLM-4V and Qwen-VL families name their vision module **`model.visual.*`**, so GLM-4.6V-Flash "positively confirmed" no vision weights, classified text-only, and crashed the LLM-fallback loader at startup (`Model type glm4v not supported` — the EXACT failure the llama-swap comment recorded; it wasn't stale after all, just mis-attributed). Fix: `visual` matched as a path segment (not substring, so `audiovisual_gate`-style names can't misfire). 4 regression tests incl. the DWQ text-only case. Both deploy targets were affected.

**Follow-up (2026-07-29, found by the live e2e smoke):** `/v1/status` builds its own whitelisted payload and was still dropping the rail counters and the pixel-cache block even though `engine.get_stats()` and Prometheus carried them. The status payload now includes `queue_cap`/`queue_rejections`/`max_prompt_tokens`/`prompt_rejections`/`vision_encodes_deferred` (both branches, 0 when unarmed) and `vision_embedding_cache` (MLLM branch — the soak gauge for re-sent images under #56 phase A), and the engine promote-list copies `vision_embedding_cache`. Live-verified 14/14 on a real Qwen2.5-VL-3B server (see #58's e2e protocol).

**Rebase 2026-09-25 (upstream #749):** upstream fixed the same dark `steps_executed` on the MLLM path (their #746) with its own `_steps_executed` counter, incremented only when `step()` returns without raising. It auto-merged with NO conflict next to ours, which left the key twice in `get_stats()` (the later one, ours, silently won) and twice in the engine promote tuple. Ours is retired in favour of upstream's; this patch no longer touches `steps_executed`.

**Upstreaming:** fork-only (fork counters).

---

## 65. `patch: reject-media-on-text-only-routes` — honest 400 instead of silent image drop

**Files:** `vllm_mlx/engine/base.py`, `vllm_mlx/server.py`, `vllm_mlx/engine/batched.py`, `tests/test_media_not_supported.py` (new)

Vision-series #12 (plan 2026-07-28). On every `--text-only` route (the entire deployed fleet), a request with images/video/audio got its media **silently stripped** (`extract_multimodal_content` pulls the parts into side lists the batched LLM branch never reads) and was answered as text — a 200 with a hallucinated answer about an image the model never saw. No 400, no log.

Fix: new `MediaNotSupported(ValueError)` (`code="media_not_supported"`, `PromptTooLong`'s non-retryable shape). Primary guard in `_prepare_chat_completion_invocation` and `_prepare_anthropic_invocation` — `has_media and not engine.is_mllm` → raise, pre-engine and pre-`StreamingResponse`, so **streams get a real 400 too**. The three `PromptTooLong` catch sites widen to the pair (both translate through the same 400 helper), plus dedicated catches on the two prep paths. Defense in depth: `BatchedEngine.generate`/`stream_generate` LLM branches raise instead of dropping media that somehow reaches them. (The Anthropic prep discards media even for MLLM engines — pre-existing, out of scope, now at least honest on text-only routes.)

**Verified:** 7 new tests — exception shape; chat prep rejects on text-only / admits media-in-messages on MLLM / text passes; anthropic prep rejects; both engine branches raise. Full suite green.

**Upstreaming:** strong candidate — upstream silently drops media the same way on every non-MLLM engine.

---

## 66. `patch: mllm-media-limits` — request-shape caps + dead-config wiring

**Files:** `vllm_mlx/image_limits.py` (new), `vllm_mlx/server.py`, `vllm_mlx/mllm_batch_generator.py`, `vllm_mlx/mllm_scheduler.py`, `vllm_mlx/engine/batched.py`, `tests/test_image_limits.py` (new), `tests/test_batched_engine_mllm_config.py`

Vision-series #13 (plan 2026-07-28). There was no images analog of `audio_limits.py`: media item counts were unbounded (each image/video is an atomic vision-encode multiplier — #63 bounds per-step stacking, this bounds per-request shape), and inline `data:` payloads had **no size cap at all** (`MAX_IMAGE_SIZE` only guards remote downloads).

- New `image_limits.py` (mirrors `audio_limits.py`): `VLLM_MLX_MAX_IMAGES_PER_REQUEST` (default 8), `VLLM_MLX_MAX_VIDEOS_PER_REQUEST` (2), `VLLM_MLX_MAX_AUDIO_PER_REQUEST` (4), `VLLM_MLX_MAX_IMAGE_MB` (20, matching the remote-download cap); 0 disables. Counts → 400 `too_much_media`, inline payload size → 413 `media_too_large`. Hooked in `_prepare_chat_messages` next to the SSRF check — pre-engine, pre-SSE.
- **Dead-config wiring:** `MLLMSchedulerConfig.default_video_fps`/`max_video_frames` were declared but the preprocess hardcoded `DEFAULT_FPS`/`MAX_FRAMES` — now plumbed through `MLLMBatchGenerator` (0 = fall back to the models/mllm defaults). The duplicate `MLLMSchedulerConfig.cache_memory_mb` field (never read anywhere) is **deleted**; `--cache-memory-mb` keeps capping the MLLM prefix cache via `prefix_cache_memory_mb` (the one real consumer), and the engine's double-read of the same server field is gone.

**Verified:** 12 new tests (count caps incl. cross-message accumulation, env override, 0-disables, video cap; 413 on oversized data URL; text untouched; video-knob plumb; dead-field absence) + the `_start_mllm` wiring test updated to pin the single-read contract. Full suite green.

**Upstreaming:** limits are fork-shaped defaults; the dead-config cleanup is upstream-worthy.

---

## 67. `patch: mllm-eos-from-generation-config` — EOS union works for HF repo ids

> **2026-10-04 rebase:** the HF-cache resolution now lives in upstream's shared `utils/tokenizer.collect_eos_token_ids` (#610); the scheduler calls that.

**Files:** `vllm_mlx/mllm_scheduler.py`, `tests/test_mllm_eos_from_generation_config.py` (new)

Vision-series #14, closing phase 1 (plan 2026-07-28). `MLLMScheduler._get_stop_tokens` read `generation_config.json` only from a **local path**, but `tokenizer.name_or_path` is usually the HF repo id (what llama-swap passes) — `gc_path.exists()` was always False and the multi-EOS union silently never happened. That's the gemma multi-eos leak class (`<turn|>` runs to `max_tokens`) on the exact branch the vision routes will use. Fix: repo-id-shaped paths (`owner/repo`) resolve through the HF cache via `try_to_load_from_cache` — the patch-#14 trick; local dirs unchanged; uncached repos fall back to the tokenizer's EOS as before. (Upstream PR #610's `collect_eos_token_ids` helper remains the planned rebase adoption — this is the minimal fork-side fix until it merges.)

**Verified:** 4 new tests (local dir; repo id via fake HF cache incl. call contract; uncached repo fallback; no-slash name skips lookup). Full suite green.

**Upstreaming:** superseded by PR #610 when it merges; PR-worthy standalone otherwise.

---

## 68. `fix(mllm): pass mask=None to arches whose Model.__call__ requires it (mistral3)`

**Files:** `vllm_mlx/mllm_batch_generator.py`, `tests/test_mllm_mask_kwarg.py` (new)

Found 2026-07-30 during the fleet-wide vision test sweep (spare-port BatchedEngine
runs on the Studio, one representative per arch family). mlx-vlm's **mistral3**
`Model.__call__` declares `mask` as a **required positional** — and never uses it
in the body — where every other shipped arch (glm4v, qwen3_5, qwen3_5_moe, gemma4,
qwen3_vl, qwen3_vl_moe) makes it `Optional[...] = None`. `_run_vision_encoding`
calls `self.model(input_ids, cache=cache, **kwargs)`, so every image request on a
mistral3-family model (Devstral-Small-2, Mistral-Small-3.2) died in preprocessing
with `TypeError: Model.__call__() missing 1 required positional argument: 'mask'`
(surfaced to the client as HTTP 200, `finish_reason:"error"`, empty content —
the error-kind contract, noted as a residual). Text requests on the same route
were unaffected (they prefill through `language_model` directly).

Fix: detect `"mask" in inspect.signature(type(model).__call__).parameters` once at
generator init; the encode call does `kwargs.setdefault("mask", None)` only when
the parameter exists. Arches without the parameter never see the kwarg (some lack
`**kwargs` and would choke on it); an explicit mask in `extra_kwargs` wins.

**Verified:** 4 new model-free tests (required-mask arch receives `mask=None`;
no-mask arch never sees the kwarg; explicit mask not clobbered; init detection
both ways). Live (Studio, Devstral-Small-2-24B-Instruct-2512-4bit): vision
requests went from 100% failure to correct answers; the one remaining failure
(pixel-cache HIT) was #69's aliasing bug — 14/14 e2e smoke with both fixes.
Full suite green.

**Upstreaming:** PR-worthy — upstream's MLLM batch path has the identical call;
alternatively an mlx-vlm fix (make mistral3's `mask` optional like every other
arch) obsoletes it.

---

## 69. `fix(mllm): pixel cache must copy extra_kwargs, not alias the request's dict`

**Files:** `vllm_mlx/vision_embedding_cache.py`, `tests/test_vision_embedding_cache_aliasing.py` (new)

Second find of the 2026-07-30 sweep, exposed by the same mistral3 run once #68
let the encode proceed. `set_pixel_cache` stored the request's `extra_kwargs`
dict **by reference**; `_run_vision_encoding` clears that dict after the encode
(to release pixel buffers, issue #442 hygiene) — emptying the cached entry too.
Every pixel-cache **HIT** then replayed the model call without the processor's
arch-specific kwargs. Invisible on glm4v/qwen* (their processors leave
`extra_kwargs` empty once `image_grid_thw` is popped), but mistral3 carries
`image_sizes` there: the HIT path crashed patch_merger with `TypeError:
'NoneType' object is not iterable` → same-image re-asks failed 100% on
Devstral/Mistral-Small while the first ask succeeded.

Fix: defensive `dict(extra_kwargs)` at store time (the HIT path already copies
on read). One line plus a comment.

**Verified:** 2 new tests (caller-side `clear()` leaves the stored entry
intact; `None` stored as `{}`). Live: Devstral 14/14 e2e smoke incl. the
same-image re-ask with `pixel_cache_hits=1`. Full suite green.

**Upstreaming:** PR-worthy — upstream stores the same reference.

---

## 70. `fix(embeddings): release MLX buffers after each batch` — cherry-pick of upstream #667 — **RETIRED (in base as of `d96458c`)**

> Auto-dropped at the 2026-08-03 rebase as patch-equivalent to upstream `6b41b1a`. Section retained for history; the fix is unchanged, it just comes from upstream now.

**Files:** `vllm_mlx/embedding.py`, `tests/test_embeddings.py`

Cherry-pick of upstream [`6b41b1a`](https://github.com/waybarrios/vllm-mlx/commit/6b41b1a) (#667, Yury Fediai). `/v1/embeddings` never called `mx.clear_cache()`, unlike every LLM path, so the MLX allocator pool retained every Metal buffer size it had ever seen. `EmbeddingEngine.embed` tokenizes with `padding=True`, so the sequence length — and therefore the requested buffer size — varies with the longest text in each batch; nearly every request asks for a size the pool has never seen and cannot reuse, so it only grows. Upstream measured ~70 MB retained per input text, taking a fresh process from 2.3 GB to 24 GB over 320 texts, and a week-old production process to 50 GB (49 GB of it IOAccelerator, nothing reclaimable). One `mx.clear_cache()` after `.tolist()` keeps the same run flat at ~3.5 GB with unchanged throughput (19.2 vs 19.1 texts/s).

**Why it bites us specifically:** the embedding route is the one remaining fleet route that is *not* on BatchedEngine (see CLAUDE.md), so it never inherited the LLM paths' `clear_cache()` discipline, and llama-swap keeps it resident for long stretches — exactly the week-old-process shape upstream measured. This is an unbounded RSS leak on a box with a hard ~60 GB wired wall (see the `deep-research-2026-07` finding), on a route that competes for that wall with every model swap.

**Conflict resolved:** `tests/test_embeddings.py` — upstream's new test landed on the same lines as our patch #41 (`embedding-truncation-from-config`) tests. Kept both; upstream's test was restyled to the fork's `patch.object(engine, "_ensure_loaded")` idiom instead of its `load`/`is_loaded` decorator pair, so it matches the surrounding file.

**Verified:** full suite 2548 passed / 29 skipped / 0 failed.

**Upstreaming:** already upstream — collapses automatically at the next rebase.

---

## 71. `fix(server): preserve active streaming responses` — cherry-pick of upstream #666 — **RETIRED (in base as of `d96458c`)**

> Auto-dropped at the 2026-08-03 rebase as patch-equivalent to upstream `4a8d94b`. Section retained for history; the fix is unchanged, it just comes from upstream now.

**Files:** `vllm_mlx/server.py`, `tests/test_server.py`

Cherry-pick of upstream [`4a8d94b`](https://github.com/waybarrios/vllm-mlx/commit/4a8d94b) (#666, Thump604). `_disconnect_guard` enforced `--timeout` as an **absolute wall-clock ceiling** on a streaming request: once elapsed time crossed it, the stream was killed regardless of whether the generator was still producing tokens. #666 reinterprets the same value as an **inactivity** bound — the clock resets on every chunk (`last_chunk_at`), and the `asyncio.wait` slice becomes `min(heartbeat_interval, _chunk_timeout - idle_seconds)` so the guard still wakes in time to fire. A stream that keeps producing output now runs to completion; a genuinely wedged one still dies.

**Why it bites us specifically:** this is a live constraint on our deep-context fleet, not a theoretical one. Under the old semantics a request had to fit *prefill plus its entire decode* inside one budget. The `context-envelope-27b` ladder measured 112K at **967 s TTFT** against a route `--timeout 1200` — so a healthy 112K stream had only ~230 s of decode headroom before the guard cut it mid-generation, and a long answer would be truncated with no error the client could distinguish from a normal stop. That failure mode is now gone: decode length no longer consumes the budget at all.

**What it does *not* fix — checked against the ladder, don't over-claim it.** The 128K entry died at "exactly 1200.5 s, **0 tokens**", i.e. mid-prefill. Prefill emits no chunks, and upstream is explicit that heartbeats force ASGI writes but **do not count as generator progress** — so `last_chunk_at` never advances during prefill and the guard still fires at 1200 s of it. The bound simply changes from *total* to *TTFT, and separately each inter-token gap*. **Cold-prefill ceilings are therefore unchanged**, and the recorded 128K death stands as measured. The 45GB-class ~160K Metal-OOM wall (patch #50) is likewise untouched — that one is memory, not time.

**Net effect on the fleet caps:** the ladder caps (27B-8bit 96K, 27B-4bit 112K, Coder/Next-80B 128K) were set on cold-prefill TTFT, which this does not move — so **no cap changes**. What improves is the safety margin for long *generations* at existing depths, which is where the guard was silently truncating.

**Non-streaming path deliberately unchanged:** `_start_request_budget` / `_remaining_request_timeout` keep absolute-deadline semantics for non-streaming handlers, which is correct — a non-streaming request emits no progress signal, so an absolute bound is the only bound available.

**Verified:** applied clean on both files. Full suite 2548 passed / 29 skipped / 0 failed (includes upstream's 3 new guard tests).

**Upstreaming:** already upstream — collapses automatically at the next rebase.

---

## 72. `fix(gpt-oss): parse tool calls from pre-clean text` — non-streaming harmony tool calling

**Files:** `vllm_mlx/engine/base.py`, `vllm_mlx/engine/simple.py`, `vllm_mlx/engine/batched.py`, `vllm_mlx/server.py`, `tests/test_harmony_raw_text_parsing.py`

Non-streaming `gpt-oss-20b` tool calling returned reasoning prose as `content` with `tool_calls` absent, on **every** request. Reported as "harmony structural tokens are swallowed during detokenization"; that diagnosis was wrong at two layers and is recorded here so it is not re-investigated.

**Not the tokenizer.** Probed on the deployed stack (transformers 5.14.1): all seven harmony control tokens are in vocab with `special=True`, decode to themselves, survive a full encode/decode round-trip, and survive `NaiveStreamingDetokenizer` — the exact path `scheduler.py` uses. Only `skip_special_tokens=True` strips them, and nothing in the fork passes it. The 2026-08-03 `transformers` bump is **exonerated**.

**Not the parser, and not the prompt.** `HarmonyToolParser.extract_tool_calls()` extracts the call correctly from raw model output. `render_messages()` produces canonical harmony, and raw `mlx_lm` fed the byte-identical 138-token server prompt emits a textbook `<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{...}` block.

**The actual cause:** both engines run `clean_output_text()` over their final text *before* returning `GenerationOutput`, and the server then parsed `output.text`. For harmony output `_clean_gpt_oss_output()` deletes whole structural blocks — the entire `<|channel|>commentary …<|message|>` header and `<|start|>assistant` — leaving only the bare argument JSON plus a stray `<|end|>` (that orphaned `<|end|>` is the live fingerprint). The parser was handed text from which every anchor it matches on had already been removed, so it could never fire. Engine-agnostic, which is why it reproduced identically on SimpleEngine and BatchedEngine.

**Fix:** carry the pre-clean text on `GenerationOutput.raw_text` and parse from it via `_parse_source_text()`, falling back to `text` when absent. `clean_output_text` is upstream's no-reasoning-parser fallback and is **deliberately untouched** — an earlier attempt to fix this by editing `api/utils.py` fought that design and broke two upstream tests. Content is re-cleaned downstream, so this changes what the parsers match on, not what clients receive.

**Verified live on the Studio** (spare ports, patched package shadowed via `PYTHONPATH`, production site-packages untouched). Neutral prompt, 4 runs each:

| Config | structured `tool_calls` |
|---|---|
| prod `:8080`, unpatched, BatchedEngine | **0/4** |
| patched, SimpleEngine | 3/4 (1 loss to the ramble below) |
| patched, BatchedEngine + prod flags/env | **4/4** |

Payload is correct OpenAI shape: `finish_reason="tool_calls"`, `content: null`, `reasoning_content` populated, `arguments={"location": "Tokyo"}`. Suite 2586 passed / 29 skipped / 26 deselected — unchanged from baseline.

**Two adjacent findings, deliberately NOT fixed here:**

- **`BatchedEngine` never uses harmony rendering.** `_apply_chat_template()` has no harmony branch, so `engine.use_harmony_rendering` (set by `_detect_harmony_rendering()`) is a **no-op on every batched route** — #581's renderer only ever reached `SimpleEngine.stream_chat()`. Latent since the 2026-07-09 fleet flip. Low severity today: the Jinja render differs from the harmony render only by a `Current date:` line (138 vs 127 tokens) and both generate correctly. It matters for multi-turn tool conversations, where #568's whole point was reconstructing prior `tool_calls` into the commentary channel rather than `[Calling tool: …]` bracket text. Worth a follow-up patch.
- **gpt-oss rambles on some prompts** until it exhausts `max_tokens` without reaching the commentary channel. This is **model behaviour, not a fork defect** — raw `mlx_lm` rambles on the same prompt. Compounding it: batched sampling is reproducible (identical requests at `temperature=1.0` return byte-identical output; `temperature=0.0` differs, so temperature *is* honored), meaning a degenerate generation repeats exactly on retry rather than resampling out of it. That is why the route looked deterministically broken.

**Upstreaming:** candidate. The bug exists upstream — `clean_output_text` runs in the engines there too — but the fix touches `GenerationOutput`, so it needs a small RFC rather than a drive-by PR.

---

## Future work / prospects

Fork-side follow-ups:

- **From the 2026-09-16..21 memory-safety series (#103–#108)** — status and evidence in [`docs/fork/improvement-plan-2026-09-16.md`](docs/fork/improvement-plan-2026-09-16.md); none urgent:
  - **Verify "warm == cold byte-identical" on the 27B for multi-turn chains.** On hybrid `Qwen3.5-4B-4bit` a later turn of an all-restores pass differed from the first pass ~20 tokens in, *identically on unpatched code*: a different restore position means different prefill chunk boundaries through the GDN recurrence → ~1e-6 drift → an argmax tie flips. Run the standard gate recipe once on the 27B before leaning on the claim. **2026-10-14, measured on the MLLM prefix cache (GLM-4.6V, spare port, T=0, 3 conversations):** a cold full prefill of turn 2 disagreed with the original prefix-hit answer in 2/3. After a restart, the exact re-ask (restore all + recompute the last token) matched cold in one case and the original in another. Warm in-process re-asks always repeated the original, because they reuse the very entry it stored. The disk round trip is **bit-exact** (in-process: reloaded KV == in-memory KV, disk logits == warm logits, max |Δ| 0.000000). The variance comes from three numerically different but equally valid compute paths (cold prefill / prefix + chunk / exact rewind-1; last-token logits differ by up to 0.25) hitting a near-tie ("most expensive **item** is" vs "most expensive is", the same flip each time). This is inherent to any prefix cache without batch-invariant kernels, not a cache bug.
  - **Exempt the first post-system message boundary from `boundary_min_step` thinning (#88).** Requests sharing only a ~1K-token system prompt miss entirely: the boundary is thinned and the uniform interval is 2048, so no checkpoint ≤ the LCP exists. (A 3.3K system prompt is unaffected — it has the 2048 checkpoint.)
  - ~~**SSD checkpoint dedup.**~~ **Measured 2026-10-13 and not built** (#140): cross-entry dedup saves only 1.12× on the real stores. The disk waste was inside each entry (dead tip and end-of-prompt cluster checkpoints, 31 of 167 GB), which #140 prunes. Re-run `scripts/fork/ssd_dedup_audit.py` if traffic shifts to many sessions under one long system prompt. Do **not** reach for bf16 state, which would fail the T=0 gate.
  - **Spill-queue cap vs three deep chains finishing together.** 9 GB fits two 60K entries; the third is dropped (seen once at the end of stress run 3). Raise to ~13 only if `MacStudioLLMSpillsDroppedNotWritten` shows it in real traffic.
  - **#104 residuals:** streaming `PromptTooLong` still arrives as 200 + an error frame (see the next item); an out-of-band `/cancel` ends without a terminal chunk.
  - **#105/#106 calibration for other routes:** the solo guard and the projected gate are armed only on Qwen3.8-27B-4bit. The 8-bit sibling needs the same env block; the 45 GB-weight class (Coder-Next / Next-80B) needs its chunk transient and bytes/token *measured* first — that is where the guard would actually bound (61.2 − 45 − transient leaves single-digit GB for KV).
  - **#107's pin and lazy-SSD-fallback paths have never fired in live traffic** (three stress runs: every deep hit came via the ordinary SSD promote, because the RAM bag had already turned over by enqueue). They are covered by tests and the real-server e2e; treat a first live `lazy_ssd_fallbacks` / `pinned_entries` > 0 as worth a look, not as proven.
  - **Cross-process memory guard:** not built — downgraded by evidence (the 09-16 storm was not cross-process; llama-swap ping-pongs the HA 35B and the 27B, they never co-reside). Revisit only on an observed co-resident OOM.
- **Prefix-cache media-key (vision phase B, plan P19; deferred 2026-07-29 per Tim).** Re-enable KV prefix caching for media-bearing requests on the batched MLLM path: prepend a fingerprint derived from the SHA-256 media content hash (already computed per request by `vision_embedding_cache.get/set_pixel_cache` and currently discarded) to the token key — prefix, not suffix, because `MemoryAwarePrefixCache` LCP-matches — and persist the row's `rope_delta` (#57) on the entry so a restored prefill decodes with the original delta. Bump the MLLM SSD namespace again on landing. **Trigger to pull it forward:** `memory_aware_cache` hits pinned at 0 on a vision route while the same image repeats (multi-turn-over-one-image traffic); one-shot different-image traffic gains nothing. Until then, phase A (#56) stands: media never store/fetch; the pixel cache still absorbs re-sent images' preprocessing.
- **Pre-stream prompt-ceiling estimate (both branches, #62 residual):** `raise_if_serialized_busy(request_id, *, prompt_token_estimate=None)` + a cheap server-side text-token estimate in the three stream handlers, so oversized streaming prompts 400 before SSE headers instead of dying mid-stream. Applies equally to the LLM branch (#50 has the same gap).

### Upstream review 2026-08-03 — the rest of `0dd1157..d96458c`

> **SUPERSEDED the same day by the full rebase onto `d96458c`** (see the rebase note at the top). Everything below was written when the plan was cherry-picks only; all 8 commits are now in the base, including the mlx-vlm floor bump this section argued against. Kept for the reasoning, not as current policy.

Upstream moved for the first time in a month (8 commits; base was frozen at
`0dd1157` since 2026-06). Two were taken as patches #70/#71 above. The other six
are **no-action**, recorded so the next review doesn't re-litigate them:

- **`52b617a` feat(mtp): sampled concurrent MLLM decoding (#662)** — the big one
  (679 lines, `mllm_batch_generator.py`). Inert for us: MTP/speculative decoding
  was **measured dead on M-series** (0.5–0.76×, see `spec-decoding-dead-on-mseries`)
  and we run no MTP route. It does churn the MLLM batch generator heavily, which
  is patch #57's (`mllm-per-row-rope-deltas`) neighbourhood — **rebase landmine,
  expect conflicts there next rebase.**
- **`d96458c` Qwen MTP shard prefixes (#664)** — same reason; MTP-only.
- **`87ea13d` + `f8c5b47` mlx-vlm floor 0.6.5 / drop 0.6.4 exclusion** — **do not
  take blind.** We pin `!= 0.6.4` for a measured reason (corrupt re-sanitised
  Qwen3.5 weights, patch #49); upstream now *requires* `>= 0.6.5`, which would
  force an upgrade off the Studio's verified 0.6.3. Bumping the floor is a
  deploy-time decision needing a re-verify of the vision fleet (the 6-arch sweep
  in `vision-series-phase1`), not a doc-level cherry-pick. Deferred.
- **`bb03785` drop duplicate cache-guard test (#655)** — a one-line assertion on
  a test whose subject (`_supports_system_kv_cache` guard in `simple.py`) our
  patch #12 denylist already supersedes. No value.
- **`94c008b` request-local Poolside parser (#644)** — new vendor tool/reasoning
  parser for a model we don't serve. It does refactor ~200 lines of `server.py`
  parser dispatch — **second rebase landmine**, adjacent to patches #27/#46/#47.

Open upstream PRs/issues worth tracking — not yet applied here, with the reasoning:

- **[PR #629](https://github.com/waybarrios/vllm-mlx/pull/629) — natural-stop `finish_reason="stop"` (2026-07-07 review).** Byte-identical to our patch #3 (`483b0e2`), independently rediscovered upstream (issue #628). **When it merges, patch #3 auto-retires at the rebase.** Worth a supporting comment with our production experience.

- **[PR #610](https://github.com/waybarrios/vllm-mlx/pull/610) — MLLM text-route EOS set (2026-07-07 review). Likely to merge soon** (collaborator-approved, owner pushed a commit to it). Its core is already ours: patch #21 covers the EOS union (live-verified on gemma-4), patch #27 the reasoning-marker paths, patch #47 took its two streaming hunks verbatim. **Rebase plan:** reject its two `simple.py` hunks (they land in the #4/#21 cache regions); **adopt** its `mllm_scheduler.py` refactor + `utils/tokenizer.py` `collect_eos_token_ids` (strict supersets of our generation_config-only readers — then point `wrap_tokenizer_with_eos` at the shared helper to gain the `config.json` read); patch #47's hunks auto-collapse. Its `prompt_tokens` fix for the text route is a still-open cosmetic gap on our side.

- **[PR #601](https://github.com/waybarrios/vllm-mlx/pull/601) — guard `--mllm` × continuous batching. LANDMINE for patch #30.** Irrelevant as filed (we use `--text-only`, not `--mllm`), but the owner asked for it to be **widened to `is_mllm_model(model_name)`** — that form would falsely reject our production Qwen3.6-27B `--text-only --continuous-batching` deploy. If it merges widened, the rebase must add an `and not force_text_only` carve-out.

- **[PR #574](https://github.com/waybarrios/vllm-mlx/pull/574) — SimpleEngine prefix trie cache (2026-07-07 review).** Stalled (owner demanded a semantic rewire against the multi-slot LRU; author silent ~1 month). Redundant with our grow-on-HIT stack (#9/#13/#19) on system prefixes, double-memory, hybrid-trim risk; as shipped it's even nested under `has_system`, so it can't serve the one niche (no-system growing prefixes) that could complement us. **Policy when it merges: reject the `simple.py` hunk wholesale (the #541 precedent).** Worth stealing: its exact-fit guard idea → audit that our restore paths never hand `stream_generate` an empty prompt on a 100%-prefix hit; its `NoFetchTrie` layering-assertion test pattern.

- **[PR #497](https://github.com/waybarrios/vllm-mlx/pull/497) — Qwen tool streaming recovery. CLOSED upstream without merging (confirmed 2026-08-10).** Empty-wrapper guard was taken as patch #46, which is therefore **permanent** rather than pending-retirement. The scheduler/server "post-tool cumulative-text" piece was under unaddressed owner CHANGES-REQUESTED (O(n²) copy, full model_dump) and collided with our scheduler finalization + patch #27 — moot now that the PR is closed. Nothing to track; entry kept so the closure isn't rediscovered.

- **[PR #541](https://github.com/waybarrios/vllm-mlx/pull/541) — multi-slot LRU for system-KV. MERGED upstream (commit `1656c15`), now in our base as of the 2026-05-29 rebase.** Its `simple.py` changes are superseded by our patch #13 (rejected during the rebase — see the rebase note at the top of this file). #541's version starts from PR #523's single-slot cache with no grow-on-HIT, and re-introduces the allowlist probe that gates off hybrid ArraysCache models (which our patch #12 denylist fixes). Our #13 is a strict superset, so we keep ours. If upstream's structure later diverges in a way worth adopting, reconciliation would mean re-layering grow-on-HIT (#9) + denylist probe (#12) + longest-prefix-match (#9) on top of upstream's OrderedDict — non-trivial; defer until there's a concrete upstream improvement to fold in.

- **SSD persistence for system-KV snapshot — IMPLEMENTED as patch #16** (see above). Design notes in [`docs/fork/DESIGN-system-kv-ssd.md`](docs/fork/DESIGN-system-kv-ssd.md); note the implementation diverges from the doc on two points the build surfaced: (1) MLX-native safetensors instead of the numpy `ssd_cache` serializers (they crash on bf16), and (2) write-through-on-store instead of spill-on-eviction (survives SIGKILL). Remaining: end-to-end real-model A/B in an idle window, then a week of metrics before considering whether to drop the `ttl` 3600 workaround.

- **[PR #233](https://github.com/waybarrios/vllm-mlx/pull/233) — TurboQuant KV cache compression (4.6×).** **CLOSED upstream without merging (checked 2026-06-09)** — dropped from tracking. If KV-compression pressure returns (more agent prefixes than the 64 GB envelope holds), re-evaluate whatever upstream's then-current approach is rather than resurrecting this branch.

- **[PR #528](https://github.com/waybarrios/vllm-mlx/pull/528) — canonicalize volatile system headers. MERGED upstream (`177f0bf`) and already in our base** (checked 2026-06-09). Strips `x-anthropic-billing-header` rotating tokens from Chat Completions + Responses system prompts. **Remaining open question is now empirical:** run one opencode session with `VLLM_MLX_DEBUG_PROMPT_CAPTURE=1` (patch #17) and diff two consecutive turns' system prefixes to confirm no *other* volatile content (timestamps, session ids, tool reordering) is defeating longest-prefix HITs.

- **[Issue #502](https://github.com/waybarrios/vllm-mlx/issues/502) — DFlash speculative decoding for Qwen 3.5 / 3.6.** External block-diffusion draft model + verification against the target. Different shape from native MTP. Not implemented yet upstream; if it lands as a distinct backend, evaluate against our 27B-4bit dense + 35B-A3B MoE workloads.

- **[Issue #508](https://github.com/waybarrios/vllm-mlx/issues/508) — adaptive idle polling. PICKED UP 2026-07-07 as patch #44** (cherry-pick of PR #552 + abort symmetry + real event tests — see above).

PRs evaluated and rejected for our workload:

- **PR #424** (sampling defaults + short prefix-cache reuse fix) — touches `MemoryAwarePrefixCache` (BatchedEngine paged-cache path). We use SimpleEngine for the heavy models, so the fix doesn't bite us.
- **PR #449** (O(1) tool lookup in MCPExecutor) — relevant only with many MCP tools registered. We currently expose a small set (`mcp-search` DuckDuckGo proxy); the O(N) scan is not measurable here.

---

## Maintenance

### Rebase on upstream

```bash
git fetch upstream
git rebase upstream/main          # replays our patches on top of latest upstream
git push --force-with-lease       # update our fork
```

Conflicts that come up are usually in the same files (especially `vllm_mlx/engine/simple.py` which sees a lot of upstream churn around the cache code). Resolve in favor of preserving our patch intent; rerun smoke tests after.

**A rebase is not done until `tests/test_fork_invariants.py` is green AND its assertions were re-read against upstream's diff of the functions they touch.** A clean auto-merge proves nothing: upstream #683 merged without a conflict (2026-08-18 rebase) and silently disabled the hybrid bag's only concurrent store path for a month (#100), while every feature-level suite stayed green. That module pins the *conditions* fork semantics rest on — each test is named for its PATCHES.md number, and the #100 one is mutation-checked (it goes red when the carve-out is reverted to upstream's form). When a patch adds a guarantee upstream cannot see — a carve-out inside upstream's control flow, a cleanup upstream's error paths skip, a cross-thread assumption — add its test there in the same commit.

### Lint in CI checks changed lines only

`scripts/fork/black_changed_lines.py` replaces the whole-tree `black --check` in the `lint` job: ~44 files carry formatting drift from upstream rebases, reformatting them wholesale would be pure rebase-conflict surface, and a job that fails on every PR teaches everyone to merge past a red check (2026-09-17: a PR was merged before its lint log had been read). The script runs `black --line-ranges` over exactly the line ranges a change adds, keeps only the hunks that rewrite one of those lines (black expands a range to the whole statement, so one new key in a long dict literal would otherwise surface drift at its far end), and uses `--diff`, never `--check` — black caches a file as clean after a passing `--check --line-ranges` run and then reports it clean on a whole-file check. **`lint` is now expected to be green; a red `lint` means this change added drift — fix only the lines it prints.** `ruff` still checks the whole tree. Locally: `python scripts/fork/black_changed_lines.py origin/main`.

**Rebase force-pushes (2026-09-23).** A rebase makes `github.event.before` a commit that is not an ancestor of HEAD, and `before...HEAD` measures from the merge-base — the *old* upstream base — so every fork patch line counted as changed and `lint` went red on the rebase push (43 files, drift nobody added). When the base is not an ancestor, the script now diffs the two trees (`before..HEAD`): exactly what the push changed in content, i.e. upstream's window plus the conflict resolutions — drift a resolution introduces is still caught. Verified on the actual 2026-09-23 rebase (`backup/pre-rebase-2026-09-23` → `c122916`: red before, clean after) and pinned by `tests/test_black_changed_lines.py` (throwaway repo: rebase with pre-existing drift passes, rebase adding drift fails, ordinary push unchanged).

**On-box suite runs clean (2026-09-23).** Six tests failed on the Studio only, for environment reasons: five in `test_mcp_security` built configs for `npx`/`node`, which the Studio doesn't have (a module fixture now resolves whitelisted commands when absent — the tests check validation rules, not the host's PATH), and `test_106_a` compared cache state as flat arrays, while at mlx-lm `f4f3b57` (prod) `ArraysCache.state` is `(cache_list, left_padding, lengths)` (now compared recursively). **Note: a dev venv still on mlx-lm `9acef5f` tests the old state shape — keep it on the prod pin.**

### When a patch lands upstream

If upstream merges an equivalent fix, drop the corresponding commit:

```bash
git rebase -i upstream/main
# Remove or comment out the `pick <sha> patch: <name>` line for the upstreamed patch
```

Update this PATCHES.md accordingly (move the entry to a "Retired" section or just delete it with a note in the commit message).

### Edit an existing patch

```bash
# Edit the relevant file(s)
git commit --fixup <patch-commit-sha>
git rebase --interactive --autosquash <patch-commit-sha>^
git push --force-with-lease
```

The fixup commit gets squashed into the original patch commit during the autosquash rebase.

### Add a new patch

Make the change, commit with the `patch:` prefix:

```bash
git commit -m "patch: <short-name>"
# Optionally update PATCHES.md and NOTICE
git push origin main
```

### Test an unmerged upstream PR

```bash
git fetch upstream pull/NNN/head:pr-NNN
git rebase pr-NNN                 # apply our patches on top of the PR's branch
# Test locally, push a side branch if you want to share / CI it
```

If the PR breaks our patches (touches the same code), the rebase will surface the conflicts. Useful for catching upstream regressions early or vetting third-party contributions before they land.

---

## 73. `patch: fail-closed structured output via llguidance` — adaptation of upstream #636 — **RETIRED (in base as of `4b654c0`)**

> **RETIRED (recorded 2026-10-06; effective on the 2026-08-23 rebase).** Upstream merged #636 as `515dd142` (2026-08-20), first in base `4b654c0`. The remaining fork diff in `vllm_mlx/constrained/llguidance_schema_processor.py` / `json_schema_processor.py` is patch #89's `is_accepting()` stop-vs-grammar protocol, not #73. Section kept for history.

**Files:** `vllm_mlx/constrained/llguidance_schema_processor.py` (new), `vllm_mlx/constrained/json_schema_processor.py`, `vllm_mlx/constrained/__init__.py`, `vllm_mlx/api/tool_calling.py`, `vllm_mlx/server.py`, `pyproject.toml`, `tests/test_constrained_decoding.py`, `tests/test_structured_output.py`, `tests/test_server.py`

Adapts upstream open PR [#636](https://github.com/waybarrios/vllm-mlx/pull/636) (fail-open structured-output fix). Before this patch the fork's `response_format` enforcement was **lm-format-enforcer and failed open**: a streaming `json_object` request could return an array root with `finish_reason=stop`, numeric `minimum`/`maximum` were violated during decode, and an empty allowed-token set surfaced as HTTP 500 mid-stream. The 2026-08-17 ecosystem research (docs/fork/improvement-roadmap-2026-08.md) independently ranked "structured output via llguidance" the fork's #1 missing capability — LMFE is in maintenance mode and the slowest of the field; llguidance is ~50µs/token CPU-side (noise against 10–80ms/token MLX decode) and is the engine vLLM/SGLang/llama.cpp/mistral.rs standardized on.

**What the patch does** (PR #636's design, unchanged): strict `json_schema` routes through a **request-local llguidance matcher** (`LLGuidanceJSONSchemaLogitsProcessor`) with MLX token masking via `llguidance.mlx` bitmasks, padded-vocab handling, schema-aware EOS (EOS before schema completion = `ConstrainedDecodingError`), and a bounded non-progress whitespace guard. `json_object` keeps the LMFE path but now requires an **object root**. Constrained-decoder setup/execution failures **fail closed** (HTTP error) instead of degrading to unconstrained generation. Streaming structured-output requests are **collected server-side before the 200 goes out** (`_build_chat_streaming_response`), so schema violations become HTTP errors, not mid-SSE breaks; buffered final validation stays the HTTP success boundary.

**Fork-merge deltas vs the PR** (2 conflicts, both in `server.py`): the fork's `_probe_engine_busy` pre-admission probe is kept ahead of the new streaming builder, and the fork's `_streaming_json_fence_stripper` helper replaces the PR's inlined fence-stripper block (the PR's `response_format_content` accumulator added beside it). Everything else applied clean — `constrained/` carried no fork patches.

**Dependency:** `llguidance>=1.7.6` (abi3 macOS-arm64 wheel; was already present in the Studio venv).

**Verification:** full suite 2786 passed / 36 skipped / 30 deselected (includes the PR's 222-test structured/server suite: object-root rejection, numeric-range masking, fail-closed setup errors, EOS-before-complete, whitespace-runaway guard). Live verification on the Studio owed at next deploy: repeat the PR's Jobs-shaped strict-schema request against a production route.

**Follow-up recorded, not built:** strict tool-argument schemas (constrain tool-call args JSON to the declared tool schema during decode — mistral.rs precedent, XGrammar-2 TagDispatch pattern); the roadmap doc carries it as the natural extension.

**Upstreaming:** none needed — #636 merged (see note above).

---

## 74. `patch: observability — eviction-timing histograms, counter mirrors, /health/ready`

**Files:** `vllm_mlx/system_kv.py`, `vllm_mlx/batched_system_kv.py`, `vllm_mlx/metrics.py`, `vllm_mlx/server.py`, `tests/test_observability_metrics.py` (new)

Executes Tier-1 item 2 of docs/fork/improvement-roadmap-2026-08.md — and with it the **instrument-first mandate** of the prefix-cache landscape verdict (docs/fork/prefix-caching-landscape-2026-08.md): the one real gap identified there was recency-only eviction, and the verdict was to measure whether LRU is ever wrong on this box before building anything smarter. This patch is that measurement.

**1. Entry-lifecycle timing** (`CacheTimingRecorder` in `system_kv.py`, wired into both caches): four histograms —
- `vllm_mlx_cache_entry_lifetime_seconds` (store → evict),
- `vllm_mlx_cache_entry_idle_before_evict_seconds` (last use → evict),
- `vllm_mlx_cache_entry_reuse_gap_seconds` (consecutive-use gap),
- `vllm_mlx_cache_evict_to_reuse_gap_seconds` — the verdict metric: a bounded **tombstone map keyed by content identity** (token-chain hash, not insertion seq — a re-store of an evicted chain must match) records the gap between evicting an entry and having to re-prefill the same chain. **Traffic here = the eviction policy discarded something still needed.** If it stays empty while `idle_before_evict` sits far above every `reuse_gap`, LRU is never wrong here and no Marconi-style scoring is warranted.

Wiring: `SystemKVManager` (store_snapshot/store_extended, record_hit/record_partial_hit, both evict loops) and `BatchedSystemKV` (insert, LRU-touch hit, budget + pressure evictions; **absorbed/subsumed entries call `forget()`** — the chain lives on merged into a longer entry, neither hit nor loss). Recorders self-register in a module WeakSet; the exporter drains them at scrape with zero engine plumbing. All containers bounded (1024 obs / 1024 tombstones / 4096 live).

**2. Counter mirrors** — the cumulative cache stats were exported as **gauges**, which PromQL cannot window (`rate()` needs Counter reset semantics; a precomputed `hit_rate` gauge can't be time-aligned at all — the vLLM v1 metrics design calls this out as the anti-pattern). New: `vllm_mlx_cache_events_total{event=hit|miss|eviction|partial_hit|pressure_eviction|ssd_promote}` and `vllm_mlx_cache_saved_tokens_total{kind=full|partial}`, fed by a scrape-time **delta bridge** (cumulative snapshot → `inc(delta)`; a value going backwards = in-process reset, counted from zero). All existing gauges kept — dashboards unbroken. Also new: `vllm_mlx_finish_reasons_total{endpoint,finish_reason}` (stop/length/tool_calls visibility — would have shown the #72 gpt-oss breakage as a vanished `tool_calls` rate) via an optional `finish_reason` on `InferenceTracker.finish`, and `vllm_mlx_metal_resource_limit` + `vllm_mlx_metal_recommended_working_set_bytes`.

**Known limitation, recorded honestly:** MLX exposes only the resource-limit **ceiling** (~499k), not the live Metal buffer count — the `[metal::malloc] Resource limit exceeded` crash class (mlx-lm #1332, a buffer-COUNT limit that byte-denominated relief #48 cannot see) still has no live gauge. Mitigations remain code-side (no per-step concat without eval); revisit when mlx main's residency-set restructure (#4211) lands.

**3. `/health/ready`** — `/health` is liveness and answers 200 while the engine is wedged (the 2026-07-14 llama-swap incident: process alive, every request starved). The new endpoint follows the vLLM readiness convention: a real **1-token forward pass** (`engine.generate(prompt="ok", max_tokens=1)`, timeout `VLLM_MLX_READY_TIMEOUT_S`=20s) — but **only when the engine is idle**: a busy engine (num_running/num_waiting > 0, or `EngineBusy` raced) is ready by definition and the probe must never queue behind real traffic. 503 with a reason on timeout/failure/empty output.

**Verification:** suite green (2804 passed / 36 skipped / 30 deselected); 18 new tests pin the recorder semantics (tombstone round-trip, forget-is-silent, bounds), the delta bridge (monotonic across in-process resets), histogram drain, finish-reason labels, and all five /health/ready behaviors.

**Deployment note:** llama-swap health checks can move to `/health/ready` per-route once deployed; the Grafana eviction panel wants `histogram_quantile` over `idle_before_evict` vs `reuse_gap` plus a singlestat on `rate(vllm_mlx_cache_evict_to_reuse_gap_seconds_count[1d])` — that last number staying at zero closes the eviction question.

**Upstreaming:** the recorder + counter mirrors are upstream-general; candidate for a branch after Studio soak.

---

## 75. `patch: batched-harmony-rendering` — BatchedEngine honors `use_harmony_rendering`

**Files:** `vllm_mlx/engine/batched.py`, `tests/test_batched_harmony_rendering.py` (new)

Closes known-open item (1) from the #72 record: the server sets `engine.use_harmony_rendering` on every engine, but `BatchedEngine._apply_chat_template()` had no harmony branch — #581's renderer only ever reached SimpleEngine, so the flag was **a no-op on every batched route** since the 2026-07-09 fleet flip. Benign for single-turn (the Jinja render differs only by a `Current date:` line), but multi-turn tool conversations — what #568's renderer exists for — rendered structural `tool_calls` history lossily on the deployed gpt-oss route.

**Fix:** mirror SimpleEngine's branch at the top of `_apply_chat_template()` — after tool-call-argument normalization (which wraps the same `normalize_messages_for_chat_template` SimpleEngine feeds the renderer), if the flag is set and the request carries no media, render via `harmony_render.render_messages(messages, tools=..., reasoning_effort=chat_template_kwargs.get("reasoning_effort"))`. Media-bearing requests fall through to the template path (harmony models are text-only; MLLM semantics untouched). The batched call site passes original messages (media is extracted separately), so `tool_calls` history arrives intact.

**Cache note:** no batched-cache gate needed, unlike SimpleEngine's `cache_blocking_controls` entry — the batched system-KV keys on raw token chains (LCP + checkpoints), not template-family prefix markers, so a harmony-rendered prompt caches like any other. gpt-oss has run batched+cache since 2026-07-02 (Jinja render); this changes the prompt text, not cache semantics.

**Verification:** 4 new tests (harmony render replaces Jinja + preserves `to=functions.X` commentary structure; `reasoning_effort`/`tools` forwarding; media fall-through; flag-off unchanged); full suite green. Live gpt-oss multi-turn tool call through llama-swap owed at next deploy.

**Upstreaming:** candidate — upstream's BatchedEngine has the same gap.

---

## 76. `patch: reasoning-effort-forwarding` — the OpenAI parameter reaches the chat template

**Files:** `vllm_mlx/utils/reasoning_effort.py` (new), `vllm_mlx/server.py`, `vllm_mlx/engine/simple.py`, `vllm_mlx/engine/batched.py`, `tests/test_reasoning_effort_forwarding.py` (new), `README.md`

`server.py` translated `reasoning_effort` for exactly one value — `"none"` → `chat_template_kwargs.enable_thinking=False`. Every other value (`low`/`medium`/`high`/`xhigh`) was accepted by the API model (`api/models.py:228`) and then **silently dropped**. Two production consequences:

1. opencode sends `reasoningEffort: "high"` per model. It reached the server and went nowhere, so Qwen3.8-27B ran at its chat template's `xhigh` **default** on every request — that model's dominant documented failure mode (runaway thinking, ~22K reasoning tokens for 3K of output; reported loops in this family occur inside the `<think>` block). The workaround was hardcoding `chat_template_kwargs: {reasoning_effort: "medium"}` in the LiteLLM route, which makes per-request switching impossible.
2. Claude Code 2.1.235 sends `reasoning_effort: "high"` by default. Qwen3.8's template accepts **only** `xhigh|medium|low` and calls `raise_exception()` otherwise ([Qwen3.8-27B discussion #147](https://huggingface.co/Qwen/Qwen3.8-27B/discussions/147)), so a naive forward turns every Claude Code request into an HTTP 500.

**What the patch does.** `server.py` forwards the parameter into `chat_template_kwargs["reasoning_effort"]`, and both engines normalize it against the model's own template vocabulary immediately before rendering.

**Precedence** — request `chat_template_kwargs` > request `reasoning_effort` > server default (`--default-chat-template-kwargs`) > empty. An explicit per-request `chat_template_kwargs` still wins, preserving `_resolve_chat_template_kwargs`'s contract. The OpenAI parameter is deliberately slotted **above** the server default: a CLI default is a fallback, and if it outranked the per-request parameter then per-request switching — the entire point — would still be impossible. Note for the infra repo: a `--default-chat-template-kwargs '{"reasoning_effort": ...}'` rail is now overridable per request.

`"none"` keeps its established meaning exactly (`enable_thinking=False`, Home Assistant's conversation route depends on it) and is never forwarded as a level — no template family accepts it as one.

**Fail-safe design — (a) introspect, with (b) as backstop.** The brief offered two designs; this takes (a) as primary and keeps (b) underneath, because they answer different questions:

- **(a) Introspection** is the only one that can *fix* a value rather than discard it. `template_effort_vocabulary()` extracts the accepted tuple from the Jinja source (cached per template, `lru_cache`), which is what makes `high → xhigh` possible. Catch-and-retry can only ever drop, so on Qwen3.8 + Claude Code it would silently pin every request to the `xhigh` default — the exact runaway-thinking bug this patch exists to fix. It also costs nothing per request and needs no wasted render.
- **(b) Catch-and-retry** covers templates whose vocabulary the probe can't parse. `render_with_effort_fallback()` renders, and on failure retries once without the kwarg, warning **once per model**. If the retry also fails the *original* exception is re-raised, so unrelated template breakage is never masked.

Both directions of a probe error are safe: too narrow a vocabulary drops the kwarg (template default applies), too wide a one forwards a bad value into the backstop. Neither produces a 500.

**Presence test is vLLM's, value normalization is ours.** The field survey behind this patch:

| engine | behaviour |
| --- | --- |
| llama.cpp | `none` disables thinking; otherwise "the value is made available to the jinja template" — verbatim, unvalidated. This is precisely the configuration that 500s on Qwen3.8. |
| vLLM | maps `reasoning_effort` onto an `enable_thinking` **bool** (low/medium/high → true, none → false), explicit `chat_template_kwargs` winning, then filters every kwarg through `resolve_chat_template_kwargs` = `jinja2.meta.find_undeclared_variables(template)` ∩ the `apply_chat_template` signature. **Variable**-level filtering. |
| SGLang | server-wide `--chat-template-kwargs` plus per-request `chat_template_kwargs`; no value validation. |

So the "does this template read `reasoning_effort`" test here is vLLM's mechanism (`jinja2.meta`, not a substring match — it correctly ignores `{% set resolved_reasoning_effort = ... %}` and mentions inside string literals), guarded against vLLM's own [#36907](https://github.com/vllm-project/vllm/issues/36907): a bare template *name* is valid trivial Jinja whose empty variable set would otherwise read as "declares nothing" and drop every kwarg. An inconclusive parse returns *unknown* (forward + backstop), never *absent*.

The **value**-vocabulary layer on top is fork-specific — no upstream engine does it, because none of them has a fleet whose default model raises on the OpenAI default value. Mapping table: `high↔xhigh` and `low↔minimal` fold onto each other (same end of the scale); `medium` has no unambiguous neighbour, so a template without it gets the kwarg dropped rather than a coin flip between low and high. Non-string values (an explicit `{"reasoning_effort": null}`) are dropped too — `default()` only fires on *undefined*, so a literal `None` would otherwise reach `None not in ('xhigh', …)` and raise.

**Measured against real templates** (not just fixtures): Qwen3.8-27B → `{low, medium, xhigh}`, `high→xhigh`; gpt-oss-120b → unknown (interpolated with a default, never validated — nothing can raise, so pass through); Qwen3.6-27B / Qwen3.5-0.8B / GLM-4.6V-Flash → no `reasoning_effort` variable, kwarg dropped, template default applies.

**Harmony path.** Both engines' harmony branches (#75/#581) normalize against `HARMONY_EFFORT_LEVELS` (`low|medium|high`), so `xhigh` folds onto `high` instead of being swallowed by `render_messages`' `getattr` guard.

**Cache note.** On a backstop drop the kwarg is removed from the *caller's* `template_kwargs` too, not just the retry copy: SimpleEngine re-renders that same dict for the system-prefix divergence probe (`simple.py`, cf. `prompt_warmup._build_strict_prefix_string`), and a probe rendered with kwargs the real prompt didn't use derives a prefix that never matches — a silent system-KV miss on every request.

**Responses API — wired, not scoped out.** `ResponseReasoningConfig.effort` (`api/responses_models.py:34`) shares the chat-completions vocabulary, so `_responses_request_to_chat_request` now forwards it as `reasoning_effort` and it rides the identical normalization path. The "ignoring reasoning configuration" debug log still fires for the rest of the config (summaries, encrypted content), which remains unsupported.

**Deliberate divergence from vLLM:** we do *not* also inject `enable_thinking=True` for non-`none` efforts. vLLM does; on this fleet it would flip thinking on for templates that default it off, which is a behaviour change nobody asked for.

**Verification:** 35 new tests — vocabulary extraction (incl. the assignment-vs-read distinction and the #36907 guard), `high→xhigh`, drop-vs-passthrough-vs-unknown, non-string values, backstop retry / original-exception preservation / warn-once, four `BatchedEngine._apply_chat_template` integration tests rendering a real raising Qwen3.8-shaped template through the actual engine path, server precedence (incl. explicit-kwargs-wins, explicit-null-wins, `"none"` unchanged, server-default interaction), and Responses forwarding. Full suite green: **2855 passed, 24 skipped, 30 deselected**. Live per-request effort switch through llama-swap owed at next deploy; the LiteLLM `reasoning_effort` hardcode can come out then.

**Follow-up 2026-08-20 — resolution order corrected to "operator floor beats neighbour".** The first cut mapped an unsupported level onto its nearest neighbour, so on Qwen3.8 `high -> xhigh`. Two defects surfaced once the route carried `--default-chat-template-kwargs '{"reasoning_effort":"medium"}'`:

1. `xhigh` **is** Qwen3.8's template default, so `high` was observationally identical to sending nothing — and Claude Code sends `high` on every request. For the fork's most important client the patch was a **no-op**, leaving in place exactly the runaway-thinking mode it was written to prevent.
2. Worse, the engine's *drop* landed on the **template** default rather than the route's floor, so a garbage value bought **more** thinking than sending nothing (measured: `banana` -> 68 prompt tokens = xhigh, vs no-effort -> 26 = medium). The floor was silently defeated by any unsupported value.

Field check settled the fix: **no engine maps values.** llama.cpp forwards verbatim (and 500s); vLLM converts the top-level param to an `enable_thinking` **bool** and tells you to set the level through `chat_template_kwargs` / `--default-chat-template-kwargs` ([vLLM's own Qwen3.8 recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)); SGLang doesn't validate. `high -> xhigh` had no precedent — it was ours. So the resolution order is now vLLM-aligned:

    exact match -> route floor -> nearest neighbour -> drop

The floor is plumbed engine-ward through a reserved `chat_template_kwargs` key (`EFFORT_FALLBACK_KEY`), because only the server can read `--default-chat-template-kwargs` and only the engine can read the template. `normalize_effort_in_template_kwargs` pops it unconditionally so it can never reach the Jinja context; `strip_effort_fallback` guards the mlx-vlm MLLM passthrough, which never calls the normalizer. `render_with_effort_fallback` walks the same ladder (floor, then bare) so unparseable templates resolve identically. Neighbour mapping survives for routes with no floor configured (`xhigh -> high` on gpt-oss). Verified live: `high` and `banana` both now render medium (26 prompt tokens); `low`/`xhigh` unchanged; `none` still `enable_thinking=False`. 15 further tests, suite **2870 passed / 24 skipped / 30 deselected**.

**Upstreaming:** candidate — upstream has the same one-value translation, and the vocabulary normalizer is model-agnostic. Would need the fork's `_resolve_chat_template_kwargs` precedence to land alongside it.

## 77. `patch: repetition-detection-stop` — end degenerate loops at the scheduler stop-check

**Files:** `vllm_mlx/repetition_stop.py` (new), `vllm_mlx/scheduler.py` (consumer-level enforcement in `_process_batch_responses`), `vllm_mlx/metrics.py`, `tests/test_repetition_stop.py` (new)

Qwen3.8-27B degenerates in agentic sessions into exact repeating token cycles ("items items items…", duplicated tool-call retries, multi-line loops) and burns to `max_tokens` (opencode cap 16,384) on every degenerate turn. Sampler penalties categorically cannot end this: DRY/repetition_penalty reshape logits and forbid *forms*, so the model swaps near-variant tokens ("its", "itemsThe") and stays in the attractor — verified live 2026-08-22 with DRY 0.8/1.75/4/8192 + thinking budget 6144 + the froggeric fixed chat template all armed simultaneously. Note `\n` is a canonical DRY sequence breaker, so DRY can *never* even see a multi-line cycle; this detector has no breakers and catches them.

**What the patch does.** The scheduler's `_process_batch_responses` — the per-token response consumer, alongside the EOS/`max_tokens` finishes it already maps — feeds each generated token into a per-uid ring buffer (`window` 512) and, every `interval` (16) tokens past `min_tokens` (64), scans the tail for the smallest period `p ∈ [min_period, max_period]` (1–128) whose cycle repeats `≥ min_repeats` (3) consecutive exact times covering `≥ min_span` (48) tokens. Block comparison runs from the end, making detection rotation-invariant (an ongoing loop triggers regardless of where in the cycle the last token landed). The `min_span` gate scales strictness inversely with period: a period-1 run needs 48 identical tokens, a 16-token cycle needs 3 copies — legitimate enumerations and code boilerplate are not exactly periodic for 48 consecutive tokens. On a hit the request finishes as `finish_reason="stop"` (OpenAI-client-safe), logs `[repetition-stop] uid=… period=… repeats=…`, and increments `vllm_mlx_repetition_stops_total`. On a hit the request is force-finished exactly like an abort (`batch_generator.remove([uid])`; uid-mapping cleanup follows the normal finished path). Buffers are discarded on finish, on abort, and on scheduler reset/stop.

**Layout gotcha (cost a deploy round).** The first cut hooked `_generation_step` inside `_install_chunked_prefill` — which only installs on the *legacy* mlx-lm BatchGenerator API. On the **native** chunked-prefill layout (what production runs) the fork just sets `prefill_step_size` and mlx-lm's own step runs, so the hook was dead code: a logit_bias-forced single-token run went straight to `finish=length` at 1024 tokens with the counter at 0. Enforcement therefore lives at the CONSUMER (`_process_batch_responses`), which both layouts share; `tests/test_repetition_stop.py::test_consumer_forces_stop_on_repeating_stream` drives the real consumer with a bare Scheduler and would have caught this. Generated tokens only — the prompt is never scanned. Cost: pure-Python list-slice compares (C speed), ~8K int compares worst case per check per sequence every 16 tokens; the perf-smoke test bounds one check at <10ms with realistic (<1ms) margins; disabled (default) it is a single attribute check per token.

**Prior art.** Direct analogue of vLLM main's `SamplingParams.repetition_detection` (`vllm/v1/core/sched/utils.py::check_sequence_repetition`, `stop_reason="repetition_detected"`); parameters follow the ThinkingLoopBreaker proposal (vllm-project/vllm#52673: window 512, period 4–128, ≥3 exact repeats, check every 16 tokens). Deliberately NOT think-section-scoped: the 2026-08-21 audit verified the thinking budget works and the loop continues in the *content* stream after `</think>`, so the whole-output stop is the shape that fits. Semantic loops that reword every cycle remain out of scope — nothing token-level catches those.

**Config** (env, mirroring the DRY rails — gateway `extra_body` is proven not to reach the engine): `VLLM_MLX_REPDETECT=1` to enable (default off), `VLLM_MLX_REPDETECT_{WINDOW,MIN_PERIOD,MAX_PERIOD,MIN_REPEATS,MIN_SPAN,INTERVAL,MIN_TOKENS}` to tune. Scope: BatchedEngine `_generation_step` only — the MTP decode path (`_mtp_next`, off on all production routes) does not run the detector.

**Verification:** `tests/test_repetition_stop.py` (24 tests: detection shapes incl. rotation and multi-line cycles, near-variant limitation documented, span/interval/min-tokens gating, per-uid isolation, env parsing + sanitization, disabled no-op, perf smoke, wiring smoke). Full batched regression: `test_batched_engine`, `test_batched_dry`, `test_batched_per_request_sampling`, `test_batched_stop_strings`, `test_batched_flip_enablement`, `test_batched_engine_mllm_config`, `test_metrics` — all green.

## 78. `patch: mlx-lm-0.32-pin` — production pin, and its CEILING

**DEPLOYED to the Mac Studio 2026-08-22** (this entry documents production
reality; the fork code change is only the `classify_layers` guard below). The
Studio runs mlx-lm **`0.32.0@9acef5f`** + mlx/mlx-metal **0.32.1** installed
over the fork. Rollback: `mlx==0.32.0`, `mlx-metal==0.32.0`, `mlx-lm==0.31.3`,
`mlx-vlm==0.6.14`, fork `2ef2e06`. Suite on the box: 3018 passed / 29 skipped
(the 5 `test_mcp_security` failures there are just missing Node — `npx` is not
in PATH on the Studio, unrelated to the pin).

**Why pin a git commit at all:** there has been no mlx-lm release since April,
and the 0.31.3 → `9acef5f` window carries fixes we want — `3412b2d`
(qwen3_coder drops tool calls with float-formatted integer args) and `9acef5f`
(qwen3_coder fallback for invalid JSON values), both on the tool parser our
production routes use, plus `43032ff` (strip trailing newline from GLM
tool-call name) and `d06c537` (MLX 0.32.1).

**IMPORTANT — the original rationale was WRONG and is withdrawn.** This pin was
taken believing `4eeaf20` (mlx-lm#1623) fixed a double `gamma + 1` RMSNorm shift
that was corrupting Qwen3.8 at load. It does not, for the checkpoints this fleet
serves: `mlx-community/Qwen3.8-27B-{4bit,8bit}` contain **zero `mtp` keys** and
their conv1d is already MLX-layout `[10240, 4, 1]`, so both the pre- and
post-fix predicates evaluate to False. Verified at tensor level — calling the
real `TextModel.sanitize` from `4eeaf20^` and `9acef5f` against 40 real tensors
per checkpoint gives **bit-identical output**, and the norm means (~0.91–0.94)
sit correctly near 1.0 where a double shift would read ~1.9. Every cached
qwen3_5-family model reports `has_mtp_weights=False`, so `4eeaf20` is inert
fleet-wide. The pin is retained on the tool-parser fixes above, not as a
looping fix.

**CEILING — do not bump past `9acef5f`.** Two commits later, `11a6ce7`
(mlx-lm#1632) changes `ArraysCache.state` from a bare list to
`(cache, left_padding, lengths)`. The system-KV stack identifies recurrent
layers by state *shape* (`isinstance(st, list)`) across `system_kv.py`,
`batched_system_kv.py`, `system_kv_ssd.py` and `ssd_cache.py`'s serializer
dispatch; a 3-tuple matches neither `ckpt` (list) nor `trim` (2-tuple) and
classifies as **`opaque`**, which refuses partial restore — 29 suite failures,
and since Qwen3.8 is hybrid it would silently destroy the prefix cache on the
fleet's busiest route. A version bound cannot express this (both `9acef5f` and
tip report `0.32.0`), and `pyproject.toml`'s floor **stays at `>=0.31.3`**: it was
briefly raised to `>=0.32.0`, but mlx-lm has not released since April so that
bound is unsatisfiable from PyPI and made the package uninstallable (CI caught
it). The raise was also justified by the premise disproved above — 0.31.3 does
not corrupt our checkpoints — so there is nothing to exclude. `classify_layers` therefore emits a
one-shot `logger.error` when a recurrent layer stops presenting a list state, so
crossing the ceiling is loud instead of a silent fleet-wide cache loss.

**CORRECTION (2026-08-27): that guard was documented here but never actually
landed.** The paragraph above described `classify_layers`' one-shot
`logger.error` as if it existed; the tripwire was absent from the tree — and
absent from the pre-rebase tree too, so it was not lost in a rebase, it was
never committed. Caught by verifying the entry against the code during the
`22efb47` rebase rather than trusting the entry. Now implemented for real as
**patch #80** in `system_kv.py`: `_warn_if_recurrent_shape_changed` is called per layer from
`classify_layers` and fires once per process. It matches over the **whole
MRO** (`ArraysCache`, `MambaCache`) rather than the exact class name, because
mlx-lm subclasses `ArraysCache` per architecture and a name-only check misses
every subclass. Five tests in `test_system_kv_partial.py` cover it, including
one that asserts the degraded classification really is `opaque` — the silent
failure is what makes the tripwire necessary — and one that pins the one-shot
behaviour. **Lesson: a PATCHES.md entry is a claim about the code, not
evidence of it. Grep for the symbol.**

**Operational note (cost an outage):** `anyio` is a **production** dependency
(fastapi/starlette need it) even though the fork also lists it under dev extras.
Removing it alongside pytest broke every route spawn with
`ImportError: cannot import name 'ObjectReceiveStream' from 'anyio.abc'` — at
import time, before any model code, so it presents as a model failure.
Already-running routes survive (module in memory); only new spawns die. The
Studio's validated pair is `anyio==4.13.0` with `fastapi==0.135.3`.

---

## 79. `patch: thinking-processor-skips-the-prompt` — the phase machine must not walk the prompt

**Files:** `vllm_mlx/constrained/thinking_processor.py`,
`tests/test_thinking_processor_prompt_skip.py` (new),
`tests/test_thinking_processor.py` (convention made explicit)

`ThinkingAwareLogitsProcessor` assumed the `tokens` argument contained only
GENERATED tokens. On the batched path it does not: mlx-lm's
`BatchGenerator.prompt()` folds prompt tokens into the sequence it hands
processors ("*Add the tokens to the self.tokens so they represent the tokens
contained in the KV Cache*"), so the phase machine walked the **prompt**.

That is not a cosmetic miscount. Any prompt replaying an earlier
`<think>…</think>` span — i.e. **every multi-turn agent conversation** — drove
the machine to `CONTENT` before the first token was generated, and `CONTENT`
masks `<think>`/`</think>` to `-inf`. The model was then *physically unable to
close its own think block*.

**Measured on Qwen3.8-27B-4bit** with the processor instrumented, a 448-token
prompt from a tool-replay history:

```
[dbg-sync] FIRST sync: n_tokens=448  end_token_in_seq=[103, 181, 217]
                                     start_token_in_seq=[95, 180, 216, 446]
                                     phase_before=Phase.THINKING
[dbg-sync] after sync: processed=448 phase=Phase.CONTENT thinking_tokens=103
```

Every downstream symptom follows from that one line, which is why this had
resisted several wrong diagnoses:

- `reasoning_content` empty, the whole answer in `content` — the reasoning
  parser needs a closer in the OUTPUT to split, and the closer was masked.
- The thinking budget looked "inert" — already in `CONTENT`, so it never
  counted a generated token.
- Runs to `max_tokens` — nothing bounds a think span that cannot end.
- **Hallucinated scaffold** (`<next_thinking>` tags, stray `";}` fragments):
  vocabulary that exists nowhere in the template, fork or mlx-lm. The model is
  reaching for a closer it is forbidden to emit and improvises training-time
  structure instead.
- Single-turn prompts worked *by luck* — no prior `</think>` to trip on.

**Fix.** The machine now walks generated tokens only. Two call conventions
exist and both are handled from an observable signal:

| path | first call | handling |
|---|---|---|
| batched / mlx-lm | full sequence (prompt already folded in) | first call IS the prompt; skip it |
| MLLM scheduler | empty (`mllm_batch_generator` passes `output_tokens`) | empty call records `prompt_len = 0`; skip nothing |

A freshly-built processor has by definition seen no generated tokens, so
whatever arrives on the first sync is prompt — unless an empty call already
declared the generated-only convention.

**Verification.** Live on the Studio, case-B (tool-replay) shape, temp 0, route
default budget, instrumented build on a spare port:

| | before | after |
|---|---|---|
| alpha | reason=**0**, content=1666 | reason=**1666**, content=9859 |
| bravo | reason=**0**, content=4108 | reason=**4108**, content=8128 |

The exact byte counts that were being dumped into `content` move into
`reasoning_content`, the phase machine stays `THINKING` counting from 1, and
`has_close` goes 0 → 1 (the model can emit `</think>` again). Suite: **2903
passed / 24 skipped / 30 deselected**, including 21 pre-existing
`test_thinking_processor.py` tests which now declare the generated-only
convention explicitly with a leading empty call.

---

## 80. `patch: system-kv-ceiling-tripwire` — make crossing the mlx-lm ceiling loud

**Committed 2026-08-27, deployed with the `22efb47` rebase.** This is the code
that #78's entry already claimed existed. It did not: the symbol was absent
from the tree, and absent from the pre-rebase tree too, so it was never
committed rather than lost in a rebase. Found by grepping for the symbol named
in the entry instead of trusting the entry — worth repeating on every
verification pass.

**The hazard.** `classify_layers` (`system_kv.py`) decides each layer's
snapshot semantics from the *shape* of `c.state`: a bare `list` means recurrent
(`ckpt`), a 2-tuple of arrays means plain KV (`trim`), anything else is
`opaque`. mlx-lm `11a6ce7` (mlx-lm#1632) changes `ArraysCache.state` to
`(cache, left_padding, lengths)` — a 3-tuple. That is not a crash; it is a
reclassification. Every recurrent layer becomes `opaque`, `opaque` refuses
partial restore, and the prefix cache quietly stops working on every hybrid
model, which on this fleet is the busiest route (Qwen3.8). A version bound
cannot catch it either: both `9acef5f` and mlx-lm tip report `0.32.0`.

**The guard.** `_warn_if_recurrent_shape_changed(c, st)` is called per layer
from `classify_layers` and emits one `logger.error` per process naming the
class, the observed state type, and the pin to roll back to.

Two details that are load-bearing:

- **MRO matching, not class name.** mlx-lm subclasses `ArraysCache` per
  architecture (`MambaCache` and friends), so `type(c).__name__ in (...)`
  misses every subclass — the common case. The check walks `type(c).__mro__`.
  An earlier name-only draft failed its own subclass test, which is why the
  test for it exists.
- **One-shot, module-level.** A hybrid model has dozens of recurrent layers and
  serves many requests; without the latch this is a per-layer-per-request log
  flood, which is its own kind of silence.

**Tests** (`test_system_kv_partial.py`, 5): silent on today's list state;
fires on the 1632 3-tuple **and asserts the classification really degrades to
`opaque`** (the silent failure is the whole point); matches a subclass through
the MRO; fires exactly once across layers and calls; stays silent for plain
`KVCache` (2-tuple) and `RotatingKVCache`, which are normal.

**Not a behaviour change.** The guard only logs — it cannot alter
classification. Crossing the ceiling is still a downgrade; it is now an
announced one. See #78 for the pin itself and why its original rationale was
withdrawn.

> **Re-aimed by #81 (2026-08-30):** the 1632 3-tuple is now a SUPPORTED
> shape (`classify_layers` reads it as `ckpt`), so this guard no longer
> fires on it — it guards whatever comes next, and a second guard covers
> the base-`KVCache` shape (mlx-lm PR #1778 lineage). See #81.

## 81. `patch: system-kv-1632-state-shape` — accept the `(cache, left_padding, lengths)` recurrent state

**Files:** `vllm_mlx/system_kv.py` (new shape helpers + re-aimed tripwires),
`vllm_mlx/batched_system_kv.py`, `vllm_mlx/system_kv_ssd.py` (`arrays3` /
`kind3` layer encoding), `vllm_mlx/engine/simple.py` (grow-path pin),
`tests/test_system_kv_partial.py` (13 new tests, ceiling section re-aimed)

**Why now — the #78 ceiling and a production crash are the same commit.**
The 2026-08-30 research pass (docs/fork/improvement-research-2026-08-30.md)
established that mlx-lm `11a6ce7` (mlx-lm#1632) — the exact commit #78 pinned
BELOW because it changes `ArraysCache.state` to a 3-tuple — is the fix for
`[metal::malloc] Resource limit (499000) exceeded`: unbounded lazy-graph
growth on the `left_padding`/`lengths` metadata (1,280 edges per array per
decode step), the crash the Qwen3.8 investigation hit at ~21K generation
steps and that blocked the 6144-thinking-budget verification. Staying pinned
kept a known long-decode crash to avoid a compat issue this patch removes.
(oMLX independently shipped the same fix as #3227.)

**What it does.** Three boundary helpers in `system_kv.py`, used everywhere a
state's shape was previously assumed:

- `is_new_recurrent_state(st)` — detects the post-1632 shape:
  `(cache_list, left_padding, lengths)`, metadata as arrays (`mx.array([])`
  encodes None — mlx-lm's own serialization convention).
- `is_recurrent_state(st)` — bare list OR the 1632 tuple; replaces every
  `isinstance(st, list)` classification (`classify_layers`,
  `select_restore_pos` fallback, `build_partial_restore_states` fallback,
  batched `_derive_kinds`).
- `pin_state(st)` — container copy for snapshots. Load-bearing for the new
  shape: its element-0 list IS the live `self.cache` object, so storing the
  tuple verbatim would alias the live cache and every later in-place slot
  write (`self.cache[i] = v`) would corrupt the snapshot. Replaces the
  `list(st) if isinstance(st, list) else st` idiom in
  `apply_snapshot_states`, `capture_checkpoint_states`, batched
  `_build_snapshot`, and the SimpleEngine grow path.
- `state_arrays(st)` — the one flattening walk for `mx.eval` and `nbytes`
  accounting (`entry_bytes`, `ckpt_bytes`, batched `_entry_nbytes`,
  `capture_segment`'s materialization, SSD `_snapshot_nbytes`). The metadata
  arrays are counted and evaluated WITH the cache items — evaluating them on
  capture is exactly what keeps 1632's graph bounded on our snapshots too.

**Tripwires re-aimed, not removed** (#80's design carries forward):

- `_warn_if_recurrent_shape_changed` now stays silent on both supported
  shapes and fires on whatever mlx-lm ships NEXT (still MRO-matched,
  still one-shot).
- NEW `_warn_if_kv_shape_changed`: fires when the base `KVCache` stops
  returning a `(keys, values)` 2-tuple — the shape of mlx-lm PR #1778
  ("Make state of cache return full state", open at time of writing), which
  would silently opaque every attention layer on EVERY model. Exact-name
  check, deliberately not MRO: subclasses (Rotating, Quantized) legitimately
  differ; the signal is the base class changing. Own one-shot latch.

**SSD format.** `flatten_snapshot`/`unflatten_snapshot` gain layer kind
`arrays3` (`l{i}_s{j}` + `l{i}_lp`/`l{i}_ln`); `flatten_checkpoints`/
`unflatten_checkpoints` gain the `kind3` flag with the same key scheme.
Old entries read unchanged. A pre-#81 build reading an `arrays3` entry
raises and quarantines it (the existing corrupt-entry path) — the accepted
rollback cost, same class as every prior format bump.

**Completed on the Studio during the 2026-08-30 pin lift** (the on-box
suite against mlx-lm@`77c33b1` caught what the old-pin laptop could not):
the fork stack was clean, but the *stock* cache layers carried the same
list-shape assumptions — `ssd_cache.get_serializer_for_layer` refused the
3-tuple, `ArraysCacheSerializer` iterated the tuple as arrays, the
scheduler's `_reconstruct_ssd_layers` flat-assigned into the 1632 setter
(fail-closed None → cold prefill), `prefix_cache.reconstruct_cache` broke
on cross-shape `from_state`, and `memory_cache` double-counted the
metadata (priced inside `state` by the walk AND again from the attrs —
its detach also orphaned a redundant metadata copy). All now dual-shape
via the same helpers; SSD entries spilled on the new shape carry an
`arity3_n` split marker, and old-format entries read on a 1632 mlx-lm
get the empty-metadata tuple wrap. Two shape-assuming tests made
dual-shape. Gate evidence: laptop suite green on the old pin, Studio
suite green on the new pin — the pair is the dual-shape proof.

**The pin is NOT moved by this patch.** This is forward-compatibility so the
lift is a deploy decision, not a flag day. The lift itself (install
mlx-lm@`11a6ce7`+ on the box) still owes its gates: suite ON THE STUDIO,
T=0 byte-identical warm-vs-cold at ≥2K, and a long-decode probe past ~21K
generated tokens on a hybrid route to confirm the 499000 crash is gone.
Take `e2f2fb2` (#1772), `74e7cf9` (#1775), `94ecd0a` (#1600), `96830a6`
(#1790) with it; do NOT take PR #1799 (gated-delta readout scale) blind —
it patches `qwen3_5`'s forward pass on an unverified claim.

**Adjacent, deliberately untouched:** `stream_chat`'s system-prefix snapshot
(`engine/simple.py` `snapshot = [c.state for c in bc]`) stores recurrent list
states by reference — pre-existing on both shapes, media-path only, and the
denylist probe limits exposure; noted here so the next reader doesn't assume
#81 covered it.

**Verification:** `tests/test_system_kv_partial.py` 43/43 — new-shape
classification (incl. empty-metadata rows), pin aliasing (live slot rebind
does not reach the pinned copy), byte accounting counts metadata, restore
fallbacks treat the tuple as ckpt, SSD safetensors round-trip incl. empty
arrays, batched kinds/nbytes, and the #1778 KV guard (fires + degrades to
`opaque`, silent on 2-tuple and on `QuantizedKVCache`, one-shot). Targeted
system-kv/batched selection 216 passed; full suite run recorded in the
commit.

## 82. `patch: usage-cached-tokens` — `usage.prompt_tokens_details.cached_tokens`

**Files:** `vllm_mlx/api/models.py` (`PromptTokensDetails` + omit-when-unset
serializer), `vllm_mlx/request.py` (`RequestOutput.cached_tokens`),
`vllm_mlx/engine/base.py` (`GenerationOutput.cached_tokens`),
`vllm_mlx/engine/batched.py` (4 pass-throughs), `vllm_mlx/scheduler.py`
(one line: `cached_tokens=request.cached_tokens`), `vllm_mlx/server.py`
(chat non-stream + chat SSE usage chunk), `tests/test_api_models.py`

P1-c of docs/fork/improvement-research-2026-08-30.md. Upstream PR #732 adds
the same OpenAI field by diffing all engines; per the 08-30 review verdict we
take the **API shape** and source the number from our own cache instead —
`Request.cached_tokens` has been populated by `batched_system_kv.fetch` since
#34/#35 (the restore position), it just never left the process. Now:
`Request.cached_tokens` → `RequestOutput` (scheduler consumer) →
`GenerationOutput` (batched engine, `getattr` default 0) → `Usage`.

**Two load-bearing details found the hard way.** (1)
`RequestOutputCollector._merge_outputs` rebuilds `RequestOutput`
field-by-field, and the non-streaming path (`engine_core.generate` drains
the collector at the end) virtually always merges — so the field was
silently zeroed in production while every direct-path test passed. Caught
by the first live smoke test (cache stats said `hits: 1, tokens_saved:
582`; usage said nothing). The merge now carries `cached_tokens` AND the
previously-dropped `error_kind` (same rebuild-drop class, latent since
#50-era typed errors). Lesson: a field added to a dataclass that any code
RECONSTRUCTS is not added until every reconstruction site is audited.
(2) **Serialization.** A nullable pydantic field
serializes as `"prompt_tokens_details": null`, which changed every response
payload and broke 4 exact-dict stream-usage assertions in `test_server.py`.
Instead of editing upstream-adapted tests (rebase surface), `Usage` carries a
wrap-mode `model_serializer` that OMITS the key when unset — cold requests
and SimpleEngine responses stay byte-identical to pre-#82, and OpenAI itself
omits rather than nulls. LiteLLM/opencode dashboards read the field natively;
it also gives the P0.5-style instrumented session a per-request cache signal
without grepping server logs.

**Scope:** BatchedEngine chat (non-stream + streaming usage chunk) — the
whole text fleet. Deliberately NOT wired: SimpleEngine (its system-KV restore
path doesn't thread a per-request count today), the completions endpoint
(aggregates multiple prompts), the Anthropic adapter and Responses API
streams (their own usage shapes; wire on demand). All default to omitted.

**Rebase note:** when upstream #732 lands, reject its `engine/`,
`scheduler.py` and `server.py` hunks wholesale (ours are supersets sourcing
from the fork cache) and keep whatever field name/shape their API model uses
if it diverges — the wire format is the contract, not the plumbing.

**Verification:** `test_api_models.py` — omit-when-unset (byte-identical
pre-#82 shape), carries the count when set, dataclass plumbing incl. the
engines-that-don't-track default. `test_server.py` 231 passed (the 4
stream-usage exact-dict tests now prove the omit behavior). Full suite green
recorded in the commit.

## 83. `patch: normalize-merge-keeps-tool-calls` — structural same-role merge

**Files:** `vllm_mlx/server.py` (`_normalize_messages`),
`tests/test_normalize_messages.py` (+6)

Found by the 2026-08-30 grammar/thinking/stop ordering audit (P1-d of the
research doc), reproduced live before fixing: `_normalize_messages` merges
consecutive same-role string-content messages by concatenating `content` and
**discarding the rest of the second dict** — deleting every key beyond
role/content. The damaging case is an assistant text turn followed by an
assistant tool-call turn (a standard agent-loop history shape):

```
[user, assistant("Let me check."), assistant("", tool_calls=[get_weather])]
  -> 2 messages, tool_calls GONE
```

Every re-sent history of that shape lost the call — the model sees itself
having announced a tool call and then never made it, which invites
re-calling or hallucinating the result. Same corruption class as llama.cpp
#27626, reached through the merge instead of prefill-continuation.

**Fix.** The merge stays (chat templates require alternating roles — that is
the function's purpose) but becomes structural: list-valued keys concatenate
(`prev + msg`, so two tool-call turns keep every call in order, producing a
new list — inputs not mutated), other extra keys land first-writer-wins
(only when `prev`'s value is missing/empty), and an empty content side no
longer injects a stray `\n\n` separator. The merged message is the standard
OpenAI combined shape (content + tool_calls on one assistant message), which
both the native-format renderer and the `[Calling tool: ...]` degradation in
`api/utils.py` already handle.

**Behaviour delta beyond the bug fix:** `assistant("text") + assistant("")`
now merges to `"text"` (was `"text\n\n"`). Deliberate — the trailing
separator was an artifact of the same blind concat.

**Ordering caveat (documented, not solved):** when a text turn follows a
tool-call turn, the merged shape renders content before the calls even
though history had them in the other order. Strictly better than deleting
the calls; a client that needs exact interleaving should send a tool result
between them (which blocks the merge entirely, as different roles never
merge).

**Verification:** `test_normalize_messages.py` 18/18 (6 new: text+tool-call
keeps calls, two call turns concatenate in order, calls survive a text
follow-up, scalar keys first-writer-wins, plain merge unchanged, inputs not
mutated). Full suite green recorded in the commit.

**Remaining P1-d audit findings:** (a) stop strings and repetition-stop can
truncate mid-JSON with no grammar coordination — **FIXED, patch #89**; (b)
`ThinkingAwareLogitsProcessor` knows only `</think>` as a THINK exit, so an
armed thinking budget can force `</think>` into the middle of a tool call
(latent: budget unarmed by default); (c) `response_format` forces
`enable_thinking=False`, which harmony rendering ignores — grammar can mask
harmony control tokens on gpt-oss routes. Each needs its own patch + a
live-route verification; see the audit record in the 08-30 research doc
follow-ups.

## 84. `patch: completion-token-ceiling` — the 499000 wall is upstream; clamp below it

**Files:** `vllm_mlx/scheduler.py` (env clamp + stats keys + investigation
note at the periodic-eval hook), `tests/test_batched_flip_enablement.py`
(+3), `docs/fork/mlxlm-issue-499000-draft.md` (new — upstream issue draft
with the pure-mlx-lm repro)

**What the 2026-08-30 pin-lift gate actually found.** The long-decode probe
(24K tokens, Qwen3.6-27B-4bit) died at ~10.5K decode steps with
`[metal::malloc] Resource limit (499000) exceeded` — the crash the research
doc predicted mlx-lm #1632 would fix. It does not. Eleven probes later, the
full elimination matrix (recorded in the issue draft): the crash step is
IDENTICAL across mlx-lm `9acef5f`/`74e7cf9`/`77c33b1`, mlx 0.32.1/0.32.2,
fork features on/off, periodic `clear_cache` on/off, and every
materialization strategy (tokens only, all cache states, metadata attrs) —
and it reproduces with **pure mlx-lm, no vllm-mlx in the process**. A gc
census shows Python-side array count dead flat while Metal's resource count
climbs ~47/step (≈ one tiny per-layer allocation per step, bytes flat). The
leak lives below mlx-lm's Python; nothing the fork can eval, clear, or pin
reaches it.

**Three prior beliefs corrected in the process:** (a) "#1632 is the 499000
fix" (research doc P0-a) — it fixed A leak with that signature, not THIS
one; (b) "the pin lift made it 2x faster" — the old 21K-step observation
was a different model (8-bit) and workload; on the same workload the old
pin crashes at the same ~10.5K (probe 7); (c) the #84 first cut (materialize
everything reachable at the eval cadence) was probed ineffective and is
deliberately NOT shipped — a NOTE at the hook records why, so nobody
rebuilds it.

**What ships instead.** `VLLM_MLX_MAX_COMPLETION_TOKENS` (default 0 = off):
an admission-time CLAMP on `sampling_params.max_tokens` in
`Scheduler.add_request`, right after the #50 prompt ceiling. Unlike #50 it
does not reject — the request runs and finishes as `finish_reason="length"`
below the wall instead of erroring at it mid-flight (the pre-existing
recovery rail still catches anything that slips through: request errors,
process survives — verified 3x live during the probes). Stats mirror the
#50 pattern: `max_completion_tokens` + `completion_clamps` in
`get_stats()`/`/v1/status`. Arming is per-route config: the wall is
model-dependent (~10.5K on 27B-4bit; the 8-bit sibling was observed dying
near ~21K on a deeper context), so set it from a measured probe, not
globally.

**Deploy note (2026-08-31):** the production pin stays mlx-lm `77c33b1` —
probes proved the window is irrelevant to this crash, so the lift keeps all
its wins (#1632's real fix, #1772, #1775, #1600, #1790) at no new risk.
mlx stays 0.32.1 (0.32.2 was probed for this bug only — no fix, and a
deploy would drag mlx-vlm 0.6.17 + the vision sweep; staged separately).

**Verification:** 3 unit tests (clamp applied + counted, smaller requests
untouched, inert by default); live spare-port check: clamp armed at 64 →
24000-token request finishes `length` at 64. Full suite green in the
commit. The 24K wall itself remains upstream's to fix — the issue draft is
ready to file.

## 85. `patch: durable-eviction-verdict` — the landscape verdict's number, recycle-proof

**Files:** `vllm_mlx/system_kv.py` (`CacheTimingRecorder` persistence +
manager stats), `vllm_mlx/batched_system_kv.py` (stats key),
`tests/test_system_kv_partial.py` (+4)

**The gap.** The prefix-cache landscape verdict (2026-08) said: instrument
first — build a smarter eviction policy only if LRU is ever provably wrong,
i.e. if an evicted entry ever has to be re-prefilled. Patch #74 built the
instrument (eviction-timing histograms, tombstone-keyed
`evict_to_reuse_gap`). The 2026-08-31 item-1 check found the instrument
CANNOT accumulate: the histograms live in process memory and llama-swap
recycles route processes on every swap/TTL; the Go exporter mirrors
`/v1/status` gauges only (no `vllm_mlx_*` metric reaches Prometheus); and
per-route `/metrics` endpoints are scraped by nothing. A week of soak
produces a week of amnesia.

**The fix.** `CacheTimingRecorder` now keeps three cumulative counters —
`evictions`, `reuses`, `evict_to_reuse_events` — and merges them into
`$VLLM_MLX_SSD_SYSTEM_KV_DIR/timing-verdict.json` via advisory-flock
read-modify-write (multiple route processes write the same file; the LRU
question is box-level, so the aggregate is the right granularity). Flush on
every eviction and on every verdict event (rare); zero-delta passes still
CREATE the file, because "a week of zero evictions" must read as durable
evidence that collection was on, not as a missing instrument. Exposed as
`timing_verdict` in both cache stats blocks → `/v1/status` on every route,
with `durable: false` marking env-less (dev) sessions. Persistence is
fail-soft everywhere — an unwritable dir can never break serving.

**How the verdict gets read now:** at any point,
`curl :PORT/v1/status | jq .cache.timing_verdict` —
`evict_to_reuse_events == 0` with a healthy `evictions` count and an old
`since` closes the P1-a session-eviction item for good;
`evict_to_reuse_events > 0` funds it.

**Verification:** 4 tests — accumulation across recorder lifetimes (the
recycle), session-only fallback without the env, manager stats carry the
block, unwritable-dir fail-soft. Full suite green in the commit.

## 86. `patch: completions-dry-forwarding` — declared params must reach the engine

**Files:** `vllm_mlx/server.py` (both completion handlers),
`tests/test_server.py` (+2)

Survey item 10(b) from the 2026-08-18 field survey, executed 2026-08-31.
`CompletionRequest` DECLARES the five `dry_*` fields (`api/models.py`), so
`/v1/completions` callers get a 200 and reasonably assume DRY took effect —
but neither `create_completion` nor `stream_completion` forwarded them to
`generate_kwargs`, unlike the chat handler and the Anthropic adapter. A
declared-but-ignored parameter is worse than an absent one. Both handlers
now forward the five keys with the same None-defers-to-env semantics as
chat (`VLLM_MLX_DRY_*` per-model defaults); both engines already consume
them via `_merge_dry_processor`.

**Survey item 10(a) — the config half — is deliberately NOT done here and
needs Tim's call:** the 35B-A3B routes carry no DRY config, but arming DRY
there follows a 2026-08-18 recommendation that PREDATES the looping
investigation's finding that DRY was an amplifier, not a fix (it is now
OFF on the 8-bit production route). The better rail for the 35B family
today is likely `VLLM_MLX_REPDETECT=1` (#77), which is currently armed
only on the two 27B routes. Route-env decision, recorded here so the
survey item doesn't resurface as-is.

**Verification:** 2 forwarding tests (non-stream + stream, via the
captured-kwargs DummyEngine harness the mllm_draft tests established).
Full suite green in the commit.

## 87. `patch: empty-completions-counter` — silent empty turns become countable

**Files:** `vllm_mlx/metrics.py`, `tests/test_observability_metrics.py` (+1)

Survey item 11 (fork half), executed 2026-08-31. Two gateway layers mask
dead turns: llama-swap returns a dead upstream stream as HTTP 200 with an
empty completion, and LiteLLM rewrites upstream `finish_reason:"error"` to
`"stop"` with `content: None` — so the client sees a "successful" empty
turn and nothing anywhere counts it. The fork is the only layer with
ground truth. `vllm_mlx_empty_completions_total{endpoint}` increments in
`observe_inference` when `result == "success" and completion_tokens == 0`;
errors and cancellations are deliberately excluded (they have their own
counters — this metric isolates the SILENT shape).

**Still infra-side (Tim):** the LiteLLM `post_call` callback for the
never-reached-the-fork case (the 2026-07-14 llama-swap wedge shape), and
the alert `increase(vllm_mlx_empty_completions_total[15m]) > 0`. Note the
counter is per-process like every `vllm_mlx_*` metric — for alerting it
needs either the exporter mirror treatment or scraping acceptance of
resets (rate() handles resets fine; absence between scrapes is the gap).

**Verification:** counter fires on the silent shape only (success+zero),
not on non-empty or error finishes. Full suite green in the commit.

## 88. `patch: message-boundary-checkpoints` — checkpoints where agent traffic actually diverges

**Files:** `vllm_mlx/batched_system_kv.py` (boundary detection, split,
capture flag), `vllm_mlx/system_kv.py` (`thin_checkpoints` + boundary-aware
`append_checkpoint`), `vllm_mlx/scheduler.py` (one line: tokenizer into the
insert hook), `tests/test_batched_system_kv.py` (+4),
`tests/test_system_kv_partial.py` (+3)

The 08-18 survey's item 2 — "the one clear build" — executed 2026-08-31.
Agent histories diverge at MESSAGE boundaries (a re-rendered history
changes where the next turn begins; thinking-stripped resends diverge at
the assistant-turn start, patch #35's insight), but checkpoints were placed
at content-blind 2048-multiples and thinned by content-blind
drop-every-other. llama.cpp converged on the same design (its #24176
checkpoints every user message on the token stream; #25472 fixed its
thinning destroying the penultimate checkpoint).

**Placement.** `insert_segmented` detects the prompt's template family
(patch #20's `TEMPLATE_MARKERS` on the rendered string), encodes that
family's turn markers to token-id sequences once per process, and scans
the inserted tokens for marker starts — boundaries are added IN ADDITION
to the uniform interval, which stays a hard upper bound on segment length
(a 60K tool result can never become one giant prefill chunk; the #48/#53
memory rails keep their tuned transient profile). `boundary_min_step`
(`VLLM_MLX_BATCHED_KV_BOUNDARY_MIN_STEP`, default 2048) thins boundary
bursts; the newest boundary bypasses it (llama.cpp's rule — it is the
likeliest divergence point of the NEXT request). Detection failure of any
kind degrades to the old uniform split.

**Thinning.** `thin_checkpoints` replaces drop-every-other everywhere
(append path AND the batched subsume-merge): evict the checkpoint whose
removal loses the least coverage (smallest gap to predecessor), prefer
evicting non-boundary checkpoints, never touch the last two. Checkpoints
carry a `boundary` flag; entries from SSD or pre-#88 ladders lack it and
are treated as non-boundary (graceful).

**Semantics unchanged where it matters:** restore is untouched —
`select_restore_pos` already picks the highest checkpoint ≤ divergence;
boundary checkpoints simply exist at the positions divergence actually
hits, turning "restore to the 2048-floor below the turn start, re-prefill
the tail" into "restore AT the turn start".

**Verification:** boundary scan (multi-marker, min-step from position 0,
forced-last rule), boundary-cut splitting (reassembly, interval bound,
boundary-aligned starts, legacy fallback), absolute-position bookkeeping +
cleanup, per-family marker caching, thinning policy (non-boundary victim,
last-two protection, flag carriage). Existing capture/restore/thinning
suites green unchanged. NOT yet deployed — next deploy owes the standing
T=0 byte-identical warm-vs-cold gate on a live route.

## 89. `patch: stop-vs-grammar-masking` — a stop terminator may not cut an open JSON value

**Files:** `vllm_mlx/grammar_guard.py` (new, fork-owned),
`vllm_mlx/constrained/llguidance_schema_processor.py` (+`is_accepting`),
`vllm_mlx/constrained/json_schema_processor.py` (+`is_accepting`),
`vllm_mlx/stop_strings.py` (+`deferred_scan`), `vllm_mlx/engine/batched.py`
(`_GrammarStopGate` + the non-stream helper, four stop sites),
`vllm_mlx/engine/simple.py` (one stop site), `vllm_mlx/request.py`
(+`RequestOutput.grammar_unterminated`), `vllm_mlx/output_collector.py`
(merge carries it), `vllm_mlx/scheduler.py` (stamp + rep-stop finish
reason), `vllm_mlx/mllm_scheduler.py` (stamp), `vllm_mlx/metrics.py` (+1
counter), `tests/test_grammar_stop_guard.py` (new, 35 tests)

The last open finding of the 2026-08-30 ordering audit (P1-d-2, recorded in
#83). A structured-output request carries two terminators that knew nothing
about each other: the schema processor (#73 llguidance, or the
lm-format-enforcer fallback) which masks logits so the output *must* be a
legal JSON value, and the stop terminators — user/parser `stop` strings
(#32) and the repetition detector (#77). A pretty-printed schema
legitimately emits `"\n\n"` between members, and every OpenAI-shaped agent
harness sends `stop=["\n\n"]`, so the request was cut mid-object and
reported as `finish_reason="stop"` — a clean stop on truncated JSON, the
worst of the two failure shapes. Non-streaming caught it after the fact
(`_apply_response_format_or_raise` re-parses and 422s); streaming had
already put the broken JSON on the wire, which is the case that matters.
Fix model: vLLM #49227/#50595 — while a schema matcher is not accepting, the
stop terminators must not fire.

**The seam.** `grammar_guard.py` is pure duck typing (no imports from
`constrained/`, no mlx), so any stop path can consult it. A processor
participates by exposing a nullary `is_accepting() -> bool`; the module
flattens both the flat per-request list and the scheduler's per-sequence
nested lists, ignores non-participating processors (DRY, penalties,
thinking), and returns `False` from `grammar_unterminated` whenever no
schema processor is attached — every stop path stays byte-identical on
unconstrained requests, which is the whole regression surface.

**Wrappers.** A schema processor can be held as `_inner` by either thinking
processor (`ThinkingAwareLogitsProcessor`, `server.py`'s
`_ThinkingAwareLogitsProcessor`), which gate it behind `</think>`. Neither
composition is built on a live route today — `enable_thinking` is forced
`False` whenever a grammar exists, which is audit bug 1 — but the guard
follows the `_inner` chain (depth-capped, cycle-safe) so it cannot go
silently blind if bug 1 is fixed by actually using the wrapper. A wrapper
that answers for itself wins; this mirrors the `schema` / `_disabled`
forwarding those wrappers already do. Descending is conservative during a
wrapper's pre-delegation phase — the inner processor has not been called, so
stops stay suppressed through the thinking block, which is the right answer
anyway: under `response_format` a stop firing before the value is complete
yields no JSON at all.

**Why the processors cache a bool.** `is_accepting()` returns the grammar
state as of the last mask application rather than calling into the matcher
on demand: the stop paths run on the consumer/asyncio thread while
generation mutates the matcher on the model thread, and a bool read is
atomic under the GIL where an FFI call into a `&mut self` Rust matcher is
not. That makes the predicate one token stale by construction (the
processor masks step N's logits before token N is sampled; the stop paths
inspect text that already contains token N) — safe in the only direction
that matters for the schemas these routes serve: under an object or array
schema the matcher accepts only at the closing brace/bracket, so the token
which *closes* the value flips accepting False → True and a guard consulted
at that moment reports "un-terminated", suppressing a stop that had nothing
left to cut. Never the reverse. That is a property of *container* schemas,
not of JSON grammars generally — a top-level scalar schema
(`{"type": "integer"}`) accepts after `1` while `12` is still reachable, so
accepting can be true mid-value there and a stop could fire. Agent traffic
sends object schemas; a scalar-root fix would be a "no token can extend the
value" predicate, not a staleness fix.
llguidance reports `_terminal or matcher.is_accepting()`; the
lm-format-enforcer path publishes `_suffix_is_complete_json` — the *same*
predicate that gates unmasking EOS, so the two terminators cannot disagree
about when the value is finished. A predicate that raises counts as
un-terminated (fail-closed, matching #73's house style).

**The verdict is stamped by the producer, not read by the consumer.** The
first cut of this patch had `_GrammarStopGate` read `is_accepting()` live
when a chunk was dequeued; the code review caught that as the one High
finding, and it was a real bug. Chunks are drained from
`RequestOutputCollector`, a lag-tolerant buffer that also MERGES outputs
when the producer outruns the consumer (backpressured client, co-batched
requests), so the processor's live state at drain time can be many tokens
*ahead* of the text in hand. Worst case is the ordinary end of a request:
the last mask application flips accepting to true, the remaining buffered
chunks drain, the guard now answers "finished" for every one of them, and
the scanner cuts a mid-object chunk — exactly the failure this patch
exists to prevent, reintroduced by the guard itself. So
`RequestOutput.grammar_unterminated` is stamped where the chunk is produced
(both schedulers), the collector's merge ORs it (a merged span is mid-value
if *either* constituent was — and #82's lesson applies: the merge rebuilds
the dataclass, so every carried field must be listed), and the gate reads
the stamp. The live read survives only as a fallback for producers that do
not stamp, which keeps unstamped paths on their pre-#89 behaviour.

**Streaming vs non-streaming.** Streaming is position-accurate: while the
grammar is mid-value the chunk passes through and the stop is withheld, via
the new `StopStringScanner.deferred_scan` — which *does* advance the carried
tail (so a later real scan still finds cross-chunk matches) and reports
whether a match was ignored, so suppressions stay countable. The counter is
latched once per stream: `deferred_scan` retains `max_len - 1` characters,
so a stop string shorter than the longest one sits wholly inside the tail
and re-matches for several chunks — and `get_parser_stop_tokens` merges the
tool parser's own stop tokens into the user's list, making mixed lengths the
normal shape rather than an edge case. Non-streaming has no
per-position grammar state to consult and does not need one: with a schema
attached the whole generated text IS the value — once the grammar accepts,
only EOS is unmasked, so nothing can follow — hence every stop match lands
inside it and truncation is suppressed wholesale. `server.py`'s re-parse
still 422s genuinely broken JSON.

**Repetition-stop reports `length`, not `stop`.** #77 deliberately reports
`"stop"` for OpenAI-client compatibility; that choice is kept everywhere
except inside an un-terminated grammar, where "stop" would tell the client
a truncated object is complete. `"length"` is the honest reason — the
request ended without reaching a legal end of value — and it is the same
shape a `max_tokens` cut produces, which every OpenAI client already
handles as retry-or-raise. `vllm_mlx_repetition_stops_total` still counts
the event; the log line names the downgrade.

**Observability.** `vllm_mlx_grammar_stop_suppressions_total{source}` —
`stop_string` for an ignored match, `repetition` for a downgraded rep-stop.
Per-process like every `vllm_mlx_*` metric (see #87's note). Both engines
count through a best-effort helper that can never fail a generation.

**SimpleEngine covered too.** One gated line at its streaming stop-check,
with its own per-request latch (that check re-scans an overlapping window,
so one match re-detects for the next few tokens). The fleet runs
BatchedEngine on every text and vision route, so this is parity insurance
rather than a live path, but the bug is identical there and the surface is
a handful of lines.

**Also fixed from the review:** the `_disabled` branch of the
lm-format-enforcer processor now publishes `_accepting = True`. It is
unreachable today (`_disabled` is only ever assigned `False`), but if armed
it means *no grammar is being enforced*, and reporting mid-value there would
suppress every stop terminator for the rest of the request while
`_eos_logits_or_original` returns the original logits when there is no EOS
to force — nothing would end it before `max_tokens`.

**Verification:** 35 new tests — guard unit level (no processors, plain
processors, nested per-sequence lists, bare processor, raising predicate,
any-open-grammar-wins, `_inner` wrappers incl. a self-referential cycle),
`deferred_scan` (reports once, cross-chunk, tail stays correct for a later
real scan), batched streaming + non-streaming + MLLM streaming with a
pretty-printed object whose separator IS the stop string (suppressed with a
grammar; **unchanged without one**, and unchanged with a non-participating
processor), the producer stamp beating a stale live read in **both**
directions, the collector merge's OR semantics, the latched counter under a
mixed-length stop list, rep-stop → `length` mid-grammar / `stop` when
accepting / `stop` with no grammar, and the processor predicate wiring on
both backends. Existing #32 (11) and #77 (24) suites green untouched. Full
suite 3391 passed / 31 skipped.

**NOT yet deployed.** Owes the live probe: a JSON-schema request with
`stop=["\n\n"]` against a route with llguidance active, asserting complete
JSON plus the right finish_reason — plus the standing T=0 gate the #88
deploy already owes.

## 90. `patch: timestamped-logging` — make captured backend logs correlatable

**Problem.** Backend log lines carried no timestamp. `server.py` called
`logging.basicConfig(level=logging.INFO)` (default format `LEVEL:name:message`)
and uvicorn's own loggers default to `%(levelprefix)s %(message)s`. That was
survivable only while nothing read the logs — and nothing could, because
llama-swap discards every route's stdout/stderr. Their fd 1/2 *are* pipes into
llama-swap (verified with `lsof`), but none of it is surfaced: 0 `Traceback`
and 0 `tok/s` across 962k lines of `llama-swap.log`, and `/logs/upstream`,
`/logs/proxy`, `/api/logs/upstream` all 404 on v249. The infra side now
captures each route to `/Users/ai/llm-stack/logs/<route>.log`
(`route-log-wrapper.sh`, `personal-infratructure` PR #400), which makes the
missing timestamps the binding constraint: an untimestamped file cannot be
correlated with llama-swap's request log, the gateway, or a client transcript.

Motivating incident (2026-09-01): an engine exception ~20 ms into a streaming
chat completion, before any token. The SSE headers (HTTP 200) were already
sent, so the raise could only truncate the body — llama-swap returned 200 with
~230 bytes, LiteLLM passed it through as a normal completion, and the opencode
client saw a well-formed empty turn with `finish=stop` and stopped. The only
evidence that anything failed was
`vllm_mlx_inference_requests_total{result="error"}`. The traceback was printed
and discarded.

**Fix.** New fork-owned `vllm_mlx/utils/logging_setup.py`:

- `configure_root_logging()` — `basicConfig` with
  `%(asctime)s %(levelname)s %(name)s: %(message)s`.
- `timestamped_log_config()` — deep-copies uvicorn's `LOGGING_CONFIG` and
  prepends `%(asctime)s` to each formatter's `fmt`.

`basicConfig` alone is **not** sufficient, and this is the whole point of the
second function: it configures the root logger, which the fork's own
`getLogger(__name__)` loggers propagate to, but uvicorn installs its own
handlers on `uvicorn`/`uvicorn.error`/`uvicorn.access` and those do **not**
propagate. `uvicorn.error` is what emits "Exception in ASGI application" — the
traceback for exactly the mid-stream failure above, i.e. the single most
valuable line in the file.

Millisecond precision is deliberate: a mid-stream exception and the request
that caused it land in the same second (in the incident, 09:51:44.78 request →
09:51:44.95 error).

Kept in a fork-owned module so the upstream-owned files take one line each:
`server.py` swaps `basicConfig` for `configure_root_logging` and passes
`log_config=` to its `uvicorn.run`; `cli.py` passes `log_config=` to its
`uvicorn.run` — the latter is the path **every llama-swap route takes**
(`python -m vllm_mlx.cli serve`), so missing it would have left production
unchanged.

**Verification.** `dictConfig` accepts the generated config; both `default` and
`access` formatters gain `%(asctime)s`; uvicorn's `LOGGING_CONFIG` module
global is **not** mutated (deep copy — a shallow one would corrupt uvicorn for
the whole process); the transform is idempotent (no double prefix); and both a
fork logger and `uvicorn.error` emit timestamped lines at ms resolution.

**NOT yet deployed.** Pairs with `personal-infratructure` PR #400 — the log
capture and the timestamps are only useful together.

## 91. `patch: stream-error-visibility` — a dead stream must not read as an empty answer

**Problem.** A streaming response commits HTTP 200 **before** generation
starts, so an exception raised afterwards cannot become an error status.
`stream_chat_completion` handled that by setting a metrics label and
re-raising — nothing logged, nothing emitted. The body simply stopped, and
every layer downstream read that as a legitimate empty completion: llama-swap
logged `no valid JSON data found in stream` and still returned **200 with ~230
bytes**, LiteLLM rewrote it to `finish_reason=stop`, and the opencode client
saw a well-formed empty turn and quietly ended the session (2026-09-01). The
only trace anywhere was
`vllm_mlx_inference_requests_total{result="error"}`; the traceback was printed
to stderr, which llama-swap discards (see #90).

**Three parts.**

1. **Tell the client.** `_stream_error_chunk()` emits the
   `{"error": {...}}` object OpenAI and vLLM both use (LiteLLM already
   understands it) and `_anthropic_stream_error_event()` does the same in the
   Anthropic `event: error` dialect. Applied to all three streaming
   generators. The message is **generic** — the traceback goes to the log,
   never to the client, matching `_log_and_raise_internal_error`'s posture —
   but it carries the `request_id` already sent on every prior chunk, which is
   what ties a client-side report to the log line.

2. **Log the traceback.** `logger.exception()` on the generic-`Exception`
   branch of each generator. This is deliberately a traceback and not
   `_sanitize_log_text`: this is the one path where the failure can never
   become a logged HTTP 500, and the traceback is the entire diagnostic value.
   Pairs with #90 — an untimestamped traceback is much less useful.

   Note the cancellation branch stays silent and yields **nothing**: yielding
   during `GeneratorExit` raises `async generator ignored GeneratorExit`, and
   a client hanging up is not a server error.

3. **Count it.** New `vllm_mlx_stream_aborts_total{endpoint,result,phase}`.
   #87's `empty_completions_total` gates on `result == "success"`, so a stream
   that *raised* with zero tokens — exactly this failure — was **uncounted**;
   the existing #87 test even exercises that case and asserts it does not
   count. `phase=before_first_token` is the alertable silent-stop signature
   (200 headers already sent, client receives a well-formed EMPTY body);
   `phase=mid_stream` is at least visible as truncation. #87's help text now
   cross-references this so nobody assumes it covers everything.

**Latent bug found and fixed in the same block.** `stream_completion` yielded
`data: [DONE]` from its `finally`. On every client disconnect that raised
`RuntimeError: async generator ignored GeneratorExit` — and because the
`yield` came first, `metrics_tracker.finish()` below it **never ran**, so
aborted completions went uncounted. Verified with a standalone repro of the
old shape. Now guarded by a `closed` flag set on the cancellation branch.

**Verification.** 13 new tests: error-chunk shape for both dialects (valid SSE
+ JSON, `request_id` present/absent), raise-before-first-token and
raise-mid-stream on the chat path (error chunk emitted exactly once, stream
still terminates with `[DONE]`, exception still propagates, traceback in the
log, **and the exception text absent from the client body**), the same on the
completions path, cancellation emitting no error chunk and `aclose()` not
raising, the disconnect regression above still reaching `finish()`, and the
counter across all five gates (before_first_token / mid_stream / cancelled
distinguishable / success and non-streaming not counted / #87 unchanged).
Full suite **3404 passed / 31 skipped / 30 deselected**. `ruff` clean; `black`
clean on the added code (`metrics.py`'s two drift hunks are pre-existing —
confirmed by re-running against a stash — and stay unfixed per fork policy).

**NOT yet deployed.** Stacked on #90.

## 92. `patch: tool-argument-type-coercion` — arguments must land on their declared type

> **RETIRED on the 2026-10-04 rebase** onto upstream #742 (superset); fork tests kept as `tests/test_tool_argument_coercion_fork92.py`.

**Problem.** `_coerce_tool_arguments` coerced in **one direction only**: schema
says `string`, model produced a dict/list -> JSON-stringify it. There was no
reverse case, and the reverse is the one the production coding route hits.

The XML-ish tool dialects (`qwen3_coder`, live on Qwen3.8-27B-8bit; `hermes`
and the other `<parameter=...>` formats behave the same) carry every parameter
value as raw **text**. So an `array`- or `object`-typed parameter arrives as a
**string** even when the model wrote perfectly good JSON — and the client gets
a string where its own schema declares an array and rejects the call. The
failure presents as the model's fault when the JSON was in fact fine.

Found while investigating an opencode session whose `todowrite` calls failed
four times in a row until the model gave up ("The todo tool is having issues;
I'll proceed without it"). Measured on the live route: a 2-item list parsed
into a real array and worked; a 4-item list came back as
`{"todos": "\n[{...}]\n"}` — a string — and did not.

**Fix.** `_decode_json_parameter()` parses the text back when the declared type
is `array`/`object`, plus `_declared_types()` so a union `"type": ["array",
"null"]` is handled rather than silently skipped (the old `== "string"` scalar
compare missed those on the existing direction too).

**Deliberately narrow.** It only acts when the text opens with `[` or `{`, and
only accepts the result if it lands on the declared type — so `"123"` does not
become an int, prose is untouched, and an object for an `array` field is left
alone. Type agreement is the contract the client's parser needs; deeper
semantic validation stays the client's job, so a structurally sound but
incomplete object is still handed over as a structure rather than downgraded
to a string.

**What this does NOT fix — stated plainly.** Malformed generation. The live
failure's inner JSON was genuinely broken (`{"content": "Open PR to main",
"status": "pending", "priority"}` — a dangling key, closing brackets intact),
and `_repair_truncated_json` correctly returns `None` for it because nothing
was truncated. Repairing that would mean **inventing arguments**, so #92
leaves malformed values verbatim, with a test pinning that. The real fix for
malformed tool JSON is constrained decoding — the strict tool-argument schemas
recorded as the follow-up under #73, which needs a region-scoped
(TagDispatch-style) processor that does not exist yet: today's
`LLGuidanceJSONSchemaLogitsProcessor` constrains from token 0, which would
mask the reasoning block and all free text.

**Also ruled out while investigating** (so nobody re-runs these): the
`qwen3_coder` parser is faithful — exact round-trip non-streaming, 0 failures
across all 40 streaming chunk sizes, and exact on adversarial `:` `>` `<` `&`
`'`, escaped quotes and pre-existing `&quot;` entities; sampling is not the
cause (identical malformation at T=0, and 6 T=0 runs byte-identical);
streaming is not the cause (streaming and non-streaming byte-identical); and
the prefix cache is not implicated (the corruption survives a nonce-forced
cold prefix). One real parser bug was found and NOT fixed here: a literal
`<parameter=x>` inside a value truncates the value.

**Verification.** 20 new tests — both coercion directions, whitespace-wrapped
values (the parser hands the newlines over), union types, nested structures,
idempotence, and the negative cases (malformed left verbatim, type mismatch,
prose, `"123"`, empty string, string-typed field, unknown key, no tools,
unknown tool, non-JSON arguments). Full suite **3424 passed / 31 skipped / 30
deselected**. `ruff` and `black` clean.

## 93. `patch: dry-vs-structured-output` — DRY may not police declared structure

**Problem.** DRY penalises exact repeated token sequences; it exists to break
prose loops. Structured output *legitimately* repeats — a JSON array re-emits
`{"content": "` for every element, and a tool-call envelope re-emits its
parameter scaffolding every time.

The sequence breakers cannot prevent this, and that is the non-obvious part.
They resolve to **single-character token ids** (`"\n" ":" '"' "*"`), while BPE
merges JSON punctuation into tokens like `' {"'`, `'":'` and `'",'`. Measured
on the Qwen3.8 tokenizer, the fragment

    }, {"content": "Add new Celery task", "status": "pending"

tokenizes as `['},', ' {"', 'content', '":', ' "', 'Add', …, '"']` — **17
tokens containing exactly ONE breaker**, leaving a 16-token breaker-free run.
DRY caps match length at the breaker-free run, so the cap never engages.

At the deployed gateway values (`multiplier=0.8`, `base=1.75`,
`allowed_length=4`) the penalty is `0.8 * 1.75**(16-4)` ≈ **660** subtracted
from the correct next token's logit. That is not a nudge, it is a prohibition:
the model cannot emit `: "` and derails onto `>`, a dropped quote, or `[\"` —
reliably at the **third** array element, because a 2-element list stays under
water (`0.8 * 1.75**2` ≈ 2.5).

**How it was found.** A live opencode session whose `todowrite` failed three
times in a row, each attempt breaking at the same structural position in a
different way. The `DRY sampler active (batched): multiplier=0.80 base=1.75
allowed=4 window=8192` line appears 55x in the route log — and was only
readable because of #90's log capture, deployed the same morning.

**Two config-vs-reality gaps this exposed.** The llama-swap route comment says
*"DRY REMOVED on this route 2026-08-22"* — it was removed at that layer, but
the **LiteLLM gateway re-injects it per request** via `extra_body`. And the
gateway comment already anticipated the hazard ("4 is the published guidance
for code/structured output, which legitimately repeats indentation and
punctuation") — the breakers were meant to cover it and structurally cannot.
The 2026-08-20 revert of `,`/`{`/`}` breakers was moot for the same reason:
`'},'` and `' {"'` are merged tokens, so those single chars never matched
either.

**Fix.** `_dry_suppressed_for_structure()` + `_apply_dry_structure_suppression()`
force `dry_multiplier = 0.0` when the request declares `tools` (and
`tool_choice != "none"`) or a `json_object`/`json_schema` `response_format`.
Applied in **both** chat kwargs builders — OpenAI and Anthropic. Setting an
explicit `0.0` is deliberate: `multiplier <= 0` is DRY's own off switch in
`build_dry_processor`, and an explicit request value also overrides the
per-model `VLLM_MLX_DRY_*` env defaults, so this closes the gateway-injected
path *and* the env path in one move.

Placed at the server layer because `tools` never reaches the engine —
`chat_kwargs` carries the `dry_*` values but not the tool list — so this also
covers SimpleEngine and BatchedEngine without touching either.

Same principle as #89 (a stop terminator may not cut an open JSON value): a
generic repetition mechanism must not police output whose structure the caller
declared. DRY is untouched for prose, which is the case it exists for.

**Verification.** 18 new tests: suppression on declared tools and both JSON
response formats (dict and object-shaped), DRY preserved for prose /
`tool_choice: "none"` / empty tool list / `text` format, the in-place
application overriding both gateway-injected and env-default values,
idempotence, `build_dry_processor(multiplier=0.0) is None` pinning the off
switch, and the penalty arithmetic itself — >500 at a 16-token run, <3 at a
6-token run, which is exactly why short lists worked and the third element
failed. Full suite **3442 passed / 31 skipped / 30 deselected**. `ruff` and
`black` clean.

**Paired gateway change:** `personal-infratructure` — token-aware
`dry_sequence_breakers` for the Qwen3.8 routes as defence in depth. #93 is the
real fix; the breakers are the belt-and-braces layer for any path that reaches
the engine without declared tools.

## 94. `patch: tool-scalar-type-coercion` — the same gap, for scalars

> **RETIRED on the 2026-10-04 rebase** onto upstream #742, plus one ported rule (integral float → int for `integer`). Fork tests kept.

**Problem.** #92 taught `_coerce_tool_arguments` to recover `array`/`object`
parameters delivered as JSON text. It stopped there — but the XML-ish tool
dialects carry **every** `<parameter=name>` value as raw text, so
`number`/`integer`/`boolean` fields arrive as strings too.

Found by auditing a live opencode session after the #93 deploy. The DRY
corruption classes were gone (tool failures 27% -> 7%, `edit` 2/7 failing ->
13/13 clean), and 3 of the 4 remaining failures were all one thing:

    SchemaError(Expected number | undefined, got "440"    at ["offset"])
    SchemaError(Expected number | undefined, got "300000" at ["timeout"])
    SchemaError(Expected number | undefined, got "600000" at ["timeout"])

`read` with `offset="440"`, `bash` with `timeout="300000"` — the model's values
were correct, only their JSON type was wrong. (The 4th was the user declining a
permission prompt, not a failure.)

**Fix.** `_decode_json_parameter` now splits structural from scalar. Structural
is unchanged: only `[`/`{` opens one. Scalars parse back when the declared type
is `number`/`integer`/`boolean`.

**Guards, all pinned by tests:**

- **`bool` is checked before `int`** — it is an `int` subclass in Python, so
  without this `"true"` would satisfy an `integer` schema.
- **Never coerce when the schema also permits a `string`** (`["string",
  "number"]`): there the text already IS a valid value and converting would
  change its meaning.
- `"4.0"` is accepted for an `integer` (unambiguous); `"4.5"` is not.
- `"0"` and `"false"` coerce correctly — falsy results must not read as "no
  coercion", which is why the caller tests `is not None`.
- `"0x10"`, `"007"`, `"1,000"`, `"null"`, prose and empty strings are all left
  verbatim. Same no-fabrication rule as #92.

**Verification.** 22 new tests, including the three live failures verbatim and
every guard above, plus #92 regression coverage (arrays/objects still coerced,
malformed arrays still left alone, string-schema stringification intact). Full
suite **3464 passed / 31 skipped / 30 deselected**. `ruff` clean.

**Note on `black`:** running it over `server.py` reformats 33 lines of
unrelated upstream-owned code, which this fork deliberately leaves drifted. The
change was reverted and re-applied without it; the added code is black-clean on
its own and the pre-existing drift is byte-for-byte unchanged (same 3 hunks,
shifted by this patch's line count). Do not run `black` across `server.py`.

## 95. `patch: prefill-step-size-threading` — the CLI knob must reach the batched scheduler

> **Status (2026-09-15 rebase): PARTIALLY RETIRED.** Upstream merged the same
> fix as `d80db21` (#729) — the `serve_command` site is now upstream's line
> (plus registry-clone threading and positive-int validation). Still fork-only:
> the `bench_command` site and this patch's serve-path regression test.

**Files:** `vllm_mlx/cli.py` (both `SchedulerConfig(...)` sites),
`tests/test_cli.py` (+1)

Upstream issue #729, verified live on 2026-09-02 the hard way: a prefill
step-size sweep (2048/4096/8192, fresh process per rung, 25K-token cold
prompts) returned byte-identical prefill rates (201–206 tok/s) — because
`serve` threaded `mllm_prefill_step_size` into `SchedulerConfig` but never
plain `prefill_step_size`, so every continuous-batching route has always
run the 2048 default regardless of the flag. One line per site; the #48
relief path is unaffected (it overrides `batch_gen.prefill_step_size`
downward at runtime and now starts from the operator's value instead of a
silent constant).

The corrected sweep (post-fix, same protocol, plus a 512 rung as a
threading canary) is recorded in the deployed-state row: the canary proves
the flag lands, and the 2048-vs-4096/8192 comparison is the real answer to
the "LM Studio measured 1.5x" lead.

**Verification:** regression test drives `serve_command` end-to-end on the
continuous-batching path and asserts `scheduler_config.prefill_step_size`
carries the flag. Full suite green in the commit.

## 96. `patch: moe-gateup-fusion` — one gather_qmm per expert MLP, env-gated

**Files:** `vllm_mlx/moe_fusion.py` (new), `vllm_mlx/engine/batched.py` +
`vllm_mlx/engine/simple.py` (load hooks), `tests/test_moe_fusion.py` (new, 5)

The last lever of the 2026-09-02 ranked list, and the only positive one
after five nulls. At decode shapes the expert MLP is dispatch-bound: two
back-to-back `gather_qmm` calls (gate, up) where one suffices. Microbench
at Qwen3.6-35B-A3B production shapes (2048→256×512, top-8, 4-bit g64) on
the M1 Ultra: fusing saves 29–50µs per MoE layer → 1.2–2.0ms per decode
step over 40 layers, ~10–15% of an ~11.5ms step. This is mlx-lm #956
(+8.6% measured upstream), implemented fork-side at load time until it
lands there.

**Mechanism.** `FusedSwitchGLU` concatenates gate/up quantized tensors
(weight/scales/biases, and a linear bias when present) along the output-row
axis — `[up; gate]` so the split maps onto `activation(x_up, x_gate)` —
and replays `SwitchGLU.__call__`'s sort logic verbatim around a single
`gather_qmm` + `mx.split`. Quantized rows are independent, so the fused
matmul computes identical per-row dot products: tests assert **exact**
`mx.array_equal` with the stock module on both the decode path and the
`indices.size >= 64` gather-sort path.

**Safety rails** (the pin-ceiling discipline): env-gated
`VLLM_MLX_MOE_GATEUP_FUSION=1`, default OFF; fuses only when gate/up match
in shape/group_size/bits/mode/bias-ness — anything else is skipped and
counted, model runs stock; walk failures degrade to unfused; mlx-lm
imports guarded + class-name matched so an upstream restructuring is a
no-op, not an ImportError. `FusedSwitchGLU` is deliberately NOT an
nn.Module: it stays out of the parameter tree so `model.parameters()`/
sanitize/quantize flows remain exactly upstream's. Hook runs after
`realize_module_arrays` and before `--compile` on the batched engine;
SimpleEngine fuses the inner model after `load()`.

**Applies to** every SwitchGLU-based MoE on the fleet: Qwen3.6-35B-A3B
(both routes), Coder-Next, gpt-oss-20b, gemma-4-26B-A4B, GLM-4.7-Flash.
NOT the vision path (mlx-vlm classes).

**Verification:** 5 unit tests (exact equality ×2 paths, nested/listed
walk replacement, env gate default-off, quant-mismatch skip); full suite
green in the commit; live A/B on the Studio recorded in the deploy row —
arming is per-route config after that gate.

## 97. `patch: vendored-qwen4-exp` — Qwen3.8-Flash-Next on a 64 GB box

**Files:** `vllm_mlx/vendored/qwen4_exp/` (new: registration module +
`vendor/mlx_vlm/models/qwen4_exp/` — 8 files vendored from oMLX),
`vllm_mlx/models/mllm.py` (load hook), `tests/test_qwen4_exp_vendored.py`
(new, 10), `tests/fixtures/qwen4_exp_reap288_config.json`.

mlx-lm at the pin (`f4f3b57`) does not know the `qwen4_exp` architecture,
and mlx-vlm "0.6.17" turns out to exist in at least two different builds
under the same version number — the laptop wheel has no `qwen4_exp` at
all, while the Studio's ships a **resident-only** one (no
`configure_ple_runtime`, no `DiskBackedShardedEmbedding` — found live
2026-09-06 when it shadowed the vendor tree and broke the first smoke).
The registration therefore PREPENDS the vendor paths and purges any
pre-imported `mlx_vlm.models.qwen4_exp` from `sys.modules`, then verifies
the import resolved inside the vendor tree — the fork's implementation
must win regardless of the installed build, because only it carries the
SSD-backed PLE mode. The architecture in question (Qwen3.8-Flash-Next, 180B-A6B, hybrid 3:1
GDN:qwen-sparse-attention, 262K ctx, multimodal) — and its REAP-pruned
variants are the first 180B-class checkpoints that fit this box: the arch
carries a ~29 GB hashed n-gram PLE embedding table that can stay on SSD
(mmap + per-token row gathers), so `Qwen3.8-Flash-Next-REAP-288-MLX-4bit`
(68 GB on disk) runs in ~40 GB resident. Verified end-to-end on the Studio
via oMLX 2026-09-06 before porting: 24.7 tok/s decode short-ctx / 22.8 @7K,
312 tok/s cold prefill, needle + bug-hunt quality checks sharp (see
`docs/fork/` ledger and the infra README deploy log for the smoke).

**Provenance.** Vendored from oMLX (jundot/omlx, Apache-2.0) at
`v0.6.4-35-ge69d707`, `omlx/patches/mlx_vlm_qwen4_exp_compat/`. Local
edits, kept deliberately minimal so re-vendoring is a copy: (1) the
top-level `dequantize_fp8_weights` import (oMLX-internal) is replaced by a
`weight_scale_inv`-signature guard that raises `NotImplementedError` for
FP8 checkpoints — BF16/MLX-quantized conversions never hit it; (2) PLE
mode env var is `VLLM_MLX_QWEN4_PLE_MODE` (`auto`/`resident`/`mmap`,
default auto = mmap when checkpoint > 70% of RAM), with the oMLX name as
fallback; (3) nothing else — the oMLX custom-kernel imports in
`qsa_fast.py` are already try/except-guarded upstream and fail soft to
pure-MLX paths here, and the Lightning-MTP hooks stay dormant because the
fork never binds an MTP owner (spec decode is refuted on this hardware,
ledger entry). `residency.py`/`virtual_ple.py` (oMLX UI estimates, FP8→oQ
conversion) deliberately not vendored.

**Mechanism.** `vllm_mlx.vendored.qwen4_exp.apply_qwen4_exp_compat_patch()`
appends the vendor tree to `mlx_vlm.__path__`/`mlx_vlm.models.__path__`,
so `mlx_vlm.models.qwen4_exp` resolves from the fork while the vendored
module's `..qwen3_5`/`..qwen3_vl`/`..base` relative imports resolve
against installed mlx-vlm 0.6.17 (all symbols verified present), plus a
`prompt_utils.get_message_json` shim mapping `qwen4_exp` →
`qwen3_5_moe`'s media layout. `MLXMultimodalLM.load()` (both engines
construct it) reads `config.json` first and, for `model_type ==
"qwen4_exp"`, registers + binds the PLE storage mode to the resolved
checkpoint dir before `mlx_vlm.load()` picks a model class.

**Verification:** 10 unit tests — registration idempotence, vendor-tree
resolution, prompt shim equivalence, real REAP-288 config parse (288
experts, 48 layers, 12 QSA + 36 GDN), PLE mode thresholds + env
precedence, SSD-backed gather == resident reference (dense BF16 and
affine 4-bit paths, byte-exact / 1e-2), out-of-range rejection, FP8
rejection. Full-model load/generation is a Studio gate (68 GB checkpoint)
— record it in the infra deploy log before any route change. Known
follow-ups, deliberately not in this patch: per-call host sync in the PLE
gather (`mx.eval` + `tolist` per token — hot-row LRU cache, async
next-step prefetch and prefill read-coalescing are the measured-improvement
candidates), batched-engine cache integration for the QSA/GDN/PLE state
tuple (the #80 unknown-shape tripwire will classify it opaque = no partial
restore until taught), and tool/reasoning parser wiring at route setup.

**Live smoke (Studio, 2026-09-06, source-tree via PYTHONPATH on port 9701,
fork untouched in the production venv):** BatchedEngine + MLLM path, PLE
mode auto→mmap, **39 GB phys_footprint**, T=0 generation correct with clean
reasoning/content separation, and — the capability oMLX's own serving
lacks — **`finish_reason=tool_calls` with well-formed arguments via the
`qwen3_coder` parser**. ~20 tok/s incl. prefill (a few tok/s under oMLX:
its vendored GDN/QSA Metal kernels and fused-decode shims don't run here —
that delta is the follow-up list). Warm resend showed no `cached_tokens`:
prefix reuse on the qwen4_exp MLLM path is the documented follow-up above,
not a regression. Three cross-build guards were added during the smoke
(`_target_verify_linear(s)` fallback, MTP-kwargs passed only when set,
oMLX prompt-priming import guarded) — all three exist because "mlx-vlm
0.6.17" is not one build: the laptop wheel and the Studio wheel differ in
BOTH directions under the same version string.

## 98. `patch: mllm-repetition-stop` — the MLLM path gets the repetition rail

**Files:** `vllm_mlx/mllm_scheduler.py`, `tests/test_repetition_stop.py` (+6).

Found live on the qwen4_exp route the day it shipped: asking about an
entity the REAP-pruned model doesn't know ("Kosice") drove an exact T=0
reasoning loop (`'"Kosice" is a typo for "Kosice"?'`) to every cap with
`VLLM_MLX_REPDETECT=1` armed and silently ignored — the MLLM scheduler was
the one generation path without the #consumer-side repetition hook the
text scheduler has carried since the rail landed.

**Correction recorded here for the deploy-day claim:** the thinking-token
budget was reported "verified inert" on this path alongside REPDETECT —
that was WRONG. The budget's logits-processor pipeline is fully plumbed
through the MLLM engine (`chat_kwargs["logits_processors"]` →
`MLLMScheduler.add_request` → per-request processors applied in the
generator's decode step), and a live per-request probe
(`thinking_token_budget: 256` on the looping prompt) force-closed the
think block at ~256 tokens and produced a clean tool call. The earlier
"inert" read came from probes that never crossed the armed 8192 budget.
Only REPDETECT was genuinely missing; this patch adds it.

**Mechanism.** `MLLMScheduler._process_batch_responses` mirrors the text
scheduler's consumer hook: per generated token, `RepetitionStopTracker.
observe(uid, token, n)`; on a hit the request is force-finished — "stop",
or "length" while a schema grammar is mid-value (#89 semantics, the MLLM
path shares `grammar_unterminated`) — with the same log line and
`vllm_mlx_repetition_stops_total` metric. Because the generator never
learns about consumer-forced stops, the row is retired via
`schedule_removal([uid])` — the DEFERRED mechanism `abort_request` uses
(an eager `remove()` from the consumer can race an open Metal encoder
cross-thread; see the threading note above `abort_request`). Tracker
buffers are discarded in `_cleanup_finished` and `abort_request`, cleared
on `stop()`. Env knobs unchanged (`VLLM_MLX_REPDETECT=1` + the
repetition_stop.py tuning set); default OFF, armed per route.

**Verification:** 6 new consumer-level tests on a bare `MLLMScheduler`
(force-stop on a repeating stream incl. deferred-removal assertion,
varied stream untouched, disabled-by-default, generator-reported finish
wins, cleanup discards buffers); full suite green; live gate = the
"Kosice" recipe on the deployed route cutting the loop instead of burning
to max_tokens.


## 99. `patch: qwen3-xml-double-lt` — a `<` followed by `<` must not stall the element splitter

**Files:** `vllm_mlx/tool_parsers/qwen3_xml_tool_parser.py` (two call sites + comment), `tests/test_qwen3_xml_double_lt.py` (+72).

Found live 2026-09-15 during the infra AI-stack audit. A step-by-step replay of a
recorded openclaw Morning Digest came back with its state save as
`{"command": "cat > …/digest-state.json "}` — the `<< 'ENDSTATE'` heredoc body
gone. Reproduced on the live `Qwen3.6-35B-A3B-4bit` route (`qwen3_coder`): the
`heredoc` / `cpp_shift` harness cases went 0/4, versus 4/4 on `hermes`.
**Every `qwen3_coder` route was affected** — on the fleet that means the
Qwen3.8-27B routes (on this parser since 2026-08-22, infra 5b53053) and
REAP-288. Any tool argument containing `<<` was cut at the first `<`: bash
heredocs, here-strings `<<<`, `<<=`, C++ `std::cout <<`. Plain assistant text
containing `<<` was swallowed the same way.

**Mechanism.** `StreamingXMLToolCallParser._find_next_complete_element` holds
back a buffer fragment that `_looks_like_partial_tool_open` says could still
grow into a tool tag head (`<tool_call>`, `<function=`, `<parameter=` and their
closers). That is the guard that lets a bare `<function=Name` head arrive across
chunks without leaking as text. In the two branches where a second `<` is
already buffered before any `>`, it checked `buffer[:tag_end]`. For `<<` that
fragment is exactly `"<"`, a prefix of every tag head, so the splitter answered
"wait" on every call and never advanced. The text before the first `<` had
already been emitted as the parameter value, and everything after it was
dropped at end of stream. `extract_tool_calls` runs the same splitter over the
whole text, so non-streaming truncated identically. A single `<` was unaffected
(`< 3` is not a tag-head prefix).

**Fix.** Check the fragment *including* its terminating `<` (`buffer[: tag_end + 1]`).
No tag head contains `<` after its first character, so a `<`-terminated
fragment can never match the prefix form. Genuine partial heads are unaffected
for two reasons. First, a lone trailing `<` or `<func` with nothing buffered
after it goes through the untouched no-second-`<` branch and still waits.
Second, the `fragment.startswith(prefix)` form (`<function=Ag…`) still matches.

**Upstream:** the same code sits on `waybarrios/vllm-mlx` main
(`_looks_like_partial_tool_open(buffer[:tag_end])` at both sites). **Upstream PR
candidate** — a two-line change in an upstream-owned file; retire on merge.

**Verification:**
- **New module, red then green.** Red before the fix: 58/72 failing — non-streaming
  7/9 values, streaming 42/54 across chunk sizes 1–13, a typed parameter after
  a heredoc, plain content, and the partial-head hold-back. Green after.
- **Existing tests.** The qwen3-XML parser, chunk-boundary (incl. bare-`<function=`),
  registration, tool-call promotion, argument coercion and tool-parser tests all
  pass: 328 passed together with the new module.
- **Full suite:** 3673 passed / 31 skipped / 30 deselected (= the 2026-09-15 rebase baseline of 3601 + the 72 new cases). `ruff` clean; `black` clean on the new test module
  (the parser file is left unformatted per policy).
- **The original offline repro against this tree:** the recorded openclaw heredoc,
  `<<EOF` and `std::cout <<` now parse intact in both paths.
- **Live gate after deploy:** `mac-studio/benchmark/tool_parser_ab.py --cases
  heredoc,cpp_shift` (infra repo) on the Qwen3.8 routes.

**Not addressed (format-level, separate):** a literal `</parameter>` inside an
argument value still closes the parameter. Qwen-XML has no escaping, and every
parser measured mis-splits it.

## 100. `patch: hybrid-finish-store` — concurrent hybrid chains must store at finish again

**Files:** `vllm_mlx/scheduler.py` (one gate in `_process_batch_responses`), `tests/test_batched_system_kv.py` (+1 wiring-level regression test).

Found live 2026-09-16 from idealplace's parallel opencode CI reviewers on
`Qwen3.8-27B-4bit`: `/v1/status` read misses 14, hits 0, **`entry_count` 0**, and
every store counter at 0 (`boundary_stores`, `grown_stores`,
`pressure_skipped_stores`, `evictions`, SSD `spill_count`). Route logs had **zero
`[batched_system_kv] store request=` lines ever** on both Qwen3.8-27B routes
(49 and 214 finishes). Interactive single-session use kept hitting, so it looked
healthy.

**Mechanism.** The batched hybrid bag (#34) has two store paths:
- **Prompt-boundary store** (#35): solo-only by design (`len(scheduler.running) <= 1`),
  so its snapshot doesn't inflate batch TTFT.
- **Finish store** (`store_finished`): the path concurrent chains rely on. It needs
  `request._extracted_cache`.

Upstream #683 (`e846727`, taken in the 2026-08-18 v0.4.1 rebase) gated that
extraction on `not _prompt_output_entry_is_useless(raw_cache)`, i.e.
`can_trim_prompt_cache`. Its reasoning holds for upstream's
`memory_aware_cache`: a prompt+output key is only reusable after a trim.
`ArraysCache` is never trimmable, so on **every hybrid model** (Qwen3.5/3.6/3.8,
Qwen3-Next) the extraction was skipped. The finish store no-oped, and any
concurrent traffic left the bag empty. The hybrid bag never trims anyway: it
restores a shorter prefix by slicing attention KV and replaying the nearest
recurrent checkpoint (#19/#34). The #34 docstring "concurrent chains still store
at finish" had been false since that rebase.

**Fix.** Keep the extraction whenever `self.hybrid_kv is not None`. Upstream's
gate still applies unchanged to the non-hybrid-bag paths.

**Safety re-check (#48 / #683 buffer exhaustion):**
- **Pressure gate still applies.** `BatchedSystemKV.store()` still runs the
  `under_pressure()` / `_store_would_overshoot()` gate before materializing a
  non-grown full-chain copy.
- **Buffer count stays bounded.** #683's failure was unbounded entry
  accumulation (45 entries, `[metal::malloc] Resource limit (499000) exceeded`).
  The hybrid bag is capped by `VLLM_MLX_SYSTEM_KV_SLOTS` (default 4) plus the RAM
  budget, and grown stores reference donor segments with
  `_SEGMENT_CONSOLIDATE_AT` consolidation.
- **Snapshot path doesn't reach hybrid routes.** The prompt-only snapshot path
  (`_store_prompt_only_cache`) returns early without `memory_aware_cache`, which
  the hybrid bag replaces.

**Second half: what reopening the finish store exposed** (first live deploy of
the gate fix, `e2c3fad`, 2026-09-16). The concurrent finish store worked: a CI
chain that overlapped two probe requests logged `store … tokens=4504
stored=True`. But the two ~5.2K-token probes and their follow-up were all
refused (`skipping store under memory pressure`, `pressure_skipped_stores`
0→3), at 25 GB active on a 64 GB box. Cause:
- **Tiny entries got stored.** A 17-token warmup had just been stored at finish
  (`tokens=17 stored=True`). Before this patch that was unreachable: boundary
  stores already skip under `partial_min` new tokens, and the finish store never
  ran on hybrids.
- **The overshoot gate priced from it.** `_store_would_overshoot` learns
  bytes/token as `entry bytes / tokens` from the newest entry. A hybrid entry's
  bytes are dominated by FIXED checkpoint-class state (hundreds of MB of
  deltanet state on a 27B), so a 17-token entry taught roughly MB/token. A
  ~5K-token store then priced itself at tens of GB. Grown stores bypass the gate,
  which is why the CI chain got through.

Fixes, both in `batched_system_kv.py`:
- **`store()` skips chains below `partial_min`.** `fetch` needs an LCP ≥
  `partial_min`, so such an entry can never serve a restore. It only burns a slot
  of the 4-entry bag and teaches the estimator.
- **Per-token cost counts trim-class bytes only.** Entries now record
  `trim_bytes` / `fixed_bytes`. `bytes_per_token()` returns attention-KV
  bytes/token, and the overshoot gate prices `tokens × bpt + fixed_store_bytes()`.
  Pure-attention models have `fixed = 0`, and their per-token figure is unchanged
  (no checkpoint ladder). The admission gate's learned-bpt FALLBACK also gets
  KV-only bytes/token, which is what padded KV actually costs; its primary input
  (`_measured_bytes_per_token`) is unchanged.
  - **2026-07-09 crash math still holds:** 94K tokens × ~64 KB + fixed state ≈ the
    measured 7 GB copy, so that store is still refused.

**Upstream:** N/A. The batched hybrid bag is fork-owned.

**Verification:**
- **Red then green.** `test_concurrent_hybrid_requests_each_store_at_finish`
  drives two real hybrid caches (KVCache + ArraysCache) through
  `_process_batch_responses` then `_cleanup_finished` on a real scheduler +
  `BatchedSystemKV`. Before the fix it was red (`_extracted_cache` never set);
  after, green with 2 entries. The old `test_cleanup_finished_stores_into_hybrid_kv`
  set `_extracted_cache` by hand and could not catch this.
- **New estimator tests.** `test_sub_floor_chain_is_not_stored` checks that a
  17-token chain takes no slot and teaches nothing.
  `test_short_entry_does_not_poison_the_overshoot_gate` stores a 300-token entry
  with ~1 MB of fixed recurrent state, then a 5K store under a 9 MB watermark:
  stored, 0 pressure skips. A copy whose FIXED part really crosses the watermark
  is still refused.
- **Full suite:** 3676 passed / 31 skipped / 30 deselected (#99 baseline 3673 + 3). `ruff` clean.
- **Live gate after deploy:** two concurrent ≥2K-token prompts should produce
  `store request=… stored=True` twice and `entry_count` 2, then a hit on a
  follow-up turn.

## 101. `patch: dynamic-kv-budget` — the system-KV bag grows into idle headroom

**Files:** `vllm_mlx/batched_system_kv.py` (`effective_ram_bytes`, budget enforcement, stats), `tests/test_batched_flip_enablement.py` (+4).

**Why.** `VLLM_MLX_SYSTEM_KV_RAM_MB` is one static number, so it is always wrong
for one of the two regimes the Studio serves.
- **Single-session regime:** one opencode session on the 64 GB box (Qwen3.8-27B-4bit
  ≈ 15 GB weights + one deep row) leaves 20+ GB of the 60 GiB working set idle,
  while the bag evicts at a few GB.
- **Concurrent regime:** 2026-09-16, after #100 made hybrid stores work under
  concurrency, 4 deep idealplace CI rows hit a real Metal OOM (peak 55.9 → 62.6 GB
  in one 16K-token prefill step) even with the bag already emptied by #48 relief.
  A large static budget is unsafe there.

Measured entry size (SSD index `memory_bytes`, exact): 65,536 B/token attention
KV + 146.8 MiB per recurrent-state copy (≤ ~9 copies at depth), i.e. ~2.4 GiB
@18K and ~3.7 GiB @40K.

**Design (opt-in, `VLLM_MLX_SYSTEM_KV_RAM_DYNAMIC=1`).** `RAM_MB` becomes the
floor, and at every budget enforcement (each entry insert):

    budget = clamp(bag + (watermark_bytes − active − RAM_RESERVE_MB), RAM_MB, RAM_MAX_MB)

- **Stable across an eviction pass.** `bag` is inside `active`, so evicting an
  entry lowers both sides equally.
- **Two regimes.** Idle, the bag keeps chains up to the free headroom minus a
  reserve. Under concurrent load the budget clamps to the floor, and #48 relief
  keeps shrinking the bag between steps.
- **Reserve** (default 8192 MB) covers the next prefill/batch spike; the measured
  single-step jump was +6.7 GB.
- **Static fallback.** Without an armed watermark (no headroom signal) or Metal,
  the static budget applies unchanged.
- **Cost:** one `mx.get_active_memory()` call per insert.
- **Unchanged:** the store overshoot gate (#48/#100) still prices each copy
  against the watermark, and slots still cap entry count (#683 buffer bound).

**Stats.** `max_memory_mb` now reports the CURRENT effective budget (equal to
`RAM_MB` in static mode). New fields: `ram_budget_mode`, `ram_floor_mb`,
`ram_max_mb`, `ram_reserve_mb`.

**Upstream:** N/A. The batched hybrid bag is fork-owned.

**Verification:**
- **Unit tests (mocked allocator, ~1 MB hybrid entries, 90 MB threshold).**
  Idle (20 MB active) keeps 4 entries over a 2 MB floor. Busy (85 MB) evicts to
  the floor (2 entries). `RAM_MAX_MB=3` caps at 3 entries. No watermark means
  static behavior (2 entries).
- **Full suite:** 3680 passed / 31 skipped / 30 deselected (#100 baseline 3676 + 4). `ruff` clean; no new `black` findings in touched files.
- **Live gate after deploy:** on Qwen3.8-27B-4bit (floor 8192, reserve 8192, max 20480), a solo session's `/v1/status` `max_memory_mb` should float well above the floor. Under 2+ deep CI rows it should return to 8192 with no pressure crash.

## 102. `patch: admission-bpt-floor` — a recreated generator must not wave the whole queue through

**Files:** `vllm_mlx/batched_system_kv.py` (`should_defer_cobatch` pricing + `VLLM_MLX_BATCHED_BPT_FLOOR_KB`), `tests/test_batched_flip_enablement.py` (+2).

**Found live 2026-09-16** on Qwen3.8-27B-4bit under idealplace opencode CI (46–66K-token agent turns), with the #40 KV-budget gate armed at `VLLM_MLX_BATCHED_KV_BUDGET_MB=4096`:
- **Recovery loop.** Metal OOMs at 11:33:44Z and 11:44:49Z (peaks 63.9 / 63.2 GB). Each time `generation_error_recovery` aborted 4 requests and cleared the bag, then the next scheduling pass admitted the queue again: `running=1→2→3` for 45,351 + 66,304 + 46,321-token rows **within 2 ms**, with no defer line, and OOM followed.
- **The gate works with sane pricing.** In between, it deferred correctly whenever it priced sanely (`≈ 6514 MB > 4096 MB at 2 seats [bpt 53.8 KB/tok, measured]`).

**Mechanism.**
- **Measured wins whenever it's non-zero.** `_measured_bytes_per_token` = `BatchGenerator.prompt_cache_nbytes` / Σ logical tokens of the running set. The gate used it and fell back to the learned estimate only when it was exactly 0.
- **After a recreate it collapses.** Right after the generator is recreated (recovery, cold spawn), freshly admitted rows count their FULL prompt in the denominator while holding almost no allocated KV (only a restored prefix, e.g. 3,324 tokens). The ratio collapses toward 0 without reaching it, so each successive admission in the same pass is priced at a few KB/token.
- **Unbounded admission.** The whole waiting queue passes up to `--max-num-seqs`.
- **The #52 docstring's biases don't cover it.** Its "conservative" bias (padding charged to logical tokens) assumed rows are prefilled; unprefilled rows bias the other way.

**Fix.** Price with the LARGEST of three estimates:
- **measured** (unchanged).
- **learned:** `bytes_per_token()`, the #100 KV-only exact figure from the newest entry. It persists across an emptied bag, so it survives recoveries within the process.
- **floor:** new env `VLLM_MLX_BATCHED_BPT_FLOOR_KB` (default 0), for a cold process that has neither (e.g. a llama-swap restart with a waiting queue). Set to the model's KV bytes/token: Qwen3.8-27B = 64 KiB (16 attention layers × 2 × 4 KV heads × 256 × bf16).

Defaults unchanged when the floor is unset and nothing is learned (the existing cold-cache test still admits).

**Verification:**
- **Red then green.** `test_kv_budget_not_fooled_by_unprefilled_rows_after_recovery` uses a learned bpt with a 1-byte measurement and a burst that must defer. `test_kv_budget_bpt_floor_arms_a_cold_process` checks a 66K candidate defers with the floor, and still admits without it (old behavior pinned).
- **Full suite:** 3682 passed / 31 skipped / 30 deselected (#101 baseline 3680 + 2). `ruff` clean; no new `black` findings in touched files.
- **Live gate after deploy** (route env `VLLM_MLX_BATCHED_BPT_FLOOR_KB=64`): no multi-row admission of deep rows right after a `generation_error_recovery` or respawn. Defer lines should show `bpt 64.0 KB/tok, learned|floor`, and no Metal OOM should occur under the same CI load.

## 103. `patch: unaccounted-memory` — what the bag doesn't count must not pin the route at its watermark

**Files:** `vllm_mlx/scheduler.py` (recovery + two `list(self.waiting)`), `vllm_mlx/batched_system_kv.py` (promote snapshot, relief ordering, SSD wiring, stats, refusal reason), `vllm_mlx/system_kv_ssd.py` (`drop_backlog`, bounded busy-write, writer ref release, stats), `vllm_mlx/memory_pressure.py` (`before_evict` hook), `vllm_mlx/metrics.py` (+2 gauges), `tests/test_fork_invariants.py` (new, 11).

**Found live 2026-09-16/17** on Qwen3.8-27B-4bit under idealplace opencode CI. `/v1/status` at 09:18 on 09-17: **bag 0 entries / 0 MB, running 1, waiting 0 — active 52–54 GB** (one deep row on 15 GB of weights is ~25 GB). 51 Metal OOMs since midnight, `pressure_cache_clears` 3,864 in 67K steps, the bag wiped 61 times, a reviewer turn at 651 s. The 09-16 storm (14:47–15:52Z, 73 OOMs, peaks to 71 GB at `running=1`) had been attributed to a co-resident 35B; the 35B's own log shows it was not loaded in that window. Every guard (#48 relief, #101 budget, #102 gate) prices the *bag* — and three holders sit outside it:

1. **The SSD spill backlog (~12 GB, the big one).** The writer defers every write until `idle_check()`; on the batched path idle = `not scheduler.running` (`scheduler.py`), and a route under agent load is never idle. Log: backlog at **11.5 GB 23 minutes after spawn, 11.5–12.0 GB for the next 3 h; 4 spills written, 30 dropped.** The queue holds its own references to the flattened arrays, so relief evicting the mirrored bag entry frees nothing — relief burned the useful cache while the dead weight stayed. The 12 GB cap and idle-only policy were sized for SimpleEngine's turn gaps (2026-06-12).
2. **Recovery leaked checkpoint ladders.** `_recover_from_generation_error` aborts rows but never called `hybrid_kv.discard_pending` (the normal abort path does), and the `except` branch `break`s past `_cleanup_finished`. Each aborted row kept up to 8 × 146.8 MiB of recurrent state; a row that HIT holds references to its **donor's** checkpoint arrays (`fetch` installs `list(inherited)`), so the leak also pinned evicted entries. Signature: post-recovery baseline ratcheting `55.9 → 57.2 → 63.0 → 65.6 → 67.1 → 68.4 → 69.0 → 70.8 → 71.2 GB` across the storm, relief logging "evicted 1 snapshot entry" nine times.
3. **The writer's loop locals** kept the last-written snapshot referenced until the *next* spill arrived (indefinitely on an empty queue) — one entry, 1–4 GB.

Same incident, separate bug: `promote_ssd_pending` iterated the live `scheduler.waiting` deque on the executor while `add_request` appends on the event loop → `RuntimeError: deque mutated during iteration` ×15 on 09-16, each one killing the batch generator through the leaking recovery.

**Fix.**
- **Recovery** mirrors `_do_abort_request`: drops `prompt_cache` / `_extracted_cache` and discards the pending ladder for every aborted id.
- **Deque:** `list(scheduler.waiting)` in the fork seam, plus the two same-shaped iterations in `scheduler.py` (upstream's `_try_promote_ssd_pending`, and the status handler, which reads the deque from the event loop).
- **Backlog is relievable.** `SystemKVSSDStore.drop_backlog()` drains the queue *and* the spill the writer is holding in its idle-wait (generation bump + wake event). `PressureManager.relieve` gains an optional `before_evict` hook; the bag passes the backlog drop, so a breach the backlog can absorb costs **no** cache entry. Not counted as an eviction (`pressure_backlog_drops`, SSD `backlog_drops`).
- **Backlog is bounded for batched routes.** `VLLM_MLX_SSD_SYSTEM_KV_MAX_QUEUED_GB` (batched default **4**, was a hardcoded 12; an empty queue still admits one oversized spill) and `VLLM_MLX_SSD_SYSTEM_KV_BUSY_WRITE_S` (batched default **30**; 0 = never): after that wait a queued spill is written while busy, but only when `not under_pressure()`. SimpleEngine keeps both old behaviours (config defaults unchanged, pinned by a test).
- **Writer releases** `item` / `tensors` after every iteration.
- **Visible from now on:** `/v1/status` cache block gains `pending_ladders`, `pending_ladder_mb`, `pressure_backlog_drops`; the `ssd` block gains `queued_bytes`, `queue_depth`, `backlog_drops`, `busy_writes`. Prometheus: `vllm_mlx_cache_pending_ladder_bytes`, `vllm_mlx_cache_ssd_queued_bytes`. The store-refusal line now carries `reason=over_watermark|copy_would_overshoot`.

**What this does NOT change:** no threshold moves. Watermark 85, `KV_BUDGET_MB=4096`, the #101 reserve and `MAX_PROMPT_TOKENS` were all tuned on a process carrying 12–25 GB of unaccounted memory — re-ladder them on a clean process before touching any (plan: `docs/fork/improvement-plan-2026-09-16.md`, P1-2).

**Upstream:** N/A — fork-owned modules; the two `list(self.waiting)` one-liners are upstreamable on their own.

**Verification:**
- **Red then green.** `tests/test_fork_invariants.py`: all 11 fail with `vllm_mlx/` stashed to `5edda49`, all pass patched. Recovery through the helper *and* through the real `step()` except-branch (mock generator raising the Metal OOM string → `finish_reason="error"`, `pending_ladders == 0`); promote hook surviving a racing `waiting.append`; `drop_backlog` releasing queued + held spills with the writer still alive afterwards; busy-write gated on the memory check; writer frame locals `None` after a write; relief dropping the backlog with **0 evictions**, and still evicting when the backlog is empty; batched env defaults/overrides; both gauges through `render_metrics`.
- **Full suite:** 3693 passed / 31 skipped / 30 deselected (#102 baseline 3682 + 11). `ruff` clean.
- **Live gate after deploy** (idle window — a config reload restarts every model): under the same CI load, `ssd.queued_bytes` ≤ 4 GB and draining (`busy_writes` > 0), `pending_ladders == 0` whenever `num_running + num_waiting == 0`, the `[Metal memory] active=` line after any `[generation_error_recovery]` no higher than before the request, `entry_count` > 0 sustained, `pressure_cache_clears` per 1K steps down by an order of magnitude from 57.

## 104. `patch: recovery-error-signalling` — an engine-side abort must not read as an answer

**Files:** `vllm_mlx/engine/base.py` (`GenerationAborted`, `raise_if_generation_aborted`), `vllm_mlx/engine/batched.py` (4 output sites), `vllm_mlx/scheduler.py` (`error_kind` + recovery counters), `vllm_mlx/server.py` (503 translation, 503-shaped stream frames, status keys), `tests/test_fork_invariants.py` (+8).

**Found 2026-09-16** in the Qwen3.8-27B-4bit route log: **2,266 responses, 100% HTTP 200** — including 105 Metal-OOM recoveries and 16 zero-token streams. `generation_error_recovery` reports each aborted row as an ordinary finished output with `finish_reason="error"` and no exception crosses any layer, so:
- **streaming:** an empty delta stamped `finish_reason:"error"`, a zero usage chunk, `[DONE]` — #91's `_stream_error_chunk` lives on the `except` branch this path never reaches; `result_label` stayed `"success"`, so `stream_aborts_total` was **not** incremented, and a mid-stream OOM after N tokens was metered as a successful request;
- **non-streaming:** `ChatCompletionResponse(content=None, finish_reason="error")`, status 200.

No OpenAI client checks `finish_reason == "error"`. LiteLLM (`num_retries: 0` in our config) passes it through as a clean turn; opencode retries only on status ≥ 500 or a message matching `429|5xx|overloaded|service unavailable|internal error`, and never on empty output — a dead reviewer turn and an empty answer were indistinguishable. (#103 removed the *cause* of that day's OOMs; this makes the next abort, whatever causes it, visible.)

**Fix — translate once, at the engine layer.**
- `RequestOutput.error_kind` already existed (MLLM `prompt_too_long`). Recovery now stamps `"oom"` (Metal `Insufficient Memory`) or `"generation_error"`, and counts `generation_recoveries` / `recovery_aborted_requests` (scheduler stats → `/v1/status`).
- `raise_if_generation_aborted(output)` at the four `BatchedEngine` sites where scheduler outputs become `GenerationOutput` (text + MLLM, stream + non-stream) raises the typed `GenerationAborted`. `prompt_too_long` is excluded — it keeps its non-retryable 400 path. Good chunks already emitted still reach the client; the abort never does as text.
- **Server, non-streaming:** `except GenerationAborted` beside every `EngineBusy` handler → **HTTP 503 + `Retry-After: 15`**, `detail={error: generation_aborted, kind, message}`. 503 rather than 429: the request was fine, the engine was not, and 429 carries rate-limit cooldown semantics in LiteLLM.
- **Server, streaming** (headers long gone): a dedicated branch ahead of #91's generic one emits the vLLM/LiteLLM error frame in a **503 shape** — `{"error": {"message": "Service Unavailable (503): …", "type": "service_unavailable", "code": 503, "error": "generation_aborted", "kind": "oom", "retry_after": 15}}` then `[DONE]`; Anthropic dialect `overloaded_error`. Logged as one WARNING (the scheduler already logged the traceback), does **not** re-raise (an expected condition should not print an ASGI traceback), `result_label="error"` so `stream_aborts_total{phase}` and `inference_requests_total{result="error"}` finally count it. #91's generic frame is untouched.

**Deliberately not in this patch:** no engine-side retry (the recovery comment is right — the request that OOMed would OOM again; the *client* backs off); streaming `PromptTooLong` still arrives as a 200 + error frame (pre-tokenizing in the pre-stream probe costs a template render per request; `prompt_rejections` is 0 fleet-wide because the gateway caps first); out-of-band `/cancel` still ends without a terminal chunk. Both recorded in `docs/fork/improvement-plan-2026-09-16.md`.

**Upstream:** the `finish_reason="error"` → 200 shape is upstream's too; `GenerationAborted` + the 503 frame are a clean candidate for the upstreaming branches.

**Verification:**
- **Red then green.** 8 tests in `tests/test_fork_invariants.py`, all red with `vllm_mlx/` at `9b44443`: the helper's three cases; recovery through the real `step()` naming `oom` vs `generation_error` and counting itself; `BatchedEngine.generate` / `stream_generate` raising with the good chunks preserved; 503 + `Retry-After` and a source-level assertion that every `EngineBusy` handler has a sibling; chat stream before-first-token **and** mid-stream — exactly one frame, `code == 503`, message matching opencode's retry regex, `[DONE]` terminated, **no chunk carrying any `finish_reason`**, no raise, tracker `result="error"`, no traceback logged; completions stream; Anthropic dialect, with the #91 generic shapes pinned unchanged.
- **Full suite:** 3701 passed / 31 skipped / 30 deselected (#103 baseline 3693 + 8). `ruff` clean (CI invocation); no new `black` findings.
- **Live gate after deploy:** a recovery is rare after #103, so the gate is passive — the next `[generation_error_recovery]` line must coincide with `generation_recoveries` incrementing in `/v1/status`, a 503 (non-stream) or an `aborted by the engine` WARNING (stream) in the route log, and the opencode session recording an error / retry rather than an empty assistant message. No probe is needed; do not manufacture an OOM on the live route.

## 105. `patch: solo-prefill-guard` — a request that runs alone is examined too

**Files:** `vllm_mlx/batched_system_kv.py` (`solo_prefill_verdict` + seam, envs, stats), `vllm_mlx/scheduler.py` (one hook in `_schedule_waiting`, `_reject_at_schedule`, output merge in `step`), `vllm_mlx/memory_pressure.py` (`ceiling_bytes`), `tests/test_fork_invariants.py` (+7).

**The hole.** Every admission gate (#39 pad waste, #40 KV budget, #102 bpt floor, the watermark) prices **co-batching**: `should_defer_cobatch` opens with `if not scheduler.running: return False`, and the scheduler only calls it `and self.running`. A request that finds nothing running is admitted unexamined — the "progress guarantee". #48 relief acts *between* steps, and one prefill chunk realises the whole 64-layer graph in a single `mx.eval` (measured active→peak **+6.7 GB** on the 27B-4bit, 2026-09-16), so a solo prefill whose KV + chunk transient does not fit below the OOM wall dies mid-step, where nothing can help — and `generation_error_recovery` takes the process's in-flight state with it. **No clean-process incident yet**: the "solo OOMs" of 2026-09-16 were #103's unaccounted memory. This is defence, built now because #104 finally gives a schedule-time rejection an honest client-visible shape.

**Design (inert by default; armed by `VLLM_MLX_BATCHED_SOLO_TRANSIENT_MB`).** When a waiting request would run alone:

    need  = tokens_to_prefill × max(learned bpt, BPT_FLOOR_KB) + SOLO_TRANSIENT_MB
    limit = recommended_working_set × SOLO_CEILING_PCT/100        (default 95)
    admit if  mx.get_active_memory() + need ≤ limit

- **`tokens_to_prefill`, not the prompt length**: a restored prefix is already resident (inside `active`).
- **Against the OOM wall, not the relief watermark** — crossing the watermark is normal for a deep solo prefill and relief handles it.
- **Make room before rejecting.** Over the limit, everything that is pure cache goes first — the SSD spill backlog (#103 `drop_backlog`), then the bag LRU-first, `mx.clear_cache()` after each — and the projection is re-checked. Rejecting while holding droppable memory would be a false 503. (#37's evicted-donor store falls back to a full copy; pinned by a test.)
- **Only what still cannot fit is rejected**: finished at schedule time with `error_kind="insufficient_memory"` → #104's `GenerationAborted` → 503 + `Retry-After` / the 503-shaped stream frame. It fails *before* costing a prefill, so a client's bounded retries are cheap; the WARNING carries the full arithmetic. `continue`, not `break`: the queue behind it is still examined.
- Fails open on any error, off-Metal, or without a bytes/token estimate (set `BPT_FLOOR_KB`, as the #102 routes already do).

Stats: `solo_relief_passes`, `solo_rejections` (→ `/v1/status` cache block).

**Calibration (arming is a config change — not done in this patch).** Qwen3.8-27B-4bit: limit = 95% × 64.4 GB = 61.2 GB; weights ≈ 15 GB; `TRANSIENT_MB=8192` (measured 6.7 GB + margin); 64 KiB/token. With the bag emptied the largest admissible cold solo prefill is (61.2 − 15 − 8) GB / 64 KiB ≈ **560K tokens** — far above the route's 170K prompt ceiling, so on this route the guard never rejects; its effect is the *pre-emptive* make-room pass (e.g. 45 GB active + a 66K cold prefill = 57.6 GB: admitted untouched; 50 GB active → the bag is shed before the prefill starts instead of mid-ramp). The routes it would actually bound are the 45 GB-weight class (Coder-Next / Next-80B: 61.2 − 45 − transient leaves single-digit GB for KV — the same region as the measured 137K-safe / 148K-crash repeat-prefill wall, #53). **Measure that class's chunk transient and bytes/token before arming it there.**

**Upstream:** fork-owned (rides the #34-series branch).

**Verification:**
- **Red then green.** 7 tests, all red with `vllm_mlx/` at `3bb72fe`: inert unless armed; a fitting request is admitted untouched; **makes room first** (backlog dropped once, then two evictions, then admit — 0 rejections); rejects only what cannot fit with the bag emptied; prices `remaining_tokens`, not the prompt; not consulted while anything is running; scheduler wiring through the real `step()` — the rejected row never enters the batch, its output carries `error`/`insufficient_memory`, its pending ladder is discarded, the request queued behind it passes the guard, and #104's helper turns the output into `GenerationAborted(kind="insufficient_memory")`.
- **Full suite:** 3713 passed / 31 skipped / 30 deselected (#104 baseline 3701 + 5 invariants + 7). `ruff` clean; no new `black` findings.
- **Live gate after arming:** `solo_rejections` stays 0 on the 27B routes (by the arithmetic above); `solo_relief_passes` > 0 should coincide with *fewer* mid-prefill `memory pressure: evicted` lines, not more.

## 106. `patch: projected-cobatch-admission` — queued restores and co-batch admission see real memory

**Files:** `vllm_mlx/batched_system_kv.py` (`peek`, `restore_bytes`, `projected_cobatch_verdict`, gate 4 in `should_defer_cobatch`, lazy `fetch_for_request`, `materialize_pending_restore`, envs, stats), `vllm_mlx/scheduler.py` (one hook in `_schedule_waiting`), `tests/test_fork_invariants.py` (+9), `scripts/fork/e2e_lazy_restore.py` (new).

**Found live 2026-09-17**, 2.5 h after `VLLM_MLX_BATCHED_KV_BUDGET_MB` went 4096 → 8192 on Qwen3.8-27B-4bit: **three Metal OOMs (12:44, 12:47, 13:59 local), 6 requests aborted, peaks 63.0–63.6 GB.** The load was abnormal — 13 idealplace review runs + 1 dispatch stacked concurrently, all cancelled at 14:01 when reviews became opt-in — but the mechanism is general, and all three had one signature:

1. a ~65–70K-token row decoding at ~40–42 GB active (the #101 dynamic bag grown to ~20 GB of idle headroom);
2. a second deep row co-batched (8192 MB allows 2 × 65K);
3. a **67–72K-token cache restore realised for a request that was still WAITING** (`restore at 67566/69895 … prefilling 2329`) — OOM 17–28 s later.

The admission gates (#39/#40/#102) price *padded KV against a budget* and gate 3 looks at the present; **none asks what this admission adds to what the process already holds.** They are blind to (a) the bag's current size, (b) the merge-time padded copy, and (c) restored caches held by queued requests: `add_request` built the full restored copy (4–5 GB at 70K) the moment a request arrived, so every queued request pinned its restore for its whole wait, in no budget — three waiting ≈ 13 GB. And #48 relief acts only *between* steps, so "the bag can be shed" does not protect a single step. (The "≈30 GB worst case" reasoning behind the 8192 change assumed exactly that, and was wrong.) What held: #103 (no ratchet — active fell back to 29 → 18 GB), #104 (6 `aborted by the engine` warnings: clients got the 503 frame), and `MacStudioLLMGenerationRecovery` fired.

**Fix — two env-gated parts, both inert by default.**

- **`VLLM_MLX_BATCHED_LAZY_RESTORE=1`.** `add_request` only **matches** (`peek`: same LCP + `select_restore_pos` as `fetch`, no state slices, no copy, no counters) and marks the request `system_kv_pending` with `cached_tokens` / `remaining_tokens` set. `peek` LRU-touches the entry, so the chain a queued request is about to extend outlives an idle one while it waits. The copy is built by `materialize_pending_restore`, called from `_schedule_waiting` **past every gate**, on the executor thread — the thread that steps the batch, so the slices are recorded and evaluated where they are used (the #28 stream/thread class cannot arise; the eager path's cross-thread realise is what needed the workaround). An entry evicted during the wait degrades to a shallower hit or a miss (`lazy_restore_misses`); nothing else changes. Follows #36's `ssd_pending` pattern.
- **`VLLM_MLX_BATCHED_PROJECTED_ADMISSION=1`** (shares #105's `SOLO_TRANSIENT_MB` / `SOLO_CEILING_PCT`). Gate 4 in `should_defer_cobatch`: `active + merged padded KV at B+1 seats + the new row's prefill growth + its not-yet-built restore + one chunk's transient` vs the OOM wall. Over it, pure cache goes first — SSD spill backlog, then bag entries LRU-first **but only down to the RAM floor** (a second seat is not worth an empty cache) — and the projection is re-checked. **Only if shedding can actually close the gap**: when `active + need − sheddable` is still over the limit nothing is shed, because the bag holds the very entry this request will restore from (a test caught the first cut evicting the whole bag and *then* deferring). What does not fit **waits, never rejects** — rows finish and free their KV, so deferral always makes progress. Fails open.

Stats: `lazy_restores`, `lazy_restore_misses`, `projected_defers`, `projected_relief_passes`.

**Upstream:** fork-owned (rides the #34-series branch).

**Verification:**
- **Red then green.** 9 tests in `tests/test_fork_invariants.py`, all red with `vllm_mlx/` at `eb91d2e`: `peek` equals `fetch`'s position yet builds/counts nothing and LRU-touches; a lazy `add_request` pins no memory until admission; **a lazy restore is byte-identical to an eager one** (layer-by-layer `mx.array_equal`), and eager stays the default; eviction during the wait → miss; projection inert unless armed; **the 09-17 signature** (mocked allocator) makes room with one entry shed and admits; what cannot fit waits with the cache intact and is never rejected; shedding stops at the RAM floor; and through the real `_schedule_waiting` a deferred request is *not* materialised while an admitted one is.
- **Full suite:** 3722 passed / 31 skipped / 30 deselected (#105 baseline 3713 + 9). `ruff` clean; `scripts/fork/black_changed_lines.py origin/main` clean.
- **Real server, real models** (`scripts/fork/e2e_lazy_restore.py`: two `cli serve --continuous-batching` sessions, multi-turn conversation twice + two concurrent bursts, T=0): `Qwen3-0.6B-8bit` locally and **hybrid `Qwen3.5-4B-4bit` on the Studio** (prod venv, patched source via `PYTHONPATH`, spare port, no live route touched) — lazy output **byte-identical to the eager server's** on both passes and both bursts, 11–13 lazy restores, 0 lazy misses, no recovery, no traceback / stream-thread error.
- **Observation, not caused by this patch:** on the hybrid model turn 3 of the all-restores pass differs from the first pass ~20 tokens in — *identically on the unpatched eager server*. The first pass restored at 1090/1163 and prefilled 73 tokens, the second at 1162/1163 and prefilled 1: same maths, different chunk boundaries through the GDN recurrence, ~1e-6 logit drift, one argmax tie flipped on a 4-bit 4B. Same class the speed-lever ledger records for kernel changes. The harness reports it as a NOTE; the property this patch must keep is lazy ≡ eager. Worth one dedicated run of the fork's standard warm-vs-cold recipe on the 27B before anyone leans on "byte-identical" for multi-turn chains.
- **Live gate after arming** (config, one reload): under co-batched deep chains `lazy_restores` tracks hits, `projected_defers` > 0 appears instead of `generation_recoveries`, peaks stay under ~58 GB. Arm together with `KV_BUDGET_MB` — see the infra README.

## 107. `patch: lazy-restore-pins-ssd-fallback` — a queued request keeps its entry, or gets it back from SSD

**Files:** `vllm_mlx/batched_system_kv.py` (`_peeked` pins, `_pop_victim_locked`, pin-aware budget/make-room eviction, SSD fallback in `materialize_pending_restore`, stats), `tests/test_fork_invariants.py` (+6), `scripts/fork/e2e_lazy_restore.py` (SSD phase).

**Found by the 2026-09-21 stress test of #106** on the live Qwen3.8-27B-4bit (route idle; Tim's go-ahead): five distinct 60K-token chains seeded to fill the bag (20 GB), then the 09-17 OOM signature — one deep row decoding, a second co-batched, three more queued. **Safety passed:** 0 OOM, 0 recoveries, peak **53.3 GB** (09-17: 63.0–63.6), gate 4 made room 4× (bag 20 → 10 GB at the moment the second deep row arrived). **But 3 of 5 follow-ups re-prefilled 60K tokens cold — 12–19-minute turns.** Two causes are fixed here; the third is config:

1. **A lazy miss never tried the SSD tier (#106's gap).** A follow-up matched its chain at enqueue, waited ~10 min behind the KV budget, lost the RAM entry, and `materialize_pending_restore` went straight to `miss` — although the entry sat on SSD, 0.5–0.9 s away (measured promote of a 60K entry). The eager miss path has always probed SSD. **Fix:** at admission, if a fresh `peek` now reaches less than the position matched at enqueue, `check_ssd` → `promote_ssd` first, then `fetch` once (`lazy_ssd_fallbacks`). No disk probe while the entry is still resident (pinned by a test).
2. **Make-room and budget eviction took the entries queued requests were waiting for.** #106's LRU-touch at `peek` is not protection: an SSD promote for one chain, or gate 4 shedding two entries, pushed out the LRU — which a queued request had matched minutes earlier. **Fix:** `peek(request_id=…)` records a pin (`_peeked`), released at admission and in `discard_pending` (every abort path). `_pop_victim_locked` picks the LRU entry **nobody is waiting for**; budget enforcement falls back to a pinned one only when nothing else is left (a budget still has to hold) and never offers the entry just inserted (a promote must not evict itself). Gate 4 counts only unpinned bytes as sheddable and spares pins while shedding — a second seat *now* is not worth an 18-minute cold prefill *later*. Two deliberate exceptions: **watermark relief ignores pins** (against a real OOM everything is fair game), and the **solo guard takes pinned entries as a last resort** rather than reject (a false 503 is worse than someone else's cold prefill). `pinned_entries` in stats; must read 0 when nothing waits.
3. **Config, not code — #103's spill-queue cap is smaller than two deep entries.** The batched default `VLLM_MLX_SSD_SYSTEM_KV_MAX_QUEUED_GB=4` admits one 60K-token entry (4.1 GB); when two deep chains finish together the second spill is **dropped** (3 of 6 deep stores in the test: `spill backlog at 3.8 GB (cap 4.0 GB), dropping 60128-token spill`), so that chain never reaches SSD and is gone once evicted — which also defeats fix 1. Set **9** on deep-chain routes (two deep entries). Still safe: relief drops the backlog first (#103) and gate 4 counts it as sheddable (#106).

**Upstream:** fork-owned.

**Verification:**
- **Red then green.** 6 tests, all red with `vllm_mlx/` at `5a3b1aa`: a lazy miss is served from SSD with the position matched at enqueue (`lazy_ssd_fallbacks 1`, 0 lazy misses); no disk probe on a RAM hit; pin set at enqueue, released at admission and on abort; budget eviction prefers the unpinned entry, still holds when everything older is pinned, and never evicts the entry just inserted; make-room spares the pinned LRU, waits rather than take the last pinned entry, while relief still takes it; the solo guard takes a pinned entry instead of rejecting.
- **Full suite:** 3728 passed / 31 skipped / 30 deselected (#106 baseline 3722 + 6). `ruff` + the changed-lines black gate clean.
- **Real server, real models** (`scripts/fork/e2e_lazy_restore.py`, now with a one-slot SSD phase: two conversations diverging from the first token take turns, so every second turn must come back from disk): 7/7 on `Qwen3-0.6B-8bit` locally and on **hybrid `Qwen3.5-4B-4bit` on the Studio** — lazy ≡ eager byte-for-byte incl. the SSD-served turns (`ssd_promotes 2`), no pin left behind at idle, no recovery, no stream/thread error. (First cut of the SSD phase proved nothing: both chats shared the system prompt, so the lone RAM entry always gave a shallow hit and the disk was never touched.)
- **Live gate after deploy + `MAX_QUEUED_GB=9`:** under deep concurrent chains `ssd.spill_drops` stays ~0, `lazy_restore_misses` ~0 with `lazy_ssd_fallbacks` absorbing evictions, `pinned_entries` returns to 0 at idle, and follow-ups show `cached_tokens` ≈ prompt length instead of `None`.

## 108. `patch: spare-spill-pending` — an entry whose spill is still queued is not worth evicting

**Files:** `vllm_mlx/system_kv_ssd.py` (`enqueue_spill(on_done=…)`, completion callback on write / failure / `drop_backlog`), `vllm_mlx/batched_system_kv.py` (`spill_pending` flag, victim ordering, gate-4 sheddable, stats), `tests/test_fork_invariants.py` (+5).

**Found by the 2026-09-21 stress re-run of #107** (live Qwen3.8-27B-4bit, the 09-17 OOM signature, fresh 60K-token chains). After #107 + `MAX_QUEUED_GB=9`, 4 of 5 deep follow-ups came back from cache (46 / 49 / 84 / 428 s; phase 2 took 463 s instead of 1,150 s, 0 spill drops, 0 OOM). **The fifth re-prefilled 60K tokens cold (452 s):** its chain had finished ~10 s earlier; while two deep rows ramped, the #101 dynamic budget shrank and evicted that chain's RAM entry — **with its spill still in the write queue** (the #103 busy-write waits 30 s). For ~30 s the chain was in neither RAM nor the SSD index. And the eviction had freed **nothing**: the write queue holds the very same arrays as the entry, so dropping the entry only dropped the *index* to them. An agent's next turn arriving seconds after the previous one is the common case, not an edge.

**Fix.** `_spill` marks the entry `spill_pending` and passes `enqueue_spill` an `on_done` callback that clears it; the SSD store calls it exactly once when the spill leaves the queue for good — written, failed, or dropped by `drop_backlog` (queued items *and* the one the writer holds) — and never when `enqueue_spill` returns False. `_pop_victim_locked` now orders victims:

1. the LRU entry that is neither pinned by a queued request (#107) nor spill-pending;
2. *(budget only)* a pinned entry — it at least frees memory;
3. *(budget only)* a spill-pending entry, last — it frees nothing until its write lands.

Gate 4 (#106) stops counting spill-pending bytes as sheddable, so it waits instead of shedding entries that would give nothing back. **Watermark relief is unchanged in effect:** it drops the backlog first (#103), which clears the flags, and then takes whatever it needs. The queue item grew an eighth field, so the two `item[-1]` byte lookups from #103 became `item[6]`. `spill_pending_entries` in stats. SimpleEngine's and upstream's callers pass no callback and behave as before.

**Upstream:** fork-owned.

**Verification:**
- **Red then green.** 5 tests, all red with `vllm_mlx/` at `c9b5044`: the flag follows the queue through a landed write *and* a `drop_backlog`; a spill the cap refuses is not marked; **the 09-21 race** — slot-capped bag, the queued LRU entry survives, the landed one goes, and the follow-up's `peek` still hits; with everything spoken for a pinned entry goes before a spill-pending one; gate 4 waits rather than shed spill-pending entries while `_drop_lru_entry` (relief) still takes them.
- **Full suite:** 3733 passed / 31 skipped / 30 deselected (#107 baseline 3728 + 5). `ruff` + the changed-lines black gate clean.
- **Real server, real models** (`scripts/fork/e2e_lazy_restore.py`, incl. the one-slot SSD phase that drives the writer + promote path): 7/7 on `Qwen3-0.6B-8bit` locally and on hybrid `Qwen3.5-4B-4bit` on the Studio; lazy ≡ eager byte-for-byte, `ssd_promotes 2`, no pin left at idle, no traceback.
- **Live gate after deploy:** re-run the stress test — all 5 deep follow-ups should report `cached_tokens` ≈ prompt length; `spill_pending_entries` returns to 0 within ~30 s of the last store.

## 109. `patch: tool-results-stay-separate` — parallel tool results must not collapse into one

**Files:** `vllm_mlx/server.py` (`_normalize_messages` — comment only on the rebased base), `tests/test_normalize_messages.py` (+2), `tests/test_fork_invariants.py` (+1).

**Found by the 2026-09-23 AI stack audit** (verified offline by exec'ing the fork's own function at `3b801c1`, deployed `d7989bd`). `_normalize_messages` merged consecutive same-role string-content messages with no role restriction, and #83's structural carry made the merged dict keep the first message's `tool_call_id` (first-writer-wins). A parallel tool-call turn followed by its two results

```
[user, assistant(tool_calls=[c1, c2]), tool(c1, "AAA"), tool(c2, "BBB")]
  -> tool(c1, "AAA\n\nBBB")   # c2 gone
```

reached the template as one result for two calls — the Qwen template rendered a single `<tool_response>`. opencode issues parallel calls constantly (default route Qwen3.8-27B-8bit), so every such history re-sent was corrupted.

**Fix = upstream #774's role allowlist** (`93b0b71`, taken in the 2026-09-23 rebase): `role in ("system", "user", "assistant")`, so tool results (and any unknown role) never merge. Chat templates render consecutive tool messages natively (Qwen groups them into one user turn, one `<tool_response>` each). **#774's companion guard — `not prev.get("tool_calls") and not msg.get("tool_calls")` — is NOT taken** (dropped while replaying #83): it would undo #83's assistant text-turn + tool-call-turn merge into the OpenAI combined shape, leaving two consecutive assistant turns that alternating-role templates reject. Upstream's `test_assistant_tool_calls_are_not_merged_into_text` asserts the opposite of #83 and was dropped with it; its `test_consecutive_tool_results_preserve_call_ids_and_contents` is kept.

**What this patch adds on the rebased base:** a comment at the condition naming the partial adoption; tests for unknown roles and for a text turn + two-call turn merging with both calls while the two results stay separate; and `test_83_109_normalize_merges_assistant_pairs_never_tool_results` in `tests/test_fork_invariants.py`, which goes red if a rebase takes #774's condition wholesale (the #83 half) or loses the allowlist (the #109 half). Pre-rebase, the same change was written as a one-line fork fix (branch `patch/tool-results-stay-separate`, `96d9cb2`) and mutation-checked: all 4 new tests red with the allowlist removed.

**Upstream:** allowlist = upstream #774; the #83 carve-out is fork-owned.

## 110. `patch: tool-call-stream-once` — every streaming parser emits each tool call exactly once

**Files:** `vllm_mlx/tool_parsers/abstract_tool_parser.py` (`ToolParser._stream_new_tool_calls`), the streaming emit block of `glm47`, `gemma4`, `nemotron`, `harmony`, `auto`, `kimi`, `minimax`, `deepseek`, `deepseek_v4`, `functionary`, `granite`, `xlam`; `gemma4._extract_canonical` (every block); `minimax._has_tool_end` (counts closings); `tests/test_tool_parser_stream_call_identity.py` (new, 32), `tests/test_fork_invariants.py` (+1).

**Found by the 2026-09-23 AI stack audit** while reviewing upstream #774, whose `qwen_tool_parser` fix ("emit only newly completed calls on the final delta") was the only one of its kind. Every other streaming parser re-parses the whole accumulated text whenever a call block closes and returns **all** `result.tool_calls` as `index: i` with freshly generated ids. When a second call closes, the first is sent again at index 0. OpenAI-style clients (opencode, the SDKs) accumulate `tool_calls` deltas **by index**, so the second copy's `arguments` get appended to the first call's: `{"path": "a"}{"path": "a"}` → invalid JSON, or one call too many. Measured per parser, feeding two calls in their native shape plus trailing deltas (the #774 test shape):

| Parser | Routed on | Before | Cause |
|---|---|---|---|
| glm47, nemotron, auto, kimi, deepseek, functionary | GLM-4.7-Flash / GLM-4.6V; Nemotron-Cascade-2 / Super; EuroLLM, Phi-4 ×2 | indexes `[0, 0, 1]` | re-emit all on each close |
| gemma4 | both gemma-4 routes | `[0, 0]`, **call b lost** | `_extract_canonical` read only the first `<\|tool_call>` block — the Gemma 4 template renders every parallel call as its own block, so the **non-streaming** path dropped all parallel calls after the first too |
| minimax | — | `[0]`, **call b lost** | `</minimax:tool_call> in current and not in previous` only fires for the first block, and the server's end-of-stream fallback skips once any call was streamed |
| deepseek_v4 | — | `[0, 1, 0, 1]` | `finalize_streaming` re-parsed when any text followed the closed block |
| harmony | gpt-oss-20b | ok, but **drops a repeated identical call** | dedupe by `(name, arguments)` — reading the same file twice is two invocations |
| granite, xlam | — | ok (single array) | made consistent anyway: a later `]` in the text re-triggered them |

**Fix.** One base-class helper, `_stream_new_tool_calls(tool_calls)`: emits `tool_calls[current_tool_id + 1:]` at `index = position`, advances `current_tool_id`, returns None when nothing is new — upstream #774's qwen logic, lifted so every parser shares it (qwen itself is left as upstream wrote it). Counting by position also retires harmony's signature dedupe. Streaming parsers are built per request (#644), and `reset()` already zeroes `current_tool_id`.

**Server paths checked:** only the OpenAI chat stream emits tool calls from the streaming parser; it passes each delta's calls through and #92/#94 coerce each call independently — nothing relied on re-seeing earlier calls. The Anthropic and Responses paths build tool calls from one full parse at the end and use the streaming parser only to hold back text (the #690 `drop_post_call_text` flag latches on the first call, unchanged). #89's grammar-stop handling works on text, not tool deltas.

**Known limit at #110 — closed by #111:** these parsers fired on the end marker appearing in *one* delta; a close split across deltas on a call after the first was lost.

**Upstream:** the qwen half is upstream #774; the helper and the other twelve parsers are fork-owned — a candidate PR.

**Verification:**
- **Red then green.** 14 of the 32 new tests fail against `c122916`'s parsers (the 9 re-emitting/losing parsers, gemma4 reset, harmony identical calls, gemma4 non-streaming blocks, minimax second block, deepseek_v4 finalize); all pass with the fix. The server-level SSE test (real `stream_chat_completion`, glm47/gemma4/nemotron/auto) goes red with glm47 reverted.
- Full suite 3984 passed; on the Studio (prod venv, rsync'd source) 3977 passed + the 6 known environmental failures (5× `test_mcp_security` no `npx`, `test_106_a` mlx-lm pin fixture — identical on `c122916`).
- **Real server, real model, before/after** (Studio, spare port 8768, `Qwen3-0.6B-8bit` with `--tool-call-parser auto` — its `<tool_call>{json}</tool_call>` output is the `auto` routes' format; T=0 prompt asking for two parallel `read` calls, streamed, accumulated by index as an OpenAI client does): **deployed `c122916`** → deltas `(0, a) (0, a) (1, b)` → call 0 accumulates to name `readread`, arguments `{"path": "a.txt"}{"path": "a.txt"}` (**invalid JSON**); **with #110** → `(0, a) (1, b)` → two valid calls, no traceback.

## 111. `patch: split-close-marker` — a closing marker split across deltas still completes the call

**Files:** `vllm_mlx/tool_parsers/abstract_tool_parser.py` (`ToolParser._marker_completed`), the completion trigger of `glm47`, `gemma4`, `nemotron`, `harmony`, `auto`, `kimi`, `deepseek`, `functionary`, `granite`, `xlam`; `tests/test_tool_parser_stream_call_identity.py` (+81), `tests/test_fork_invariants.py` (+1).

**The gap #110 left open.** Ten streaming parsers decided "a call block just closed" with `END in delta_text`. A marker the tokenizer splits over two deltas (`</tool_` + `call>`) never appears in any single delta, so the parser never fires. When that happens on the *only* call, the server's end-of-stream fallback (`not tool_calls_detected` → parse the whole text) rescues it; when it happens on a *later* call, the first call has already streamed, the fallback is skipped, and **that call is silently lost**. Same shape as #110's minimax bug.

**Fix.** `_marker_completed(previous_text, current_text, markers)`: a marker completed by this delta ends inside it, so it lies within the delta plus `len(marker) - 1` characters before it, and one wholly inside `previous_text` cannot fit there — the same tail-window argument as SimpleEngine's stop-string scan. O(delta) per call, no rescan of the accumulated text. All ten triggers use it (harmony's four terminators included). **Not changed:** `qwen` and `hermes` already count closings in the accumulated text (verified at 1-, 5-char and split-second-close chunking — the Qwen routes were never exposed); `deepseek_v4` and `minimax` (after #110) already compare accumulated text; `mistral`'s `[TOOL_CALLS]` check is a *start* marker in an incremental parser, a single special token on Mistral models.

**Exposure on the routed models:** low — the routed parsers' closing markers are single special tokens there, so they arrive whole. This closes the class rather than a measured incident; it matters for any model or tokenizer that spells a marker in ordinary tokens.

**Verification:**
- **Red then green.** 51 of the new tests fail against `1267e27`'s parsers: every chunk size (1/2/3/5/7) for all ten, the split-second-close case for the six where it applies (auto, functionary, gemma4, glm47, harmony, nemotron), and the window unit tests; all pass with the fix. The server-level SSE test gained a split-second-close variant through the real `stream_chat_completion` (glm47/gemma4/nemotron/auto).
- Full suite 4065 passed; on the Studio (prod venv, rsync'd source) 4059 passed + the 6 known environmental failures.
- **Real server, no regression on whole markers** (Studio, spare port, `Qwen3-0.6B-8bit`, `--tool-call-parser auto`, two parallel `read` calls): streamed deltas `(0, a) (1, b)`, non-streaming the same two calls, no traceback. A live split-marker repro is not possible on these models — their closing markers are single special tokens — so the split cases are covered by the unit and server-loop tests.

## 112. `patch: harmony-stream-channels` — streamed gpt-oss answers and tool calls reach the client

**Files:** `vllm_mlx/reasoning/harmony_parser.py` (`_channel_state`, streaming rewritten, `CONSUMES_RAW_STREAM`), `vllm_mlx/tool_parsers/harmony_tool_parser.py` (`CONSUMES_RAW_STREAM`), `vllm_mlx/server.py` (OpenAI and Anthropic streaming loops: raw-stream routing), `tests/test_harmony_stream_tool_calls.py` (new, 10), `tests/test_fork_invariants.py` (+1).

**Found by the 2026-09-23 package-bump A/B** (identical on every build back to `d7989bd`, so long-standing). On the live `gpt-oss-20b-MXFP4-Q4` route (`--reasoning-parser harmony --tool-call-parser harmony`), **every streamed response lost its answer**; non-streaming was fine. Measured on the real model, spare port, unpatched vs patched:

| Endpoint (streaming) | Plain question — content | Tool request |
|---|---|---|
| OpenAI `/v1/chat/completions` | `""` → `"Paris"` | no `tool_calls`, args leaked into `reasoning`, `finish: stop` → `read({"path": "a.txt"})`, `finish: tool_calls` |
| Anthropic `/v1/messages` | nothing at all → text + thinking | nothing at all → thinking + `tool_use: read` |
| Responses `/v1/responses` | `""` → `"Paris"` | already worked (end-of-stream parse) |

**Three causes, one root.** Captured raw deltas from gpt-oss-20b (BatchedEngine, T=0): `'<|channel|>' 'analysis' '<|message|>' 'We' … '<|end|>' '<|start|>' 'assistant' '<|channel|>' 'comment' 'ary' ' to' '=' 'functions' '.read' ' ' '<|constrain|>' 'json' '<|message|>' '{"' 'path' … ''` — control tokens are their own deltas, the channel name is split across tokens, and `<|call|>` (the stop token) never appears.
1. The harmony **reasoning parser** switched channel only when `<|channel|>` and the name shared a delta — never true — so it stayed on `analysis` and routed the final answer and the tool-call arguments to `reasoning`.
2. The **OpenAI loop** fed the tool parser the reasoning parser's content — final-channel text with the markers stripped — while `HarmonyToolParser` needs the raw `<|channel|>commentary to=functions.x … <|message|>{args}`. It also dropped control-token deltas before the tool parser (the reasoning parser returns None for them).
3. The **Anthropic loop** ran `SPECIAL_TOKENS_PATTERN` over the delta *before* the reasoning parser, deleting every harmony control token: the parser never saw a channel, so nothing streamed.

**Fix.** The reasoning parser derives `(channel, inside message)` from the accumulated text via `_channel_state`, recomputed only on control-token deltas (the only thing that can change it; plain deltas stay O(1)). Both harmony parsers declare `CONSUMES_RAW_STREAM`: the OpenAI and Anthropic loops then hand them the raw delta (control-token deltas included) and let the tool parser produce the content — it already splits channels itself (final → content, commentary → tool calls, analysis → nothing, the reasoning parser having returned it as reasoning). The completed call is emitted by the existing end-of-stream fallback, which parses the raw accumulation. Scoped to parsers that declare the flag; every other route's loop is unchanged.

**Upstream:** the harmony parsers and all three loops are upstream-owned; the bug exists there too — a candidate PR.

**Verification:**
- **Red then green.** 10 new tests replaying the captured deltas through the real `stream_chat_completion`, `_stream_anthropic_messages` and `_stream_responses_request` with the real harmony parsers: all 10 fail on `ce13c35`, all pass with the fix. Fork invariant pins both flags and the split-channel replay.
- Full suite 4079 passed.
- **Real server, real gpt-oss-20b** (Studio, spare port, rsync'd source, unpatched vs patched): the table above; non-streaming responses byte-identical before/after; 0 tracebacks.

## 113. `patch: qwen4-exp-mlx-vlm-07-cache` — REAP-288 runs on mlx-vlm 0.7.x

**Files:** `vllm_mlx/vendored/qwen4_exp/vendor/mlx_vlm/models/qwen4_exp/cache.py` (`ArraysCache.update_window`, `ArraysCache.update_recurrent`), `tests/test_qwen4_exp_vendored.py` (+3), `tests/test_fork_invariants.py` (+1).

**Found by the 2026-09-23 package bump**, which had to roll mlx-vlm 0.7.2 back to 0.6.17: on 0.7.2 every REAP-288 (`qwen4_exp`, #97) batch failed with `AttributeError: 'ArraysCache' object has no attribute 'update_window'` → 503, while every other route (5 vision families 10/10, Qwen3.8 text T=0 byte-identical) was clean.

**Cause.** The vendored `qwen4_exp` builds its caches from its **own** `cache.py` (vendored from an older mlx-vlm build) but runs the **installed** mlx-vlm's `qwen3_5` GatedDeltaNet layers. From mlx-vlm 0.7.0 those layers no longer write `cache[0]` (conv window) / `cache[1]` (recurrent state) themselves: the conv window goes through `cache.update_window(0, conv_input, k-1, lengths=cache.lengths)` and the state through `gated_delta_update(..., cache=cache)` → `cache.update_recurrent(1, S, fn)`. mlx-vlm's own `ArraysCache` grew those methods (plus speculative-history recording); the vendored one had neither. Other routes were unaffected because they use the installed mlx-vlm's own cache.

**Fix.** The two methods on the vendored `ArraysCache`, with mlx-vlm 0.7.2's semantics for the non-speculative case (the fork never records speculative history): `update_window` stores the trailing `width` rows of the source, or the per-row `lengths` gather; `update_recurrent` runs `fn(cache[i], None)` and stores the returned state. On 0.6.x nothing calls them. Everything else the 0.7.x layers touch (`lengths`, `left_padding`, `advance`, `make_mask`, private `_qwen3_5_*` metadata attributes) the vendored class already supports.

**Verification:**
- **Cross-version bit-identity.** A tiny installed-mlx-vlm `Qwen3_5GatedDeltaNet` driven with the vendored cache (prefill B=2, two decode steps, and the per-row `lengths` window path) gives bit-identical outputs, conv window and recurrent state on mlx-vlm 0.6.17 and 0.7.2 (max diff 0). The unfixed cache on 0.7.2 reproduces the production error exactly.
- **Red then green.** 3 new tests (window equivalence to the 0.6.x inline code incl. the `lengths` gather, recurrent update, and the installed GDN running on the vendored cache): pass on 0.6.17 and 0.7.2, all 3 fail on 0.7.2 with the unfixed cache. Full suite: 4084 passed on both mlx-vlm 0.6.17 and 0.7.2.

---

## 114. `patch: thinking-off-budget` — a thinking budget no longer arms on thinking-off requests

**Files:** `vllm_mlx/server.py` (`_prepare_chat_completion_invocation`), `tests/test_thinking_off_budget.py` (new, 5), `tests/test_fork_invariants.py` (+1).

**Found by the 2026-09-25 upstream PR triage** (upstream #810 maps `reasoning_effort="none"` onto `enable_thinking=False`; we already did that in #76, but the triage showed where it stopped short).

**Cause.** Thinking can be switched off in the chat-template kwargs alone: `reasoning_effort="none"` (#76), an explicit `chat_template_kwargs:{enable_thinking:false}`, or a `--default-chat-template-kwargs` server default. The budget gate read only the top-level `chat_kwargs["enable_thinking"]` (default True), so on a route with `--default-thinking-token-budget` (the Qwen3.8-27B routes: 6144) it built `ThinkingAwareLogitsProcessor(prompt_has_think_tag=True)`. That processor starts in THINKING for a prompt the template rendered with no `<think>`, and once the budget runs out it forces `</think>` into the answer. Also, the #76 `"none"` check was case-sensitive, so `"None"` neither disabled thinking nor forwarded an effort.

**Fix.** The gate uses the existing `_thinking_disabled(request, chat_kwargs)` helper, which the streaming parsers already use, and `"none"` is matched case- and whitespace-insensitively.

**Verification:**
- **Real server A/B** on Qwen3-0.6B-8bit (`cli serve --continuous-batching --text-only --reasoning-parser qwen3 --default-thinking-token-budget 8`, spare port, T=0, `reasoning_effort:"none"`, "list the planets"). Without the fix the content derails into garbage once `</think>` is forced ("Human: What is the difference between a planet and a dwarf planet? A. …"). With the fix it is the correct 8-line list.
- **Red then green:** 4 of the 5 new tests fail on the unfixed server. The thinking-on control passes on both.

**Exposure.** Latent and narrow on prod. It needs a thinking-off request on a budgeted route, and an answer longer than the budget.

**Upstreaming:** candidate. It is the missing half of #810.

---

## 115. `patch: mllm-expanded-prompt-tokens` — MLLM usage counts the vision tokens (port of upstream #796)

**Files:** `vllm_mlx/mllm_batch_generator.py` (`MLLMBatchResponse.prompt_tokens`, `next()` → `_stamp_prompt_tokens`), `vllm_mlx/mllm_scheduler.py` (`_process_batch_responses`), `tests/test_mllm_prompt_tokens_usage.py` (new, 3), `tests/test_fork_invariants.py` (+1).

**Cause.** `MLLMScheduler.add_request` sets `num_prompt_tokens` from `tokenizer.encode(prompt)`. That is the text-only template, with one placeholder per image. Nothing corrected it afterwards, so every image request on the vision routes (GLM-4.6V, Qwen3-VL-30B, REAP-288) under-reported `usage.prompt_tokens`/`total_tokens` and `/v1/status` totals by the image's vision-token count, often thousands. This is reporting only: generation and the prompt ceiling were unaffected.

**Fix.** A hand-port of upstream #796 (open PR, riiji), reshaped for the fork. Upstream stamps `prompt_tokens` at each `MLLMBatchResponse(...)` site in `_next`/`_generation_step`/`_mtp_next`, and the fork has 11 such sites. Instead, the public `next()` stamps every response once from its row's processor-expanded `input_ids` (which are never trimmed; only local copies are sliced for chunked prefill), looking in the batch from before and after the step because rows join and leave during a step. So every `_next` replacement (MTP, chunked prefill) is covered by one hook. The scheduler corrects `num_prompt_tokens` and the schedule-time `total_prompt_tokens` accrual by the difference, once. Upstream's `add_request` debug-log hunk and MTP hunks were not taken.

**Verification:**
- **Real server A/B** with Qwen2-VL-2B-4bit (`cli serve --continuous-batching`, spare port, 448×448 image): image-request `prompt_tokens` went from 31 to 286 (256 vision tokens replacing one placeholder), the same streaming and non-streaming. The text-only request stayed at 29. The `/v1/status` total came to 630 = 2×286 + 2×29.
- **Red then green:** the correction test fails on the unfixed scheduler. The stamping test covers rows that join and leave, and unknown uids.

**Upstreaming:** upstream merged #796 (as #761) in `d4f90f43`. **Rejected at the 2026-10-21 rebase, fork hook kept**: upstream stamps 4 of the 12 response sites, this hook stamps all of them and also carries #119's `cached_tokens`. Its tests are kept, adapted to the hook.

---

## 116. `patch: anthropic-image-blocks` — `/v1/messages` converts image blocks instead of dropping them (upstream #776)

> **RETIRED on the 2026-10-04 rebase** — upstream #776 merged; the cherry-pick collapsed.

**Files:** `vllm_mlx/api/anthropic_adapter.py` (`_convert_message`), `vllm_mlx/server.py` (`create_anthropic_message`: adapter `ValueError` → 400), `tests/test_anthropic_adapter_images.py` (new, from the PR), `tests/test_server.py` (+`TestAnthropicImageClientErrors`, from the PR), `tests/test_media_not_supported.py` (+2), `tests/test_fork_invariants.py` (+1).

**Cause.** `_convert_message` handled `text`, `tool_use` and `tool_result` with no `image` branch, so an Anthropic image block parsed cleanly and was then thrown away. `/v1/messages` (what Claude Code uses, via the LiteLLM passthrough) returned 200 with a confident answer about an image the model never saw. On vision routes the image never arrived. On text routes the fork's vision-series 400 guard (`MediaNotSupported`) never fired, because by the time it ran there was no media left to see.

**Fix.** Cherry-pick of open upstream PR #776 (Azam Mirza, head `e2992eb`, both commits). Image blocks become OpenAI `image_url` parts: `base64` as a data URI with its declared `media_type`, `url` passed through, text/image order kept. Empty or unknown sources raise, and the route turns that into a 400 before acquiring an engine. The text-only path still produces a plain string. **Conflict resolution:** the PR predates upstream #646's skip of empty text blocks; #646's skip is kept on both the text list and the new ordered parts list.

**Fork semantics.** On a **text route** an image on `/v1/messages` now gets the same `400 media_not_supported` as chat completions instead of a silent 200. That is a deliberate product call (Tim, 2026-09-25): an honest error beats an answer about an unseen image, even though it ends a Claude Code turn. On a **vision route** the image reaches the model.

**Not covered:** images nested inside `tool_result.content` (e.g. Claude Code reading an image file) still go through text-only extraction and are dropped, as before. The PR leaves this as an explicit follow-up.

**Upstreaming:** it is upstream's PR. When #776 merges, take upstream's version at the rebase and keep the #646 resolution if it is still needed.

## 117. `patch: ssd-beats-weak-ram-partial` — an exact SSD snapshot no longer loses to a checkpoint-snapped RAM partial

**Files:** `vllm_mlx/batched_system_kv.py` (`_best_match_locked`, `check_ssd` `usable`, `_ssd_usable`, `ssd_beats_ram`, `add_divergence_cut`, `fetch`/`peek`, `fetch_for_request`, `promote_ssd_pending`, `insert_segmented`, stats), `tests/test_fork_invariants.py` (+9).

**Found 2026-09-25** in the HA voice benchmark (`Qwen3.6-35B-A3B-4bit`): ~4.5% of requests logged `restore at 2048/5772 tokens (lcp=3719, divergent), prefilling 3724` — ~3.7K tokens re-prefilled (3–5 s, the slow p95 voice turns) while the exact snapshot sat on SSD, 34 ms away. The HA agents share tool schemas + Assist context (~3.7K) and then split by language *inside one system message*; with 4 slots the continuation entries push the other language's base out of RAM.

**Cause (three parts).**
1. `fetch_for_request` consulted the SSD only on a total RAM **miss**; any RAM entry sharing ≥ `PARTIAL_MIN` (256) tokens won, however little it restored. On a hybrid model that partial snaps *down* to a checkpoint (LCP 3719 → 2048).
2. `fetch`/`peek` picked the donor by raw LCP, not by the position it would actually restore at, so a long LCP with a poor ladder beat a shorter one restoring deeper.
3. The 3.7K shared-prefix boundary was never a checkpoint: #88 cuts at template *turn markers*, and tools → system prompt is inside one message.

**Fix.**
1. **Arbitrate before committing.** `check_ssd` now returns `usable` (where a restore from that entry lands: the whole chain, or the checkpoint ladder read from `meta.json` — no blob I/O, still event-loop safe). `ssd_beats_ram` compares it with the RAM restore position (`peek(touch=False)`); if the SSD is ahead by more than `VLLM_MLX_SYSTEM_KV_SSD_PREFER_GAIN` (default **512** tokens, `0` = old behaviour) the request goes the SSD route: eager → `ssd_pending`; lazy (#106) → `system_kv_pending` priced at the SSD length, with #107's admission-time promote doing the load (so the copy is still built behind every gate). Logged as `ssd preferred: ram_pos=… ssd_len=… -> ssd`; counter `ssd_preferred`. A promote that fails still takes the RAM partial it displaced (`_ssd_over_ram`) instead of prefilling cold. `fetch` still sees every RAM entry after a promote, so the SSD pick can only add options. A resident exact entry never probes the disk.
2. **Rank donors by restore position, then LCP** (`_best_match_locked`, shared by `fetch` and `peek`).
3. **Cut at the divergence.** A divergent restore records where the chains parted (`_divergence`, only when ≥ `PARTIAL_MIN` past the restore point); `insert_segmented` adds it as a boundary (and flags it preferred-survivor for ladder thinning), so the new entry has a checkpoint at the shared boundary and the next request of *either* kind restores there. Counter `divergence_cuts`. This helps with no SSD involved.

**Not done (left as config levers).** Handoff item 3 (pin base prefixes / `SLOTS=6`): not built; try `VLLM_MLX_SYSTEM_KV_SLOTS=6` first (`RAM_MB` is shared across slots — check `_enforce_budgets_locked`). Rollback of this patch's behaviour without a redeploy: `VLLM_MLX_SYSTEM_KV_SSD_PREFER_GAIN=0` (arbitration off; the ranking and divergence cut stay).

**Upstream:** fork-owned (batched system-KV is a fork module).

**Verification.**
- 9 new tests: SSD exact snapshot beats a 448-restore RAM partial (eager → promote → `cached_tokens == len(B)`, >95% of the prompt); `GAIN=0` and a too-high threshold keep the RAM hit; a resident exact entry never calls `check_ssd`; lazy route defers the promote to admission (nothing loaded at enqueue, `lazy_ssd_fallbacks 1`); failed promote falls back to the RAM partial; donor ranking by restore position (900 vs 448); divergence cut lands exactly on the shared boundary through `insert_segmented`; no cut next to the restore point.
- Full suite: 4126 passed / 31 skipped / 30 deselected.
- **Real server, real hybrid model** (`scripts/fork/e2e_ssd_prefer.py`, `Qwen3.5-4B-4bit`, one-slot route, Studio prod venv): 6/6. Chain B's follow-up is served from the SSD snapshot, **3152/3186 tokens cached** (`ssd preferred: ram_pos=2315 ssd_len=3152 -> ssd`), against 2315 with `SSD_PREFER_GAIN=0`; chain A's cold prefill cut at the divergence (`divergence_cuts 2`) and, with A as RAM donor, chain C restores at exactly the shared 2315 tokens instead of the 2304 interval floor. (Chain C's donor in the arbitration run is B's chain, stored cold before any divergence was seen, so it restores at 2048 and learns a cut from that restore.)
- **Live A/B on the HA route** (deployed 2026-09-25 ~17:00 local, `f0672a3`; `native_eval.py --model Qwen3.6-35B-A3B-4bit --context current --prompt native --temp 0.2 --repeat 2`, 160 rows, fresh process each, route idle otherwise): old `df0af7e` **143/160, p50 1401, p95 4467 ms, 20 turns > 3.5 s, checkpoint-only restores 23/322 (7.1%)**; new (two runs) **141 and 142/160, p50 1351/1405, p95 3652/3595 ms, 9 and 10 turns > 3.5 s, checkpoint-only 2/310 and 4/624 (~0.6%, all in the first seconds after respawn)**. Accuracy unchanged within noise (the single long-lived-process baseline of 147 was an outlier vs 143 on a fresh process); zero tracebacks. **`ssd_preferred` stayed 0 live**: the benchmark's two agents keep both base prompts resident in 4 slots, so the gain here comes from the donor ranking and the divergence cut; the SSD pick is proven by the e2e above, and it is the path for real traffic that overflows the slots.
- **Watch:** production `restore at 2048|4096/…` share over a day of real HA use (baseline 4.5% on 2026-09-25) and `ssd_preferred` / `divergence_cuts` in `/v1/status`.

---

## 118. `patch: harmony-latch-and-final-eos` — gpt-oss reasoning stays out of `content`; non-stream answers stop vanishing

**Files:** `vllm_mlx/reasoning/harmony_parser.py`, `vllm_mlx/reasoning/gpt_oss_parser.py`, `tests/test_fork_invariants.py`

**Found 2026-10-05** by the post-deploy live sweep of the 2026-10-04 rebase, then A/B'd old (`b35a7b0`) vs new (`493513c`) on spare ports with the routes' exact flags. Two bugs, **both pre-existing** (the old tree behaves identically), on `gpt-oss-20b-MXFP4-Q4`:

1. **Streaming, thinking off: the analysis channel streamed into `content`** (`"analysisWe need to answer… assistantfinalRed"`). Upstream #610's thinking-off latch (adopted when #27 retired) engages the parser only when `_explicit_reasoning_markers_present` sees the parser's `start_token`/`end_token`; the two channel-format parsers define neither, so the latch never fired. Fix: `start_token = "<|channel|>"` on both. Any channel header means harmony structure follows, and gpt-oss reasons in the analysis channel whatever `enable_thinking` says.
2. **Non-stream: `content=None` whenever the harmony parser ran** (thinking on: `content=''`, reasoning only). `_FINAL_PATTERN` required a closing `<|return|>`, but the engines stop *on* that token (it is the EOS) and never include it in the text. The final (and analysis) channel now also closes at `<|end|>` / end of text, matching the `gpt_oss` parser. Without this, part 1 made thinking-off non-stream worse (the latched parse found no final channel and #27's safety net folded the analysis back in).

**Verified:** 6 new invariant tests (both parsers × stream latch; both parsers × final channel with `<|return|>` / stripped / `<|end|>`), reproducing the live strings first. Suite 4419 passed. Real `cli serve` with the route's flags on a spare port: non-stream thinking off `'42'` and on `'42'` + reasoning (old: `''`), streaming both modes clean, tool calls / JSON schema / caching unchanged, Anthropic `/v1/messages` gives a `thinking` block + `text: 'Hello'`.

**Not fixed (recorded):** a reply cut off by `max_tokens` inside GLM-4.7's implicit `<think>` comes back as `content` on the non-stream paths (streaming is right) — identical on the old tree; the Anthropic adapter ignores `thinking: {type: disabled}` / `budget_tokens` (never mapped); vision routes report `usage.prompt_tokens_details.cached_tokens = 0` although the MLLM prefix cache hits (status `tokens_saved` grows, turn 2 0.5 s vs 6.2 s) — #82 never covered the MLLM path.

---

## 119. `patch: mllm-cached-tokens` — vision routes report `usage.prompt_tokens_details.cached_tokens`

**Files:** `vllm_mlx/mllm_batch_generator.py`, `vllm_mlx/mllm_scheduler.py`, `tests/test_mllm_prompt_tokens_usage.py`, `tests/test_mllm_continuous_batching.py`

**Found 2026-10-05** by the post-rebase live sweep: on both vision routes (`GLM-4.6V-Flash`, `Qwen3-VL-30B`) the MLLM prefix cache hit on text follow-ups (status `hits` 3, `tokens_saved` ~11-12K, turn 2 0.5 s vs 6.2 s) but every response said `cached_tokens: 0`. Identical on the pre-rebase tree: #82 wired `cached_tokens` through the LLM scheduler only; the MLLM generator computed `cached_count` and dropped it.

**Fix:** `MLLMBatchRequest.cached_tokens` is set at all five prefix-hit sites (exact replay with stored logits, LCP hit, exact one-token rewind in `_process_prompts`; hit/exact/miss in the chunked-prefill path), stamped onto `MLLMBatchResponse` in #115's `next()` choke point, copied into `MLLMRequest` and `RequestOutput` by the scheduler (and into `/v1/status` running rows). The engine already forwarded the field.

**Verified:** 3 new tests + assertions on the real exact-replay (`(0, 4)`) and chunked partial-hit (`3`) paths.

---

## 120. `patch: anthropic-thinking-field` — `/v1/messages` honours `thinking`

**Files:** `vllm_mlx/api/anthropic_models.py`, `vllm_mlx/api/anthropic_adapter.py`, `vllm_mlx/server.py` (`_clamp_anthropic_thinking_budget`), `tests/test_anthropic_thinking.py`

**Found 2026-10-05** by the post-rebase live sweep: on thinking routes, `thinking: {"type": "disabled"}` changed nothing (same 271-token thinking block as with no field). `AnthropicRequest` never declared `thinking`, so pydantic dropped it; identical before and after the rebase.

**Fix:** `disabled` → `enable_thinking=False`; `enabled` → `enable_thinking=True` with `budget_tokens` as `thinking_token_budget`; `adaptive`/unknown/absent → route default. On the OpenAI path a request budget overrides the route's `--default-thinking-token-budget`; on `/v1/messages` it may only **tighten** it (`min`), because Claude Code sends budgets far above the 6144/8192 caps the looping-prone routes rely on.

**Second gap, found by the live probe of the first fix:** `_prepare_anthropic_invocation` forwarded neither `enable_thinking` nor built the thinking-budget processor — so even mapped, `disabled` still thought (276 tokens for "Hello", the reasoning merely hidden by the latch), and the routes' `--default-thinking-token-budget` caps (6144/8192 on the Qwen3.8 routes) were **never enforced on `/v1/messages`**. The OpenAI builder's budget block is now `_attach_thinking_budget()`, shared by both builders; the Anthropic stream's reasoning-parser gate (`allowed=not logits_processors`) became `_anthropic_stream_reasoning_allowed()`, which treats the thinking processor as the thinking case and still disables the parser for structured output — the non-stream rule.

**Verified:** 16 tests (mapping table, `_thinking_disabled` resolution, clamp table, invocation: `disabled` reaches engine kwargs and skips the budget, route budget now built on `/v1/messages`, client budget tightens it, stream gate with/without structured output). Live (spare port, GLM-4.7-Flash + Qwen3.5-9B): see the #118–#122 live block below.

---

## 121. `patch: nonstream-implicit-thinking` — a truncated reply inside an implicit `<think>` is reasoning on non-stream paths too

**Files:** `vllm_mlx/server.py` (`_extract_reasoning_and_tool_calls(chat_kwargs=…)`), `vllm_mlx/reasoning/think_parser.py`, `qwen3_parser.py`, `deepseek_r1_parser.py`, `tests/test_nonstream_implicit_thinking.py`

**Found 2026-10-05** (live sweep, A/B-identical on the pre-rebase tree): GLM-4.7-Flash, `max_tokens=64`, non-stream chat and `/v1/messages` returned the chain-of-thought as `content` ("The user wants a one-word greeting…"); streaming put it in reasoning. Upstream's glm4 parser comment already named the gap: the non-stream path had no implicit-mode signal.

**Fix:** both non-stream callers pass `prepared.chat_kwargs`; when thinking is on and `_detect_implicit_thinking` says the template opened `<think>`, the extractor parses with a **request-local** parser in implicit mode (the module parser is shared across concurrent requests). In implicit mode, untagged output is reasoning in the base think parser and in the `qwen3`/`deepseek_r1` overrides, which short-circuited to "pure content" without `</think>`. Explicit mode and closed blocks are unchanged; thinking-off requests never probe.

**Verified:** 8 tests (3 parsers × implicit; explicit unchanged; server extractor with/without implicit template; shared parser untouched; thinking-off never probes). Suite 4442 passed.

---

## 122. `patch: extra-eos-tokens` — `VLLM_MLX_EXTRA_EOS_TOKENS` gives a route its missing turn terminator

**Files:** `vllm_mlx/utils/tokenizer.py` (`extra_eos_token_ids`, `collect_eos_token_ids`), `vllm_mlx/scheduler.py` (`_get_stop_tokens`), `tests/test_extra_eos_tokens.py`

**Found 2026-10-05** (live sweep; 7/14 on the pre-rebase tree too): `Phi-4-mini-reasoning-MLX-4bit` produced `'<think>42<|assistant|><think>\nOkay, let me figure out…'` — it never stopped at end of turn and generated new turns until `max_tokens`. The lmstudio conversion declares only `<|endoftext|>` (199999) as EOS and ships no `generation_config.json`; the turn terminator `<|end|>` (200020) is a stop token nowhere. The reasoning-parser failures on that route were downstream of this.

**Fix:** an explicit, per-route env var — comma-separated token strings or ids, unioned into both stop-token collectors (the batched LLM scheduler and `collect_eos_token_ids`, which feeds the MLLM scheduler and the SimpleEngine text route). Deliberately **not** inferred from the chat template: gpt-oss uses `<|end|>` between harmony channels, so a guessed terminator would cut its replies. Route config: `VLLM_MLX_EXTRA_EOS_TOKENS=<|end|>` on `Phi-4-mini-reasoning-MLX-4bit` only (Phi-4-reasoning-plus declares `<|im_end|>` correctly).

**Verified:** 7 tests (unset, strings + ids, unknown skipped with a warning, blank values, batched scheduler).

---

## 123. `patch: thinking-off-marker-gate` — a split reasoning marker never leaks; the Anthropic latch reads the raw stream

**Files:** `vllm_mlx/server.py` (`_ThinkingOffMarkerGate`, the three thinking-off latch sites), `tests/test_thinking_off_marker_gate.py`, `tests/test_harmony_stream_tool_calls.py`

**Found 2026-10-05** after #122 let Phi-4-mini stop: streaming with thinking off returned `content='<think'`. Upstream #610's latch engages once a marker is *in the text*; a plain-text marker arrives split (`<think` + `>`), and the fragment before the split had already gone out as content. Writing the gate exposed a second, worse gap on `/v1/messages`: its latch read special-token-**stripped** text, so harmony's `<|channel|>` could never fire it — gpt-oss with thinking off streamed its analysis channel as text, and once latched the parser was fed stripped text (`raw_reasoning_stream` was gated on `use_reasoning`, False with thinking off) and emitted **nothing**. Both pre-existing; reachable now that #120 makes `thinking: disabled` real.

**Fix:** one helper used by chat completions, Anthropic and Responses: `observe()` latches on the **raw** delta; `hold()` withholds a trailing fragment that may still become a marker (start or end token) and releases it on the latch (to the parser, never as content), on a false alarm (unchanged), or at end of stream. On the Anthropic path the raw reasoning/tool-stream flags switch on when the latch fires, and special-token-only deltas reach the latch.

**Verified:** 16 tests — gate unit cases (split start/end markers, false alarm, flush at end, thinking on untouched, special-token marker), the split marker end-to-end through all three stream endpoints, and gpt-oss tool call + final answer with thinking off on Anthropic and Responses. Suite 4469 passed.

---

## 124. `patch: thinking-off-no-fold` — with thinking disabled, thoughts never reach the client on non-stream paths either

**Files:** `vllm_mlx/server.py` (`_extract_reasoning_and_tool_calls`), `tests/test_fork_invariants.py`

**Found 2026-10-05** in the live verification of #122/#123 on Phi-4-mini (thinking off, cut off by `max_tokens`): streaming returned empty content, non-stream returned the chain-of-thought **as content**. The cause was the one #27 delta the 2026-10-04 rebase kept — "fold the reasoning back if the parse left no answer". #27 needed it for markerless Qwen output, which upstream #610's latch no longer parses at all, so the fold now only fired for explicit-marker reasoning cut off before an answer — exactly the thoughts the request disabled.

**Fix:** the fold is gone (non-stream now matches streaming: no reasoning field, empty content on truncation — as OpenAI reasoning models report it). And because the `qwen3` parser keeps an opened-but-unclosed `<think>` as content (pinned by upstream's tests, left alone), the thinking-off branch drops text from an unclosed start marker on. This retires #27 completely.

The unclosed-marker rule applies only to parsers with a start **and** end tag: the first cut also matched harmony's closer-less `<|channel|>` (#118) and cut gpt-oss's commentary block, so non-stream tool calls came back as content `'assistant'` — caught by the live sweep, pinned by `test_124_harmony_tool_call_survives_thinking_off` (mutation-checked).

**Verified:** `test_124_thinking_off_never_surfaces_thoughts` (markerless kept, closed block → answer only, unclosed block → empty) replaces `test_27_…`, plus the harmony guard. Suite 4470 passed.

## 125. `patch: lazy-ssd-miss-defers-promote` — a RAM-miss SSD hit is not materialised while the request waits

**Files:** `vllm_mlx/batched_system_kv.py` (`fetch_for_request` miss branch, `lazy_ssd_deferred` counter + stats key, thread-contract docstring/comments), `tests/test_fork_invariants.py` (+2).

**Found by the 2026-10-05 hot-path audit** (fork issue #56). On a `LAZY_RESTORE` route a RAM **miss** with an SSD hit still took the eager `ssd_pending` path: `promote_ssd_pending` (a pre-admission `_schedule_waiting` hook) loaded the blob **and** built the multi-GB restore for a request that was still in the queue. That is exactly the copy #106 was built to defer (a multi-GB restore held by a WAITING request was one of the three causes of the 2026-09-21 OOMs), and the 09-21 stress runs showed every deep hit under load arriving via SSD promote. #117 had already moved the *SSD-beats-RAM-partial* case onto the lazy path; the total-miss case was left behind.

**Fix:** on a lazy route a RAM-miss SSD candidate with a usable restore position is tagged `system_kv_pending`, priced at the candidate's `usable` length (so projected admission counts the restore), and left to `materialize_pending_restore`'s #107 SSD fallback, which promotes and fetches at admission, behind every gate. Eager routes and candidates with `usable == 0` keep `ssd_pending` unchanged. `lazy_ssd_deferred` counts the deferrals.

Folded in (fork issue #57): `BatchedSystemKV`'s thread-contract docstring and three comments still said `fetch`/`check_ssd` run on the event loop. Since upstream's owner-thread change `engine_core` hands `add_request` to the generation worker under BatchedEngine, so the whole lookup runs there, between steps; comments only.

**Upstream:** fork-owned.

**Verification:** `test_125_lazy_ram_miss_ssd_hit_builds_nothing_until_admission` (enqueue builds nothing, the pre-admission promote hook leaves it alone, admission restores at the priced position via one SSD promote) and `test_125_eager_route_keeps_the_ssd_pending_promote`; both red with the fix reverted (mutation-checked).

**Real server** (`scripts/fork/e2e_lazy_restore.py`, `Qwen3.5-4B-4bit` hybrid on the Studio, one-slot SSD phase where every second turn is a RAM miss served from disk): same traffic, `main` took both RAM-miss SSD hits through the early-materialise promote (`lazy_ssd_fallbacks=0`); with #125 both were deferred to admission (`lazy_ssd_deferred=2`, `lazy_ssd_fallbacks=2`), lazy == eager byte-for-byte, no pin left at idle, no traceback. The e2e now gates on `lazy_ssd_deferred > 0`.

## 126. `patch: keep-system-boundary` — a short shared system prompt gets its checkpoint

**Files:** `vllm_mlx/batched_system_kv.py` (`find_message_boundaries` `first_min`, `insert_segmented`), `tests/test_fork_invariants.py` (+2).

**Gap** (fork issue #49; the open follow-up from #108's stress runs): #88's `BOUNDARY_MIN_STEP` (2048) measures the first message boundary from token 0. On a cold prompt that boundary is the end of the system message, so any system prompt shorter than 2048 tokens lost it; only the newest turn start (llama.cpp #24176's always-kept rule) and the uniform 2048 interval survived — both past the shared prefix. A second conversation with the same ~1K system prompt (HA Assist, short agent personas) restored **nothing** on a hybrid model, whose restore must snap down to a checkpoint. The issue pointed at llama.cpp #28302 (thin only at capacity); our `thin_checkpoints` already works that way — the drop was in boundary *selection*, not ladder thinning.

**Fix:** `find_message_boundaries(..., first_min=)` always keeps the first boundary at or past `first_min`, then applies `min_step` from there. `insert_segmented` passes `first_min=PARTIAL_MIN` only for a **cold** prompt (`cached_tokens == 0`), so past a restore a burst of short turns still cannot shred the ladder. Cost: at most one extra recurrent-state checkpoint per cold request, and it is a boundary-flagged preferred survivor under `thin_checkpoints`.

**Upstream:** fork-owned.

**Verification:** `test_126_short_system_prompt_is_checkpointed_and_shared` (cold ~1K system prompt → a segment ends at the system boundary, and a second conversation restores exactly there; without the fix the segment ends are `[1603, 1608]` and nothing is shared) and `test_126_restored_prompt_keeps_the_min_step_rule`; both red with the fix reverted (mutation-checked).

**Real server A/B** (`scripts/fork/e2e_short_system_share.py`, `Qwen3.5-4B-4bit` hybrid on the Studio, 1034-token prompt with a shared system message): `main` → conversations 2 and 3 `cached_tokens 0/1030` (hits 0, misses 3); #126 → `1003/1030` each (hits 2, misses 1). **Correctness of the new restore point:** boundary-restored vs fully cold answers at T=0 (`max_tokens` 96, 5 prompts) — 2 identical, 3 diverge late (char 62–224) between coherent synonyms ("gatekeeper"/"lock"): the argmax-tie drift a different prefill chunking already produces on this 4-bit 4B (`warm == cold` has always been informational in the lazy e2e), never garbage from the first token. Side effect on `e2e_lazy_restore.py`: its first concurrent burst now restores at the system checkpoint instead of prefilling cold, so "burst repeat == first burst" became informational like warm == cold; the gate stays lazy == eager on both bursts (7/7).

## 127. `patch: eval-recurrent-states` — long generations no longer die at the 499000 Metal resource limit

**Files:** `vllm_mlx/recurrent_state_eval.py` (new, fork-owned), `vllm_mlx/scheduler.py` (one hook after `batch_generator.next()`), `tests/test_fork_invariants.py` (+3), `scripts/fork/e2e_recurrent_eval.py`.

**Bug** (fork issue #55; the crash #84's clamp was built for and never armed against): mlx-lm's `GenerationBatch._step` async-evaluates only the sampled tokens/logprobs, never the recurrent cache states the step writes. Each decode step leaves ~one small live Metal buffer per recurrent layer behind, so bytes stay flat but the resource **count** climbs until `[metal::malloc] Resource limit (499000) exceeded` — on Qwen3.8-27B-4bit at **10,561** generated tokens every time (Qwen3.5-4B: 21,638). Upstream mlx-lm #1911 (open) evaluates every cache's `state` per step; a reviewer measured that at −15–25 % decode at 10–27K tokens (forcing the batch KV defeats its in-place slice update), and showed the leak is only in the recurrent states.

**Fix:** after every `BatchGenerator.next()`, `mx.async_eval` the `state` of each `ArraysCache`-family layer (GDN/conv/Mamba; `CacheList` walked recursively) of the generation batch. Attention KV caches are never touched. Pure-attention models select nothing. `VLLM_MLX_EVAL_RECURRENT_STATES=0` turns it off. Supersedes #84 (left in place, still unarmed).

**Upstream:** candidate for mlx-lm #1911 (the reviewer's variant); fork-owned hook meanwhile.

**Verification:**
- **Pure mlx-lm on the Studio** (prod pins, 512-token prompt, hook placed exactly as the scheduler places it): 27B base crashes at 10,561, patched runs **14,000 clean**, decode +0.1–1.1 % at every matched 2K window; 4B base 21,638 → **40,000 clean**, same speed throughout.
- **Tests:** `test_127_only_recurrent_states_are_selected` (real mlx-lm caches: GDN + nested `CacheList` selected, `BatchKVCache`/`BatchRotatingKVCache`/`KVCache` not), `test_127_hook_reaches_the_pinned_generation_batch` (fails if a pin bump renames `_generation_batch`/`prompt_cache` — the hook would otherwise go silently inert), `test_127_step_evaluates_after_every_next` (+ the kill switch). Two of them red with the hook removed / the selector widened (mutation-checked). Suite 4477 passed.
- **Real server** (`scripts/fork/e2e_recurrent_eval.py`, spare port, `Qwen3.8-27B-4bit`, `/v1/completions` counting continuation, `max_tokens` 12000): unpatched (`VLLM_MLX_EVAL_RECURRENT_STATES=0`) → **HTTP 503**, log `[metal::malloc] Resource limit (499000) exceeded` (served as #104's recovery 503); patched → **`finish_reason=length`, 12,000 tokens, 28.1 tok/s**, no error. T=0 chat output identical on/off. (A chat-turn counting prompt is not a valid endurance probe: the 27B ended its own turn at 3.9K.)

## 128. `patch: divergence-log` — where a prompt parts ways with the cache, and how much it re-prefills

**Files:** `vllm_mlx/batched_system_kv.py` (`note_divergence`, `fetch_for_request` wrapper, stats), `tests/test_fork_invariants.py` (+3).

**Why** (fork issue #43): Qwen-family templates keep `<think>` only on assistant turns after the last user message. On routes with `preserve_thinking:false` a new user message re-renders the previous tool loop *without* its reasoning, so the prompt diverges from the cached chain at that loop's first assistant turn and the whole loop (tool results included) is re-prefilled. How often and how deep this hits live traffic was unmeasured; it decides the `preserve_thinking` config call on the 27B routes, issue #47 (idle-time next-turn prefill) and whether suffix reuse (#58) is ever worth it.

**What:** with `VLLM_MLX_DIVERGENCE_LOG=1`, every request's prompt is compared against every RAM entry after the restore match. A true divergence (not a prompt that simply extends a chain) is counted in `stats()`:
- `divergence_events`;
- `divergence_depth_hist`: prompt tokens after the split. A new user turn is shallow; a think-stripped re-render is deep;
- `divergence_reprefill_hist`: tokens actually prefilled, i.e. depth plus checkpoint-snap loss;
- `divergence_at_think`: the cached side continues with a `<think>` marker.

It also logs one INFO line with the decoded ±24-token windows of both sides. Off by default: it scans every entry and decodes text. RAM entries only; an SSD-only chain is not seen.

**Upstream:** fork-owned (llama.cpp #27600 logs the same point).

**Verification:** `test_128_think_stripped_rerender_is_a_deep_divergence`, `test_128_next_turn_extending_the_chain_is_not_a_divergence`, `test_128_off_by_default_and_never_scans`; all three red with the patch reverted. Suite 4480 passed.
- **Real server** (`scripts/fork/e2e_divergence_log.py`, `Qwen3.5-4B-4bit` on the Studio, thinking on, turn 2 sends the history back without the reasoning): `divergence_events=1`, `divergence_at_think=1`, depth bucket `<256`; the logged window shows the cached side continuing `<think>\nThinking Process:` where the new prompt has the answer. 4/4, also under the mlx 0.32.3 bump venv.

## 129. `patch: thinking-processor-incremental` — the thinking budget no longer re-reads the whole sequence every step

**Files:** `vllm_mlx/constrained/thinking_processor.py` (`_try_fast_sync`, `_consume`, CONTENT-entry snapshot), `tests/test_fork_invariants.py` (+4, one parametrized ×12).

**Cost** (fork issue #54, measured 2026-10-05): `--default-thinking-token-budget` attaches `ThinkingAwareLogitsProcessor` to every thinking request on the Qwen3.8 routes. Its `_sync_to_tokens` ran `tokens.tolist()` on the FULL sequence (prompt + generated) and a Python prefix compare over it on every decode step. On the live Qwen3.8-27B-4bit route config (spare port, A/B/A/B, T=0 identical) it cost **−3.4 % single / −3.1 % 4-stream decode at 1.5K tokens**. That is mostly the forced GPU sync; the host part grows with the sequence: 1.5 ms/step at 16K, 5.9 at 60K, 9.6 at 100K (Studio CPU), against a 33 ms decode step.

**Fix:** when the sequence only grew (every normal decode step):
- **in the answer phase (CONTENT, no inner processor)**, nothing depends on token values: the phase is final and the mask static. The new positions are recorded from the array's shape as `_UNKNOWN`, with **no read and no GPU sync**;
- **otherwise**, only the new tail plus 16 already-seen tokens is read, and the overlap is checked;
- anything else (a rollback, an overlap mismatch) falls back to the old full walk.

Host cost per step is now flat: ~0.04 ms thinking / ~0.01 ms answer at any length (laptop; was 0.11–4.3 ms).

**Bug fixed on the way:** the token that ENTERS CONTENT got no snapshot (snapshots stop in CONTENT), so a rollback to any CONTENT position restored the pre-close TRANSITIONING/THINKING state and could force the end sequence into the answer again. Only reachable through rewinds (MTP/speculative paths; MTP is off fleet-wide). The entering token now gets its snapshot.

**Upstream:** the processor is upstream's (`constrained/`); this is a candidate PR.

**Verification:** `test_129_fast_sync_is_equivalent_to_the_full_walk[0-11]` — random streams with think spans, budget exhaustion (budgets 0/2/5/40), the forced transition and random rollbacks, including CONTENT → THINKING. The fast path must match the full walk's state, thinking count and returned logits at every step. Also `test_129_content_phase_reads_no_token_values` and `test_129_rollback_inside_content_stays_in_content`. Mutation-checked: reverting the snapshot fix fails 12; removing the fast path fails the no-read test.
- **Real server** (exact live Qwen3.8-27B-4bit route on a spare port, thinking, 1,500 tokens, T=0, two rounds, reasoning SHA identical in every arm):

  | Prompt | Old code, budget on | #129, budget on | No budget (ceiling) |
  |---|---|---|---|
  | short | 29.15–29.3 | 29.3 | 30.2 |
  | 18.4K tokens | 24.96–25.0 | **25.37–25.39 (+1.5 %)** | 25.7 |

  At 18K #129 recovers about half of the budget's cost, and its share grows with depth (the removed host work is O(sequence)). The remaining ~0.3–1 tok/s is the per-step GPU sync while THINKING, which reads each new token to see `</think>`. Removing it would need the scheduler to feed token values one step late (budget enforcement shifts by a token), so it is a separate design. The same structural cost applies to every token-reading logits processor (cf. DRY's 3.7 %). In the answer phase #129 removes the sync entirely; this benchmark never reached it (1,500 thinking tokens).

## 130. `patch: request-path-hygiene` — no dead template work per request; C-speed prefix matching

**Files:** `vllm_mlx/engine/batched.py` (`stream_chat` guard), `vllm_mlx/system_kv.py` (`common_prefix_len`), `vllm_mlx/system_kv_ssd.py` (`_SystemKVIndex.lookup_shared_prefix`, `_blob_common_len`), `tests/test_fork_invariants.py` (+3, one parametrized ×6).

**Found by the 2026-10-05 hot-path audit** (fork issue #52), re-verified on `main` before building:
1. **`BatchedEngine.stream_chat` computed `prefix_boundary` for every request.** That is two more chat-template renders, two more encodes and a Python LCP, synchronously on the event loop: ~0.28 s at 97K tokens on the laptop, during which every SSE stream stalls and the GPU idles. The value is read only by the legacy chunked-prefill path, which is installed only with `--chunked-prefill-tokens > 0` (set on 0 of the fleet's routes) and an mlx-lm with the old `_process_prompts`/`active_batch` API (not our pin). Multimodal never reads it. **Now computed only when `chunked_prefill_tokens > 0` on a text engine.**
2. **`common_prefix_len` walked token by token in Python** (3.0 ms per 95K-token match), over every bag entry, up to four times per request, on the generation worker between decode steps. **Now it bisects on C-speed slice comparisons:** 95K tokens 0.6–1.1 ms, 30K 0.18–0.34 ms (was 0.9). Mixed list/tuple/array arguments are normalized first, because `list == tuple` is always False and would have returned 0.
3. **The SSD index's shared-prefix lookup used `os.path.commonprefix` on the token blobs**, which is a Python loop: 10.8 ms per 95K common tokens per candidate. It also decoded every candidate's token tuple, not just the `limit` returned. The fork's `_SystemKVIndex` (our own subclass; upstream's `ssd_cache.py` is untouched) now overrides it with a numpy compare over the raw int32 blobs and decodes only the returned rows. Same query, same results, same order.

Not done from the issue: passing token ids instead of the prompt string to `add_request`. With (1) gone the template is rendered and encoded once, and moving that encode onto the event loop would make things worse, not better.

**Upstream:** (1) could go upstream; (2)/(3) are fork-owned.

**Verification:** `test_130_common_prefix_len_matches_the_token_walk[0-5]` (every divergence point including the 32-token bisect edges, list/tuple/numpy mixes), `test_130_ssd_shared_lookup_matches_upstream` (fork index vs upstream `SSDIndex`, identical results), `test_130_prefix_boundary_only_for_the_legacy_chunked_path`. Mutation-checked: dropping the type normalization fails 6, breaking the numpy divergence point fails 1, removing the guard fails 1.
- **Real server** (Studio, `Qwen3.5-4B-4bit`, a fully cached re-send of a 103,208-token chat, two rounds): **streaming first-token latency 452–454 ms → 264 ms (−190 ms, −42 %)**. One render + encode of that prompt costs 110 ms on the Studio, so the old path paid about two of them. Non-streaming requests never computed the boundary (`chat()` → `generate()`), so they are unchanged (301 → 293 ms). Agents stream. e2e `ssd_prefer` 6/6, `lazy_restore` 7/7, `short_system_share`, `divergence_log` all pass on the new LCPs.
## 131. `patch: admission-order` — shortest-prefill-first admission with aging; misses re-matched at admission

**Files:** `vllm_mlx/batched_system_kv.py` (`next_admission`, `_rematch_at_admission`, `_uncached_tokens`, config + stats), `vllm_mlx/scheduler.py` (`_schedule_waiting` asks the hook for the next request), `tests/test_fork_invariants.py` (+7), `scripts/fork/e2e_admission.py`.

**Gaps** (fork issues #44 and #46, verified in code):
- `_schedule_waiting` popped the head of `waiting` and, when a co-batch gate deferred it, put it back and stopped. One deep cold request waiting on the KV budget blocked every short or cache-hit request behind it. Prefill is effectively serial on this box, and the 2026-09-17 data has the signature: the median turn prefilled ~15 s, but the median TTFT was 137 s, with requests waiting in 133 of 191 samples.
- Cache matching happened only at enqueue. A follower that missed (its leader was still prefilling the shared prefix) and then waited behind the budget still prefilled cold, although the leader's entry had landed meanwhile.

**Fix:**
- **`VLLM_MLX_BATCHED_ADMISSION_ORDER=sjf`** (default `fcfs` = the old behaviour, byte-for-byte):
  - The first `SJF_WINDOW` (8) waiting requests are ranked by tokens still to prefill (`remaining_tokens`, so cache hits rank by their uncached tail) minus `SJF_AGING_TOK_PER_S` (100) × seconds waited.
  - The first candidate the existing co-batch gates accept is admitted; a deferred one no longer blocks those behind it.
  - **No starvation:** once the oldest request has waited `SJF_MAX_WAIT_S` (240 s, under opencode's 300 s timeout) it is the only candidate, so nothing else is admitted, the running set drains, and it gets its seat (a request that runs alone is never deferred).
  - Counters: `sjf_reorders`, `sjf_holds`.
- **Re-match at admission (always on):** a request whose enqueue-time lookup was a `miss` peeks the RAM bag again at admission (a peek: no copy, no counters) and, on a hit, restores exactly as an enqueue-time hit would. Counter: `admission_rematches`.
- Not built: #46(b) in-flight prefix dedup (hold a follower while a still-prefilling row shares its uncached prefix). It needs a boundary store under concurrency, and the issue gates it on stacked fan-out load returning.

**Upstream:** fork-owned (one-line delegator in the upstream-owned scheduler).

**Verification:**
- **Unit:** 7 invariant tests. FCFS default unchanged; SJF admits past a deferred deep head; ranking by uncached tokens when idle; aging overtakes; the oldest past `SJF_MAX_WAIT_S` holds the line and gets in once the running set drains; a miss is re-matched at admission (and with nothing to match no counter moves); `_schedule_waiting` routes through the hook. Mutation-checked: FCFS-only fails 3, no hold fails 1, no re-match fails 1. Suite 4494 + 7.
- **Real server** (`scripts/fork/e2e_admission.py`, `Qwen3.5-4B-4bit` on the Studio, small env budgets so the gates bite):
  - Head-of-line: a short request queued behind a deferred deep one gets its first token at **9.6 s under FCFS vs 4.3 s under SJF**; the deep request's first token moves only 9.2 → 9.5 s.
  - Re-match: two followers that waited behind their leader restored **2,048 and 3,321 tokens** at admission (`admission_rematches=2`) instead of prefilling cold. The second restored from the first follower's own entry.
  - 6/6, no traceback.
- **Under load on the real 27B** (2026-10-05 HA-down window; Qwen3.8-27B-4bit, exact live route, production budgets; one short turn decoding, a ~50K cold request the KV budget defers, then 5 short turns every 5 s): with FCFS the 5 short turns' first token came at a **median of 344 s** (past opencode's 300 s timeout); with SJF the **median was 23 s (max 33 s)**. The deep request finished at 339 s vs 326 s; 5 reorders, 0 holds.

## 132. `patch: anchor-first-boundary` — the end-of-system checkpoint survives ladder thinning and SSD (port of fork PR #37)

**Files:** `vllm_mlx/system_kv.py` (`thin_checkpoints`, `append_checkpoint`), `vllm_mlx/system_kv_ssd.py` (`flatten_checkpoints` / `unflatten_checkpoints`), `vllm_mlx/batched_system_kv.py` (`find_message_boundaries(with_anchor=)`, `note_scheduled(anchor=)`, `capture_segment`, `_anchor_pos`, store-path cleanup, `anchor_cuts` stat), `tests/test_fork_invariants.py` (+3).

**Gap:** #126 places a checkpoint at the end of a cold prompt's system message. Fork PR #37 (2026-09-27, never merged, branch predates the 10-04 rebase) had found two more ways that checkpoint is lost:
1. **Thinning.** It is the ladder's lowest boundary, with the smallest gap, so `thin_checkpoints` evicted it FIRST once a deep chain filled the 8 slots. A 600-token system prompt + 12 × 2.1K turns left no checkpoint at 600, and a new session that shares only the system prompt restored nothing again.
2. **SSD round-trip.** `flatten_checkpoints` dropped the #88 `boundary` flags (and would drop `anchor`), so a promoted ladder was thinned by a different policy than a resident one.

**Fix (the two #37 pieces #126 lacked):** `insert_segmented` reports #126's kept first boundary as the request's **anchor**. Its checkpoint carries `anchor=True`, and `thin_checkpoints` never evicts an anchor while another candidate exists (ladder cap unchanged, so no extra memory). Both flags are written to and read from the SSD meta (additive keys; format number unchanged; older readers ignore them).

**Also fixed:** the store path never released a request's `_boundary_pos` entry (one small set leaked per stored request since #88); it and the new `_anchor_pos` are now dropped at store as well as at discard.

**Upstream:** fork-owned.

**Verification:** `test_132_short_system_prompt_survives_a_deep_chain_thinning` (12-turn deep chain thinned to 8: anchor at 600 kept, a new session peeks 600, bookkeeping released), `test_132_the_anchor_survives_an_ssd_round_trip`, `test_132_thinning_never_evicts_the_anchor`. Mutation-checked: dropping the thinning pin fails 3; dropping the SSD flags fails 1; restoring the store-path leak fails 1. Suite 4512 passed. Supersedes fork PR #37.
- **Real server A/B** (`scripts/fork/e2e_short_system_share.py`, `Qwen3.5-4B-4bit` on the Studio, now `--text-only` by default): a 22,853-token, 12-turn chat on its own ~1K system prompt runs cold and fills the ladder; then a brand-new session with the same system prompt asks one question. `main`: **cached 0/1027**. #132: **cached 1003/1027** (`anchor_cuts=2`). The #126 cases still pass on both.

## 133. `patch: thinking-processor-fed` — no per-step GPU read while thinking

**Files:** `vllm_mlx/constrained/thinking_processor.py` (`note_generated`, `_lagged_call`, `_near_limit`, `_end_would_complete`), `vllm_mlx/scheduler.py` (feeds each generated token; `VLLM_MLX_THINKING_FED=0` turns it off), `tests/test_fork_invariants.py` (+17).

**Cost left after #129** (fork issue #54): on every decode step the processor read `tokens.tolist()`, which made the CPU wait for the previous step's sample before it could queue the next step. That broke mlx-lm's CPU/GPU overlap, at a cost of −3 % decode on the 27B even at short context. Reading the previous step's array instead does not help, because mlx-lm evaluates it in the same batch as that sample.

**Fix:** the scheduler already holds each generated token as a host int (from the step's responses). It now feeds them to the processor (`note_generated`) one step late, and the processor answers from that state without reading `tokens`. This is exact by construction. In IDLE/THINKING the processor passes logits through anyway, so a one-token lag changes nothing, except when the still-unknown newest token closes the reasoning. In that case CONTENT masking must already apply, and it is decided on the GPU (`mx.where` on the newest token, no sync). The synchronous path is still used near the budget or watchdog limit (≤ 2 tokens), in TRANSITIONING, with an inner (structured-output) processor, or when the sequence length is not the expected +1 (e.g. several decode steps between feeds). The MLLM path does not feed, so it is unchanged.

**Verification:**
- `test_133_fed_processor_is_identical_to_the_synchronous_one[16 seeds × budgets 0/3/8/60]` simulates mlx-lm's step order (lazy newest token, feed after the step), with sampling that respects masks and the forced end sequence. Returned logits and states must match the synchronous processor at every step.
- `test_133_a_long_think_reads_the_gpu_only_near_the_budget`: ≤ 2 synchronous reads in 200 thinking steps.
- Mutation-checked: dropping the GPU-side close check fails 5 cases (after fixing a test bug where both processors were given the same logits object and the in-place mask hid the difference); not feeding fails 1. Suite 4529.
- **Real server** (exact live Qwen3.8-27B-4bit route, spare port, thinking, 1,500 tokens, T=0, two rounds; reasoning SHA identical in every arm):

  | Prompt | Old code (budget on) | #133 (budget on) | #133, `VLLM_MLX_THINKING_FED=0` | No budget |
  |---|---|---|---|---|
  | short | 29.33–29.35 | **30.17–30.20** | 29.39 | 30.18 |
  | 18.4K | 25.33–25.35 | **25.71–25.72** | — | ~25.7 |

  The budget now costs nothing measurable.

## 134. `patch: skip-zero-scan` — no full-weights scan on every strict=False load

**Files:** `vllm_mlx/utils/tokenizer.py`.

`_load_strict_false` (every checkpoint with a vision config, e.g. Qwen3.8-27B) ran `mx.all(v == 0).item()` over every weight tensor, one GPU sync each, only to log an all-zero count. It cost **0.76 s on every 27B load** (1,847 tensors, measured on the Studio). It now runs only with DEBUG logging. Part of fork issue #53, together with `HF_HUB_OFFLINE=1` on the routes (infra). Spawn breakdown on the Studio (27B): imports ~2.8 s (0.56 s of it is torch, imported unconditionally by transformers 5.17 `generation/logits_process.py`, not avoidable from the fork); Hub round-trip ~0.25 s; load + zero-scan 3.1–4.0 s; engine init ~1.4 s.

**Measured** (27B-4bit, exact live route, n=3): ready time 7.1 s → **4.3 s** with `HF_HUB_OFFLINE=1` (online 8.2 → 5.5 s); load → scan-done 2.5–3.3 s → 0.7–1.0 s — the scan cost more than its isolated 0.76 s because it also forced the weight reads up front, and the first request after ready is unchanged (1.19–1.25 s both), so nothing was moved later.

## 136. `patch: image-hash-order` — reordered images no longer hit each other's pixel or vision entries

**Files:** `vllm_mlx/vision_embedding_cache.py` + `vllm_mlx/mllm_cache.py` (`compute_images_hash`), `tests/test_fork_136_image_hash_order.py` (new, 10), `tests/test_fork_invariants.py` (+1, `test_136_images_hash_is_order_sensitive`), `tests/test_mllm_cache.py` (2 asserts flipped from upstream's sorted semantics).

**Bug:** both `compute_images_hash` copies joined the per-image hashes after `sorted()`. A request with the same images in a different order got the same key, so it reused the first request's cached `pixel_values` / `input_ids` (batched MLLM path, `VisionEmbeddingCache._make_key`) or vision embeddings and KV (`MLLMPrefixCacheManager`, exact hit and the image-only partial hit). Image 1's pixels sat at image 2's placeholder and the other way round.

**Fix:** keep the order. All readers and writers of the key (`_make_key`, `_make_image_only_key`, `MLLMPrefixCacheEntry.image_hash` written in `store` and compared in `fetch`) call the same function, so they stay consistent. Nothing else relied on sorted order. Media-KV in the batched prefix cache stays off (#56), so no token-keyed cache is involved. The only cost is that the same images in a new order miss and get preprocessed again.

**Upstream:** waybarrios/vllm-mlx PR #726 (open) fixes only `mllm_cache.py`. The production pixel cache uses the copy in `vision_embedding_cache.py`, so a rebase that takes upstream's file still needs this patch; the invariant test pins both. An earlier port sat unmerged on fork PR #39 as "#118 images-hash-order".

**Verification:** mocked suite 4523 passed, 31 skipped (on `main`). Mutation check: putting `sorted()` back in both functions fails 10 tests (7 in the new file, 2 in `test_mllm_cache.py`, 1 invariant). Studio vision e2e (GLM-4.6V-Flash-4bit, exact live route, spare port, T=0, solid red/blue 224px PNGs, "colour of the FIRST image?"): main answered [RED,BLUE] red, then [BLUE,RED] **red** (served the other order's cached pixels); #136 answered red, **blue**, red.

## 139. `patch: reconcile-generated-span` — a re-rendered tool-call turn restores the whole cached chain

**Files:** `vllm_mlx/batched_system_kv.py` (`whitespace_aligned_end`, `reconcile_generated`, entry `gen_start`, the `fetch_for_request` hook, stats), `tests/test_fork_invariants.py` (+8), `tests/test_batched_system_kv.py` (1 call assertion gains `gen_start`), `scripts/fork/e2e_reconcile_generated.py` (new).

**Bug** (fork issue #75): the client sends the model's last turn back as structured `tool_calls` and the template re-renders it. The `Qwen3.8-27B-8bit` checkpoint ships a modified template that joins non-first tool calls with `"\n\n"` where the model writes `"\n"` (the stock Qwen3.5/3.6/3.8 templates, including the served `27B-4bit` snapshot, use `"\n"` and do not split). The next prompt then parts ways with the cached chain right after the first `</tool_call>`, inside the model's own output. There is no checkpoint inside generated output, so the request restores from the checkpoint before the split (usually the previous prompt end) and re-prefills the turn's thinking and tool calls again. The issue's figure of 4,797 tokens counts the new tool results too, which are prefilled on any turn; the separator itself costs the assistant turn's output (live case ~110 + the second call; ~64–88 tokens in a 2–3-call tokenizer repro). It grows with the turn's thinking.

**Fix:** finished stores record `gen_start` (where the output begins). Before matching, with `VLLM_MLX_BATCHED_RECONCILE_GENERATED=1`, the closest RAM chain is compared with the prompt. If they split inside that chain's generated span, the chain's remaining output must reappear in the prompt with only whitespace differing and the same trailing whitespace at the seam. In that case the prompt becomes `chain + prompt[seam:]`: the model sees exactly what it generated, and the request restores the whole chain. A stripped `<think>`, edited or truncated arguments, a split in the prompt part, and a whitespace-only tail are all left alone (`reconcile_rejects`). The rewrite happens once in `add_request`, so match, lazy restore, the divergence log and the finish store all see one prompt; `usage.prompt_tokens` reports the spliced length. Stats: `reconcile_splices`, `reconcile_tokens_kept`, `reconcile_rejects`. `VLLM_MLX_BATCHED_RECONCILE_MAX_TAIL` (default 4096) caps the generated tail it decodes. RAM entries only: an SSD-promoted entry has no `gen_start`. Off by default; arm per route. Armed requests no longer give the same prompt warm and cold, so the T=0 warm-vs-cold byte-identity gate needs a request without parallel tool calls.

**Upstream:** fork-owned (the batched hybrid cache is fork-only).

**Verification:** mocked suite 4549 passed, 31 skipped. Invariants `test_139_*` (8). Mutation check: removing the `gen_start` guard, the seam check, `gen_start` at the finish store, the hook, or the whitespace normalisation each fails a test. Real tokenizer (`Qwen3.8-27B-8bit`, its own template, 3 parallel calls): splice lands exactly at the cached chain end, and the spliced text differs from the template render only in the separators. **Real server** (`scripts/fork/e2e_reconcile_generated.py` on the Studio prod venv, `Qwen3.5-4B-4bit` with its template widened to the 27B-8bit separator, spare port, T=0, thinking off): control split at `</tool_call>\n\n<tool_call>` and restored 699 tokens; armed reconciled (1 splice, 31 kept, 0 rejects) and restored 758 = the whole turn-1 chain. 9/9.

## 140. `patch: spill-ladder-prune` — SSD spills leave out checkpoints no restore needs

**Files:** `vllm_mlx/system_kv_ssd.py` (`prune_spill_ladder`, `SystemKVSSDConfig.ckpt_min_gap`, `enqueue_spill`, stats `ckpt_pruned` / `ckpt_pruned_bytes`), `tests/test_fork_invariants.py` (+3), `scripts/fork/ssd_dedup_audit.py` (new, read-only store audit), `scripts/fork/e2e_spill_ladder.py` (new).

**Measured first** (`ssd_dedup_audit.py` over all 18 stores on the Studio, 2026-10-13, 167.3 GB): the planned cross-entry dedup (Future work, "SSD checkpoint dedup") would save only **18 GB at C=1024 (1.12×)**, and most of that is four ~60K stress-test chains on the 27B-4bit sharing 59.9K tokens. Real traffic is distinct conversations whose longest common prefix with any other entry is mostly < 700 tokens. Checkpoints, though, are **86 GB (52 %)**, and **31 GB** of them are dead weight *inside* each entry:
- **13 GB at the entry's own length.** `select_restore_pos` restores a fully shared chain from the snapshot itself and only searches the ladder below `donor_len`, so such a checkpoint is never selected (true for both engines; SimpleEngine's `ssd_partial` takes its position from the on-disk meta).
- **18 GB in the end-of-prompt cluster.** Turn start, divergence cut (#117), re-send point: 1, 4 or 6 tokens apart (gap histogram: 157 × 1, 107 × 6, 30 × 4).

**Fix:** at enqueue, `prune_spill_ladder` drops checkpoints at/after `len(tokens)` and every checkpoint closer than `ckpt_min_gap` (default 16, `VLLM_MLX_SSD_SYSTEM_KV_CKPT_MIN_GAP`, 0 keeps the cluster) to the previous kept one. Keeping the **earliest** of a cluster serves every query the later ones did, at ≤ 15 extra tokens of re-prefill. The kept checkpoint inherits a dropped neighbour's `boundary` / `anchor` flags (#88/#132), so post-promote thinning protects it the same way; flagged copies are new dicts, and the resident ladder is never mutated. RAM ladders are unchanged. On-disk format is unchanged: old readers see a shorter ladder, so a rollback is free. Entries already on disk are not rewritten and age out with normal churn.

**Upstream:** fork-owned.

**Verification:** mocked suite 4552 passed, 31 skipped. Invariants `test_140_*` (3): a batched round trip where the RAM ladder ends `[n-1, n]` and the disk ladder is `[448, n-7]`, after which re-send restores at n-7, extension at n (snapshot), divergence at 448; flag carry + no mutation + `min_gap=0`; env kill switch. Mutation check: disabling the prune fails 2, dropping the flag carry fails 1. **Real server** (`scripts/fork/e2e_spill_ladder.py`, Studio prod venv, `Qwen3.5-4B-4bit --text-only`, spare port, T=0, restart on the same SSD dir): gap 16 spilled `[1231, 1249]`, gap 0 spilled `[1231, 1249, 1255]` (the tip is pruned in both); **196 vs 247 MB on disk (−21 %)**; after the restart the re-send restored 1249/1311 and turn 3 1304/1372 in both arms, and T=0 output was identical across arms and to the first run. 10/10.

- **Old-vs-new A/B, 2026-10-14** (`scripts/fork/ab_spill_ladder.py`, Studio prod venv, `52ac8fb` vs `dcbc222` via PYTHONPATH, each model's exact route env, spare port, 2 rounds in alternating order). Each arm sends three distinct conversations cold, then a follow-up turn and a re-send, restarts on the same SSD dir, and replays the re-send and a next turn through an SSD promote:

  | | Qwen3.5-9B-4bit (6–14K) | Qwen3.8-27B-4bit (4–12K) |
|---|---|---|
  | SSD bytes written | 3305 → 2893 MB (**−12.5 %**) | 7368 → 6136 MB (**−16.7 %**) |
  | avg promote latency | 49.6 → 44.2 ms (**−11 %**) | 342 → 287 ms (**−16 %**) |
  | shutdown drain | 0.38 → 0.37 s | 1.58 → 1.06 s (**−33 %**) |
  | restart re-send / next-turn TTFT | 0.468 / 0.222 → 0.461 / 0.220 s | 1.220 / 0.658 → 1.168 / 0.658 s |
  | cached tokens after restart | identical | identical |
  | cold TTFT, decode tok/s | 23.9 s, 88.4 → 23.9 s, 88.3 | 66.3 s, 30.4 → 66.3 s, 30.4 |
  | T=0 texts old vs new | 6/6 identical | 6/6 identical |

  No loss anywhere: the ≤ 15-token restore shift never triggered in these chains (cached tokens identical), and decode, prefill and in-RAM hits are flat. Fleet-wide the audit's 31 GB (19 %) of prunable bytes means about 23 % more entries per GB of SSD cap.

## 141. `patch: xml-param-whitespace` — XML tool-call parameters keep their whitespace

**Files:** `vllm_mlx/tool_parsers/param_framing.py` (new, fork-owned: `strip_param_framing`), `vllm_mlx/tool_parsers/hermes_tool_parser.py`, `auto_tool_parser.py`, `nemotron_tool_parser.py` (one regex + one call each), `tests/test_fork_invariants.py` (+5).

**Bug** (found while reviewing upstream #808, which fixes only `qwen_tool_parser`): Qwen3.5/3.6/3.8 and Nemotron write `<parameter=name>\nvalue\n</parameter>`. The hermes parser (11 routes), auto (3) and nemotron (2) matched `\s*(.*?)\s*` and `.strip()`-ed the value. As a result, an `edit` call's `oldString` of `"    return x\n"` reached the client as `"return x"`: the indentation and trailing newline that an exact match needs were gone, and a multi-line `oldString` lost its first line's indentation. Live on the HA 35B (old code): the model was asked for an oldString with 8 leading spaces, and the client received `'return x + 1'` 3/3 times.

**Fix:** remove exactly one framing newline per side and keep the rest as argument data. This is the rule the vendored `qwen3_xml` parser (vLLM's) and upstream's qwen parser already follow. A lone `"\n"` is kept as the value. JSON values still parse after the framing is removed. Streaming re-parses through `extract_tool_calls`, so it is covered by the same fix.

**Upstream:** the same bug exists upstream in hermes/auto/nemotron; #808 fixed only `qwen_tool_parser`. Fork-owned helper, so there is minimal rebase surface.

**Verification:** mocked suite 4557 passed. `test_141_*` (5): oldString keeps `"    return x\n"` and filePath loses only its framing on hermes/auto/nemotron; hermes streaming; helper edge cases. Mutation check: putting `.strip()` back in hermes fails 2.

## 142. `patch: media-prefix-cache` — image follow-ups served from the prefix cache (vision phase B)

**Files:** `vllm_mlx/mllm_media_key.py` (new, fork-owned: `image_digest`, `media_prefix_key`), `vllm_mlx/mllm_batch_generator.py` (`_prefix_cache_key`, `_prefix_cache_lookup` key-space → real-id mapping, completion store, miss-path prefill checkpoint, stats `media_prefix_enabled` / `media_hits` / `media_stores`, `_MEDIA_PREFIX_DEFAULT_ARCHS`), `tests/test_fork_142_media_prefix_cache.py` (new, 10), `tests/test_mllm_prefix_cache_media.py` (placeholder-guard tests now put the placeholder in the real ids), `tests/test_fork_invariants.py` (+1), `scripts/fork/e2e_media_prefix_cache.py` (new), `docs/fork/vision-caching.md`, `README.md`.

**Gap:** #56 (phase A) kept every image request out of the token-keyed MLLM prefix cache, because placeholder tokens do not encode pixels and two different images behind an identical prompt aliased. The cost: every follow-up turn about the same image re-ran the vision tower and the whole prefill (GLM-4.6V, 1024 px image: 1389 prompt tokens, 0 cached, ~3.5 s every turn, even on an exact re-send). accounting-sro's invoice/receipt tasks are this shape: several tasks over one attachment.

**Fix:** in the cache key only, every image placeholder token becomes a negative value derived from that image's full SHA-256 (files hashed by content; data URLs/base64 by the full string; `http(s)` URLs are not content and are never keyed). The same image and prompt give the same key; a different image diverges at its first placeholder, and the text before it stays shared. Negative values cannot equal a real token id, so text keys are unchanged and cannot match an image span. Per-image fingerprints when the k-th placeholder run is the k-th image (Qwen/GLM/gemma); one order-sensitive digest of all images otherwise (Pixtral rows). `fetch` answers in key space, and remaining is mapped back to the **real** ids by position. A hit still requires every image inside the cached prefix (the #56 remaining-ids guard), so the vision tower is skipped entirely. Video and audio stay phase A.
- **mRoPE needs nothing persisted** (the original plan's rope-delta item): since upstream #744 each request derives its mRoPE state from the full prompt + `image_grid_thw` before the lookup, and restored continuations pass the sliced `position_ids`. Every mRoPE family here exposes `get_rope_index`.
- **No SSD namespace bump:** text keys are unchanged, and a rollback's text-only lookups can only share an image entry's text prefix, whose KV does not depend on the image.
- **Per-arch allowlist** (`VLLM_MLX_MLLM_MEDIA_PREFIX_ARCHS`, default `glm4v,gemma4,mistral3,qwen3_5`) and kill switch `VLLM_MLX_MLLM_MEDIA_PREFIX_CACHE=0`. A generator missing the flags (built via `__new__`) fails closed to phase A.

**Upstream:** fork-owned. Upstream's batched MLLM path still has #56's aliasing hole.

**Verification:** mocked suite 4726 passed. `test_fork_142_*` (10): key properties, no aliasing, same-image hit continues on real ids, a partial hit ending before an uncached image is refused, video/audio/URL/disabled stay out, text keys unchanged. `test_142_image_requests_never_alias_and_same_image_hits` invariant. Mutation check: no fingerprint fails 5, remaining left in key space fails 1. **Real server** (Studio, ON vs OFF, T=0, isolated HOME; the server persists the prefix cache under `~/.cache/vllm-mlx`, and a shared HOME let one run's entries legitimately serve the next):

| Arch (model) | Follow-up TTFT | Re-ask | Other image, same ids | Restored == cold |
|---|---|---|---|---|
| glm4v (GLM-4.6V-Flash) | 1.83 → 0.19 s | 0.05 s | 0 cached | 8/8, e2e 7/7 |
| mistral3 (Devstral-24B) | 4.00 → 0.27 s | 0.08 s | 0 cached | 7/7 |
| gemma4 (26B-A4B) | 0.69 → 0.17 s | 0.05 s | 0 cached | 8/8 (one e2e near-tie) |
| qwen3_5 (4B) | no follow-up hit (template re-renders turn 1) | 0.03 s | 0 cached | 7/7 |
| qwen3_vl_moe (Qwen3-VL-30B) | 0.88 → 0.20 s | 0.13 s | 0 cached | 6/8 (text control 8/8) → **opt-in** |

> **2026-10-14, later:** qwen3_vl_moe **enabled by default** (Tim's call). The 9993c85 investigation showed that cold and prefix-hit answers disagree at T=0 with no media caching at all (GLM text, 2/3): near-ties across valid compute paths, with a bit-exact disk round trip. So Qwen3-VL's 2/8 image flips are that class, not wrong KV.

Red/blue/red-again behind one prompt answered their own colour on every arch.

## 143. `patch: prefix-cache-disk-gc` — persisted prefix-cache dirs shed files no load can read

**Files:** `vllm_mlx/prefix_cache_disk_gc.py` (new, fork-owned: `gc_prefix_cache_dir`), `vllm_mlx/memory_cache.py` (one call each in `save_to_disk` / `load_from_disk`), `tests/test_fork_143_prefix_cache_disk_gc.py` (new, 5), `tests/test_fork_invariants.py` (+1), `scripts/fork/e2e_prefix_cache_disk_gc.py` (new).

**Gap:** the vision routes save their RAM prefix cache to `~/.cache/vllm-mlx/prefix_cache/<repo>/<provenance>/` on every shutdown and never delete anything. On the Studio (2026-10-14), **1.27 of 1.8 GB** was unreachable: legacy top-level caches from before upstream #747 (`load_from_disk` discards them; Qwen3-VL-30B 817 MB, Qwen3.5-4B 426 MB). Two more leaks are built in: the provenance hash covers the mlx / mlx-lm / mlx-vlm versions, so **every package bump orphans the previous subdir**; and a save with fewer entries leaves `entry_N` files its index no longer lists. The 1.27 GB was deleted by hand the same day (dry run first; only no-provenance top-level files).

**Fix:** `gc_prefix_cache_dir(cache_dir, keep)` removes exactly those three kinds and nothing else:
- regular cache-named files at the top level, only when no load can use them (the kept subdir has an index, or the top-level index is missing, unreadable or provenance-less; a provenance-carrying top-level index is upstream #747's fallback and stays);
- sibling dirs named like a provenance hash (16 hex chars) other than the current one;
- `entry_*` files in the kept subdir that its index does not list (left alone if the index is unreadable).
It runs after every save and at load. The load-time call skips the top level, so `load_from_disk` still judges and logs a legacy index (its version check) before the next save removes it. It never raises, logs what it freed, and `VLLM_MLX_PREFIX_CACHE_DISK_GC=0` turns it off.

**Upstream:** fork-owned module (upstream's `save_to_disk` has the same leak).

**Verification:** mocked suite 4732 passed. `test_fork_143_*` (5) on real directory trees, including two real `save_to_disk` calls with 3 then 1 entries. Mutation check: dropping the save-time call fails 1. The invariant pins both calls. Writing the test caught the provenance trap again: a cache built under a fake `mlx_lm` gets its own subdir, which the GC then correctly removes. **Real server** (`scripts/fork/e2e_prefix_cache_disk_gc.py`, GLM-4.6V, isolated HOME, junk planted in all three classes): 7/7. The old subdir and legacy files are gone, the current subdir holds exactly its indexed entries, and after a restart the saved entry reloads and serves the re-ask (1421/1422 cached).

## 137. `patch: mlxlm-1778-state-compat` — the cache stack speaks one state protocol on both mlx-lm builds

**Status: DEPLOYED 2026-10-19 with the dependency bump (mlx-lm 0.32.2 from PyPI on the Studio; infra PR #831).** Post-deploy sweep of all 20 llama-swap routes: no regression. Every smoke FAIL left was reproduced identically on a clone of the pre-bump stack; the Muse-Glimmer one is the smoke's 160-token budget (it reasons ~180 tokens vs 145 before). mlx-lm 0.32.1 (2026-10-15) / 0.32.2 (2026-10-16) are the first PyPI releases past #1778; prod-pins now names `mlx-lm==0.32.2`.

**2026-10-16 lift (pre-lift items 1, 2, 6 done):**
- *Item 1:* `_install_chunked_prefill` falls back to a local `_left_pad_prompts` (pre-#1827 body); `cli.py`'s detokenizer bench and `test_tokenizer_wrapper_has_optimized_detokenizer` use `tokenizer.detokenizer` (both builds) instead of the deleted `_detokenizer_class`; `test_batching`'s monkeypatches pass `raising=False`; new `test_chunked_prefill_without_upstream_left_pad`.
- *Item 2:* Studio cloned venv (`/tmp/venv-bump-1016`: mlx 0.32.4, mlx-lm 0.32.2, mlx-vlm 0.7.8, transformers 5.20.0, tokenizers 0.23.3, hub 1.33.0, llguidance 1.9.1; `pip check` clean): **4761 passed, 36 skipped, 0 failed**. Laptop old pin: 4766 passed.
- *Item 3 (partial):* spare-port A/B old vs new venv, same source: Qwen3.5-4B (hybrid) and gpt-oss-20b (sliding window): T=0 warm == cold at 3375 / 2912 prompt tokens, warm re-send cached 3374 / 2911, follow-up cached; cold answer sha identical across venvs on both; GLM-4.6V vision smoke 4/4 on both. Heavy routes (27B/35B/Next/Nemotron-H/gemma4/mistral3/Qwen3-VL/REAP) not yet run.
- *Item 6:* mlx-lm `f4f3b57..v0.32.2` reviewed (86 commits). Other drift: `BatchGenerator.insert()` raises on empty prompt / `max_tokens<=0` (#1828), `StopSequenceMatcher`->`StopSequences` (#1830, unused by us), `a63e24c` (#1896) `normalize_qk` eps change on qwen3_5/qwen3_next (T=0 shifts expected), #1414 eos ids merged from config.json. #1911 (499000 leak) still NOT upstream, so #127 stays.
- **gpt-oss tool-call fragility is pre-existing, not the bump.** The live-route smoke's single forced call failed on mlx 0.32.4 (bisected to mlx alone). Teacher-forced over the valid 52-token call, 0.32.3 vs 0.32.4 differ by mean |Δlogprob| 0.014 (max 0.165), and 0.32.4 scores it *higher*; NLL over 2K tokens is gpt-oss 3.950→3.938, Qwen3.5-4B 2.885→2.885. It is a greedy near-tie flip into a malformed harmony header (`<|channel|>functions.X…`). A 24-prompt tool A/B on the real server: **prod 16/24 valid, new 14/24**, same failure modes. About a third of gpt-oss tool calls on 4 tools fail TODAY; that is a separate bug.

**Files:** `vllm_mlx/cache_state_compat.py` (new), `vllm_mlx/system_kv.py` (classify / capture / apply route through it; `is_new_recurrent_state` also accepts `None` metadata), `vllm_mlx/batched_system_kv.py` (`_build_snapshot`), `vllm_mlx/engine/simple.py` (system-KV snapshot/restore sites), `vllm_mlx/scheduler.py` (mid-prefill extract/reconstruct, SSD `ArraysCache` rebuild, MTP RNN snapshot), `vllm_mlx/prefix_cache.py` (`reconstruct_cache`), `vllm_mlx/ssd_cache.py` (`ArraysCacheSerializer`, dispatcher), `vllm_mlx/mllm_batch_generator.py` (generic layer copy), `tests/test_fork_137_mlxlm_state_compat.py` (16 new), `tests/test_fork_invariants.py` (+1), 3 shape-assuming tests made dual-shape (`test_system_kv_partial.py`, `test_memory_cache_mlx.py`, `test_batched_system_kv.py`).

**Why.** mlx-lm #1778 (`ee19be4`, 2026-09-09, "Make 'state' of cache return full state") changes the protocol of every class in `mlx_lm.models.cache`: `meta_state` is removed and its scalars ride inside `state` (`KVCache.state` = `(keys, values, offset)`, `RotatingKVCache` = `(keys, values, offset, keep, max_size, _idx)`, …); `state` returns the **full over-allocated buffers** (the sliced view moved to `keys_and_values()`); `from_state(state, meta_state)` became `from_state(state)`; `ArraysCache.state` carries `None` metadata instead of `mx.array([])`; `CacheList.state` is `[(sub_state, class_name), …]`. This is the "next ceiling" #81's KV tripwire was written for. On the current pin nothing changes; past it, the unpatched stack fails as follows (measured, throwaway venv with mlx-lm `5cfec4c`): **83 failing tests**. Every attention layer classifies `opaque`, which turns the system-KV/batched cache into a permanent miss. The batched store raises `unexpected KV state arity 3`. Mid-prefill extraction silently returns `[]` (no `meta_state`). SSD `ArraysCache` spill raises in the serializer, and the SSD rebuild installs `mx.array([])` as real `left_padding`.

**The hidden hazard: aliasing.** A post-#1778 `KVCache.state` returns the live buffer, which has spare capacity past `offset`. A snapshot taken from it natively and restored into two caches gives both the **same** array. mx `__setitem__` rebinds that shared object, so request B's next token overwrites request A's (reproduced: `a` reads B's value at position 3). The old sliced state restored an exactly-full buffer, so the first write after a restore always allocated a fresh one. That is what patches #6 and #81 rely on without saying so.

**What it does.** `cache_state_compat` shows the **legacy** protocol (offset-sliced `state` + string-tuple `meta_state`) on both builds, so snapshots, ladders, SSD formats and every #81 helper stay as they are:

- `NEW_STATE_SHAPE` is detected at import: single-argument `_BaseCache.from_state` and no `meta_state`.
- `legacy_state(c)`, `legacy_meta_state(c[, default])`, `has_meta_state(c)`, `set_legacy_state(c, state, meta)`, `from_legacy_state(cls, state, meta)`. On the old pin each one is exactly the expression it replaces (`c.state`, `c.meta_state` / `getattr(...)`, `c.state = s; if m: c.meta_state = m`, `cls.from_state(s, m)`), so behaviour there is byte-identical. On the new shape they convert per class: KV / Rotating / Quantized / Chunked / Arrays / CacheList / BatchKV / BatchRotating, following the pre-#1778 getters and setters line for line. The one deliberate difference is that `BatchRotatingKVCache.rotated` is parsed correctly: the old code did `bool("False")`, which is `True`.
- Dispatch is keyed on **which class's `state` property the object uses**, not on its name. The fork's `BatchMambaCache` and other `ArraysCache` subclasses convert like their base. mlx-vlm caches (0.6.17 and 0.7.4 both keep their own legacy `_BaseCache` with `meta_state`, checked against the 0.7.4 wheel), vendored model caches and unknown classes pass through untouched.

**Deliberately not routed:** `mx.eval([c.state …])` sites (mx.eval ignores the new int/None leaves, verified), `recurrent_state_eval` (#127, same reason), the `_make_snapshot_destination` mirror (a native same-class round trip that `store()` then deep-copies), memory-cache detach (native round trip with copies), `models/mllm.py` / `mllm_cache.py` (mlx-vlm caches only; on the new shape `mllm_cache.memory_size` would at most over-count padding), and the MLLM MTP RNN snapshot (pre-existing, mlx-vlm caches).

**Results.**

| | old pin `f4f3b57` (laptop `.venv`) | new shape, mlx-lm `5cfec4c` (throwaway venv, same freeze otherwise) |
|---|---|---|
| before #137 | 4533 passed | **83 failed**, 4450 passed |
| after #137 | **4550 passed** (incl. 17 new) | **6 failed**, 4544 passed, 1 skipped (old-pin-only test) |

The 6 remaining new-shape failures have nothing to do with #1778:
- **5 × `_left_pad_prompts`**. mlx-lm #1827 (`db0cfc2`, 2026-09-03, which lands *before* #1778) deleted `mlx_lm.generate._left_pad_prompts`, and `scheduler._install_chunked_prefill` imports it unconditionally. Chunked prefill would raise `ImportError` at install time. Fix: a local fallback (`[[0]*(L-len(p)) + p for p in prompts]`).
- **1 × `test_tokenizer_wrapper_has_optimized_detokenizer`**. mlx-lm's `TokenizerWrapper` no longer has `_detokenizer_class`. This only affects the test.

**Before the pin can actually be lifted:**
1. Fix the `_left_pad_prompts` import (above).
2. Run the suite **on the Studio** against the target mlx-lm (laptop `.venv` is mlx 0.32.2 / mlx-vlm 0.6.17, prod is 0.32.3 / 0.7.4), and update `scripts/fork/prod-pins.txt` in the same PR.
3. Run real-server checks on a hybrid model and on a sliding-window model (below), including T=0 byte-identical warm-vs-cold at ≥2K.
4. **mlx-lm #1911 (the 499000 leak fix) is still open.** The fork carries #127 (`recurrent_state_eval`) for it, and #127 works on both shapes (eval of the new state tolerates `None`/int leaves). Re-check #127 when #1911 lands, so the two do not double-evaluate.
5. Expect one-time cache losses at the lift. Memory-cache disk persistence (`save_prompt_cache` format changed in #1778: metadata `[info, metadata, classes]` → `[metadata, classes, scalars]`) cannot read old entries; they are skipped per entry, not crashed on. The system-KV SSD and `ssd_cache` formats do **not** change: both serialize legacy states.
6. Review the other ~70 mlx-lm commits between `f4f3b57` and the target for API drift outside the cache classes. #1827 was found only because a test hit it.

## 138. `patch: mllm-prefix-eviction` — hybrid prefixes survive publish and pressure; superseded turns are evicted first (ports of upstream #770 + #766)

**Files:** `vllm_mlx/memory_cache.py` (`_has_non_trimmable_layer`, `commit_prepared`, `_find_superseded_lru`, `_evict_lru`), `tests/test_fork_138_mllm_prefix_eviction.py` (new, 13), `tests/test_fork_invariants.py` (+2).

**Upstream:** waybarrios/vllm-mlx #770 ("do not evict strict-prefix entries of hybrid caches on store", open) and #766 ("prefer superseded prefixes over LRU when evicting", open, changes requested). Supersedes the stale ports #120/#121 on fork PR #39 (`patch/upstream-early-hybrid-vision`), which predate the `prepare_store`/`commit_prepared` split and no longer apply.

**Affected path:** only `MemoryAwarePrefixCache`. In production that cache is built on the **MLLM BatchedEngine path** alone (`mllm_scheduler` → `MLLMBatchGenerator.prefix_cache`, text-only requests; media requests never store or fetch, #56). The 19 text routes run `VLLM_MLX_BATCHED_SYSTEM_KV=1`, and `batched_system_kv.maybe_create` replaces the memory-aware cache there, so they are untouched. Deployed MLLM-path routes:
- **GLM-4.6V-Flash-4bit** and **Qwen3-VL-30B-A3B-8bit**: full-attention, all `KVCache` layers (trimmable). The #770 guard cannot fire. #766 changes the victim only under cache pressure (LRU or #48 relief via `_pressure_drop_lru`), and only when a shorter entry is resident beside its extension. Completion stores use `evict_prefixes=True`, so that case is rare here (a shorter key stored after a longer one: retry, edit, branch).
- **Qwen3.8-Flash-Next-REAP-288-4bit** (qwen4_exp, hybrid GDN, MLLM path, no `--text-only`): hybrid entries are published through `_publish_prefill_checkpoint`, which already passes `evict_prefixes=False`. So #770 is defense in depth here: the one remaining hybrid `evict_prefixes=True` store (the interleaved-prefill `_store_prefix_snapshot` with a zero think suffix) usually re-publishes an existing exact key and returns early. Because nothing proactively deletes hybrid prefixes, superseded turns pile up. That makes #766 the live change on this route under pressure. Its hit-side benefit is unmeasured.

Verdict: **low priority**. Both changes are correct, but no deployed route has a measured loss that they fix.

**Fix:**
- **#770, in `commit_prepared`, not `store()`:** when the new entry has any non-trimmable layer, the proactive strict-prefix eviction is skipped. Upstream guards `store()`, but on the fork the MLLM path publishes via `prepare_store` + `commit_prepared`. Putting the guard there covers every publish path, including the default `evict_prefixes=True`. LRU eviction under the memory limit is unchanged.
- **#766 with the review blocker fixed:** `_evict_lru` first evicts, in LRU order, an entry `K` that a resident strict extension `E` supersedes. Otherwise it pops the LRU entry, as before. Upstream treats every extension as a substitute. Thump604's review shows that is wrong for hybrids: `fetch()` refuses to rewind a non-trimmable `E`, so a sibling branch below `E` can only hit `K`. The fork's eligibility rule:
  - if `E` is trimmable, `K` is superseded (LCP/supersequence trims `E` back);
  - if `E` is hybrid, `K` is superseded only if `E` was used **more recently** than `K`. A dead conversation turn goes first. A shared system prefix refreshed after its extension falls back to plain LRU.
  - The eviction log line now reads `[lru_evict:superseded|lru]`.

**Verification:**
- **Unit:** 13 tests in the new file: upstream #770's 4 tests and #766's test, ported; the reviewer's regression (`S`, `S+A`, refresh `S`, pressure, then `S+B` still fetches `S`); the hybrid dead turn goes first; a trimmable prefix is preferred even when fresher; the victim is spilled to SSD and logged as superseded; the pressure-relief hook uses the same order; the guard holds through `commit_prepared`. Plus 2 fork invariants (guard in `commit_prepared`; recency guard).
- **Mutation-checked:** dropping the #770 guard fails 4; plain LRU fails 5; upstream's any-extension rule (no recency guard) fails 1 (+1 invariant); recency-only (no trimmable shortcut) fails 2.
- **Suite:** full mocked suite 4527 passed, 31 skipped.
- **Studio check, 2026-10-14** (merged as fork PR #73 after rebasing onto `9a939f8b`; spare port, isolated HOME, T=0):
  - *GLM-4.6V (attention-only), `--cache-memory-mb` pressure, two conversations interleaved:* a no-op, as expected. Storing turn N+1 already proactively evicts turn N, because the trimmable longer entry serves everything N could, so superseded turns never accumulate and #766 has nothing to choose (one ~57 MB entry per conversation; the return turn A3 hit 1475/1491; 0 `superseded` evictions logged). The #142 image e2e on the branch: 9/9.
  - *Qwen3.5-4B (hybrid, MLLM path):* old and new identical. The template re-renders turn 1, so turn 2 never strictly extends turn 1 and the exempted prefix eviction never fires (re-ask of turn 1 1544/1544 on both).
  - Net: no regression and no change on any deployed attention-only route. The effect is confined to hybrid MLLM routes whose prompts form strict prefix chains (REAP-288 / qwen4_exp, not loadable beside the HA 35B; unmeasured).

## 144. `patch: truncated-model-think` — a cut-off `<think>` the model opened is reasoning on non-stream paths too

**Files:** `vllm_mlx/reasoning/qwen3_parser.py` (`extract_reasoning` guard), `tests/test_fork_invariants.py` (+1), `tests/test_reasoning_parser.py` (2 upstream assertions flipped to fork semantics).

**Bug** (found 2026-10-14 verifying the critical paths): Qwen3-14B-6bit is accounting-sro's email classifier route, called non-stream. Its template does not open `<think>`; the model writes it as its first output. A reply cut off by `max_tokens` before `</think>` came back as `content='<think>\nOkay, so I need…'` with no reasoning, while streaming the same request reported it as reasoning. `Qwen3ReasoningParser` returned "no end token → pure content" before the base class could see the start tag. #121 had only exempted the template-opened (implicit) case.

**Fix:** that early return now applies only when the output does not *begin* with `<think>`. An unclosed `<think>` that opens the output is reasoning (`content=None`), matching streaming. A `<think>` merely mentioned mid-answer is still content.

**Upstream:** upstream's own tests pin the old behaviour ("missing end tag means no reasoning"); two of them are flipped here.

**Verification:** mocked suite 4748 passed; `test_144_*` invariant (truncated, leading whitespace, mid-answer mention, complete and plain outputs unchanged); mutation (old guard back) fails it. Live check on the 14B route after deploy: see the infra deploy row.

## 145. `patch: harmony-system-block` — a caller system message no longer replaces gpt-oss's harmony system block

**Files:** `vllm_mlx/utils/harmony_render.py` (`render_messages`), `tests/test_harmony_render.py` (+2), `tests/test_fork_invariants.py` (+1).

**Symptom.** About a third of gpt-oss-20b tool calls failed in production. On a 24-prompt, 4-tool T=0 A/B through the real server, prod got 16/24. The forced (`tool_choice="required"`) half was the worst at 4–6/12. Failed calls came back as content like `assistantfunctions.create_event`.

**Cause.** `render_messages` (upstream #581) rendered a caller `system` message *as* the harmony system block. That threw away `SystemContent`: the `Reasoning:` effort line and the channel rules (`# Valid channels: …`, "Calls to these tools must go to the commentary channel: 'functions'"). Forced tool choice injects a system message on every request (`_apply_forced_tool_choice`), so those requests always ran without the rules. Raw output then showed `<|channel|>functions.get_weather` with no `commentary to=`, so no call was parsed. The same path silently ignored `reasoning_effort` whenever a system prompt was present. Separately, an explicit `developer` message replaced the tool schema.

**Fix.** The system block is always harmony's own `SystemContent` (with the reasoning effort), and a caller system message becomes its `model_identity`. Explicit developer text becomes the developer block's `# Instructions`, next to the tools.

**Why not OpenAI's mapping.** The first cut moved the system text into developer `# Instructions`, which is the canonical mapping. That keeps harmony's default "You are ChatGPT" identity, and next to a caller "You are a terse assistant…" the model looped at T=0 ("The system says we are ChatGPT." × N) and never answered.

**Verification.** Studio spare port, exact route cmd+env, mlx 0.32.4 stack:
- Tool A/B: **forced 12/12** (was 4–6), 23/24 overall with #146 (prod 16/24).
- `live_route_smoke` 7/7. Its chat budget went 48 → 160 because gpt-oss now always gets `Reasoning: medium`, as the no-system path already did, and spends about 40–100 tokens reasoning.
- Long-system-prompt chat answers in 99 tokens.
- Suite 4773 passed.

**Upstream:** `harmony_render.py` is upstream's file; this is a fork divergence pinned by `test_145_*`.

## 146. `patch: harmony-header-variants` — two gpt-oss header forms of a well-formed call parse as tool calls

**Files:** `vllm_mlx/tool_parsers/harmony_tool_parser.py` (`_COMMENTARY_BLOCK_PATTERN`), `tests/test_harmony_parsers.py` (+3), `tests/test_fork_invariants.py` (+1).

**Why.** With #145 in place, the remaining `auto` failures captured raw were complete, valid calls in two header forms the pattern rejected:
- `…commentary to=functions.search_files code<|message|>{…}`: a bare content type, which is valid harmony.
- `…commentary to=functions.create_event<|channel|>commentary <|constrain|>json<|message|>{…}`: a repeated channel.

Both now match. The bare content type needs whitespace before it, so a name followed directly by `<|message|>` can't be split by backtracking (there's a test for this). Streaming completes calls through the same `extract_tool_calls`, so it's covered too.

**Left open.** One prompt of the 24 (`auto`, "What's the weather in Oslo?") produces no output at all after the analysis channel. Nothing to parse.

**Upstream:** `harmony_tool_parser.py` was byte-identical to upstream until this patch; pinned by `test_146_*`.

## 147. `patch: muse-glimmer-parsers` — ATEM reasoning + tool-call parsers for Muse Glimmer (port of upstream #812)

**Files:** `vllm_mlx/reasoning/muse_glimmer_parser.py` (new), `vllm_mlx/tool_parsers/muse_glimmer_tool_parser.py` (new), both `__init__.py` registries, `vllm_mlx/tool_parsers/abstract_tool_parser.py` (`TOOL_MARKUP_IN_REASONING`), `vllm_mlx/server.py` (reserved tool-name check, reasoning→content redirect gate), tests from the upstream PR.

**Why:** Meta's Muse-Glimmer-30B (`muse_glimmer`, dense 29.6B, Apache-2.0; mlx-lm support already inside our pin) addresses every assistant message to a recipient: `to=self` is reasoning, `to=user` the answer, `to=<tool>` a call (`<atem:invoke>`). Without parsers the channel markup leaks into `content` and tool calls are never recognised.

**What:** squashed net diff of waybarrios/vllm-mlx#812 (head `27792ee2`, still open upstream) onto fork main. Tool names `self`/`user` are rejected with 400 (they would collide with the reserved channels). `ToolParser.TOOL_MARKUP_IN_REASONING` defaults to `True`, so every existing parser keeps the reasoning→content redirect; the ATEM parser opts out, so an example call inside reasoning is never treated as a call.

**Upstream:** drop on the rebase that brings #812 in.

**Verification:** suite 4822 passed (one flaky `test_client_acceptance_runner` case, green in isolation on main and branch). Studio spare port, `mlx-community/Muse-Glimmer-30B-4bit`, `--text-only --continuous-batching`: smoke 7/7 (plain answer + reasoning split, non-stream and streamed tool call, tool-result round trip, Slovak, reserved name 400, no markup leaks). **Known gap:** system-KV does not serve a 5.2K-token shared system prompt on this model (cold 30.2 s / warm 29.9 s); prefixes past the 2048-token sliding window are not restored. Speed (cold, 512 tokens): decode 28.7 / 27.4 / 25.6 tok/s at ~0.8K / 5.4K / 21K context, prefill ~205 tok/s, peak Metal 17.9 GB.

## 148. `patch: detach-release-snapshot` — a stored prefix-cache snapshot no longer pins a second copy until GC (port of upstream #842) — **RETIRED (in base as of `3c228769`)**

> **Status (2026-11-10 rebase, recorded 2026-11-13): RETIRED.** Upstream #842 merged 2026-10-26 as `43831784` and is in the `3c228769` base; the rebase absorbed the `memory_cache.py` change. The fork commit (`5ac419d8`) now only adds this section and `scripts/fork/e2e_detach_release.py`, which stays as a regression check.

**Files:** `vllm_mlx/memory_cache.py` (`_detach_cache_for_storage`), `tests/test_memory_cache.py` (+1, from the PR), `scripts/fork/e2e_detach_release.py` (new).

**Cause.** `_detach_container` recurses through its own closure cell, a reference cycle, and through `_detach` that cycle also reaches `eval_targets`, the list of every array the call just copied. So each `prepare_store()` / `clone_for_replay()` left the whole snapshot reachable from garbage: after the entry was evicted, cleared or the replay clone dropped, the arrays stayed allocated until the next full cyclic GC pass. On the fleet this is the MLLM path (`MemoryAwarePrefixCache`, both vision routes); the text routes use `batched_system_kv.py` and never call it. It also inflates the resting memory that #48/#60 relief and #52 admission measure.

**Fix.** Upstream's PR verbatim (open, head `00d38e83`): the root call empties `eval_targets` in a `finally`. The small closure cycle remains until GC but no longer reaches any array; `git diff -w` is 10 lines. The four self-recursive closures in `scheduler.py` (`_matches`, `_bound`, `_mirror`, `_offset_of`) were checked: they capture no arrays, so they are not the same bug.

**Verification:**
- **Red then green:** upstream's `test_detached_snapshot_is_freed_without_a_gc_pass` (real MLX, automatic GC off) fails without the fix and passes with it.
- **Real server A/B** on the Studio (prod venv, spare port 8781, own HOME, `mlx-community/GLM-4.6V-Flash-4bit`, 4 image conversations × 2 turns with ~5K words of system text each, then `DELETE /v1/cache/prefix`; `scripts/fork/e2e_detach_release.py`). Active Metal memory, baseline → cache full → after clear: **control** (main `c2aac756`) 7.12 → 9.38 → **7.75 GB (+0.63)**; **fix** 7.09 → 9.38 → **7.20 GB (+0.11)**. The +0.11 GB residual is the same on both trees with small entries (no leak visible there: 9 entries were only ~0.24 GB), so it is unrelated. The control's leak is partial because ordinary GC passes during the run collected some of the cycles.

**Upstreaming:** upstream PR #842. Drop this patch on the rebase that brings it in; keep the e2e script.

## 149. `patch: grown-store-owns-its-delta` — a grown bag entry no longer pins the finished row's whole buffer

**Files:** `vllm_mlx/batched_system_kv.py` (`_detached`, `_build_snapshot` delta slices, `_segments_upto` boundary slices), `tests/test_fork_invariants.py` (+1), `scripts/fork/e2e_solo_guard_deep_chunk.py` (new; shared with #150).

**Found 2026-10-25 investigating infra issue #847** (the 2026-10-23 Metal OOM at 68.8K on Qwen3.8-27B-4bit, single seat). The route log showed the process climbing ~5 GB per agent turn to 51–54 GB and staying there between turns, with the bag holding one to three entries. A spare-port replay of the shape (one chain, 66K → 71K in 400-token turns, `scripts/fork/e2e_solo_guard_deep_chunk.py`) reproduced it: **active 45–49 GB between turns with ONE 5.5 GB entry resident, nothing running, no ladder, MLX cache 0, SSD queue empty**, flat through 18 idle seconds. A cyclic-GC pass freed nothing; an object-graph walk from the scheduler, the engine core and the bag reached 22–25 GB of arrays (15.1 GB weights + the entries) against 42–44 GB active. The remaining ~20 GB was Metal memory held by no Python-visible array bytes.

**Cause: mx slices are views.** Measured on mlx 0.32.4 (and 0.32.3): a 0.8 MB tail slice of a 41 MB array keeps the whole 41 MB allocated after the source is dropped; `mx.contiguous(view)`, `mx.array(view)`, a one-element `mx.concatenate` and `astype` to the same dtype all keep aliasing. Only an arithmetic op allocates fresh storage. #37's grow-on-hit store kept the grown delta as `k[..., prefix_len:, :]` — "one O(delta) evaluated slice of the finished row" — so each delta entry pinned the finished row's **entire** KV buffer: 4.3 GB at 66K, and two stores per turn (prompt-boundary + finish) each pinned a different generation of it. Entry accounting (`nbytes` of the view) saw 0.67 GB. Evicting such an entry freed its view, not the buffer the other delta of the same turn still held; only watermark relief, which evicts several at once, ever dropped the plateau (run 1: 51.6 → 28 GB at one relief pass). This is the memory #103 called "unaccounted", measured and named.

**Fix.** `_detached(a) = a + 0` (dtype restored if the op promoted it) on the two store-side slices: the grown delta in `_build_snapshot` and the boundary segment in `_segments_upto`. Same idiom upstream uses in `memory_cache._detach` (#148's file). Restore-side slices (`_slice_segments`) stay views: the generator copies them into the batch on insert and nothing long-lived holds them. Full-state (non-grown) stores are offset-sliced views of the generator's buffer and keep ≤ one step of over-allocation; unchanged.

**Verification:**
- **Red then green:** `test_149_a_grown_store_does_not_pin_the_finished_row` (real MLX): a 900-token row of 134 MB, a 100-token grown delta stored, row dropped — the unpatched bag retains 134,217,776 of 134,217,784 bytes; patched, under 40 %.
- **Real server (Studio, prod venv, spare port 8781, exact route cmd + env, scratch SSD dir):** see the table under #150 — resting active between turns on the base tree 45–49 GB with 1–3 entries; patched: **27.0–27.8 GB with 3 entries resident** across 14 turns at 66–71K (bag 16.5–17.5 GB nominal; shared segments are counted once per entry), no pressure eviction in the whole run (the base tree needed two), and the same 2,533-token deep turn at 74K peaked at 42.7 GB instead of 60.5 GB.
- Suite: 4848 passed / 32 skipped / 56 deselected.

**Upstreaming:** fork-owned (`feat/batched-system-kv` series). Note for the SimpleEngine tier: `system_kv.py` has no grown-delta path; its checkpoint slices (`k[..., :p, :]`) are restore-side.

## 150. `patch: solo-guard-prices-restore-and-scores` — the solo guard prices the lazy restore it admits and a context-proportional chunk transient

**Files:** `vllm_mlx/batched_system_kv.py` (`_attention_geometry`, `_probe_score_bytes_per_pair`, `chunk_transient_bytes`, `solo_prefill_verdict(extra_bytes, detail)`, the `_schedule_waiting` hook, gate 4), `tests/test_fork_invariants.py` (+6), `scripts/fork/e2e_solo_guard_deep_chunk.py`.

**The 10-23 step, priced.** `scheduler._schedule_waiting` runs `solo_prefill_verdict` (#105) *before* `materialize_pending_restore` (#106). #105's design note says "a restored prefix is already resident (inside `active`)" — true for the eager restore it was written against, false since `VLLM_MLX_BATCHED_LAZY_RESTORE=1` was armed next to it on 2026-09-21: the restore is built right after the verdict. And `TRANSIENT_MB=8192` was calibrated at shallow context (+6.7 GB, 2026-09-16), but on this model (`head_dim` 256, 24 query heads) prefill attention is not served by mlx's fused kernel and materialises its score matrix: **24 × chunk × context × 2 B** — 4.5 GB for 1,356 tokens at 68.8K, 6.8 GB for a 2,048 chunk at 69K, 15.6 GB at 140K (the 09-15 ladder's `active 32.3 / peak 47.9`). The guard projected 51.7 + 0.1 + 8.6 = 60.4 GB < 61.2 → admitted untouched; the step needed 51.7 + 4.6 (restore) + 4.5 (scores) + ~0.8 ≈ 61.6 GB against a wall that both the 09-15 and the 10-23 OOMs put at ~62 GB (peak 62.0/62.1 right before each). Gate 4 (#106, co-batch) already added `restore_bytes`; the solo path did not.

**Fix.**
- The hook passes `extra_bytes` = the pending restore (`restore_bytes(cached_tokens)` for `system_kv_pending`; a fresh `peek` for a `miss`, which #131 may re-match at admission) + the chunk's attention scores, and a `detail` string for the log.
- `chunk_transient_bytes(remaining, prompt_tokens, step)` = `heads × min(remaining, prefill_step_size) × prompt_tokens × bytes_per_pair`. The coefficient is **probed once per process** on the model's own geometry (`_attention_geometry`: `num_attention_heads` / `num_key_value_heads` / `head_dim` from the mlx-lm `ModelArgs`, `text_config` first; a 1024×8192 SDPA call, peak−active ÷ pairs): ~2 on an unfused path, 0 where the fused kernel serves it (head_dim ≤ 128 measured 0). `VLLM_MLX_BATCHED_SCORE_BYTES_PER_PAIR` overrides (0 disables), `VLLM_MLX_BATCHED_ATTN_GEOMETRY=heads,kv,dim` overrides detection; unknown geometry → term 0, i.e. the old behaviour. Probed only when a guard is armed. `TRANSIENT_MB` stays as the fixed remainder (GDN chunk state, logits).
- Gate 4 adds the same term for the new row's first chunk.
- A make-room pass now logs its arithmetic at INFO (`solo guard made room: … + X GB restore + Y GB attention scores at N ctx … shed K entries`).
- `/v1/status` → `cache.attn_score_bytes_per_pair`, `cache.attn_geometry`.

**Config:** none required on the armed route (the 27B-4bit keeps `SOLO_TRANSIENT_MB=8192` as the fixed part). The 8-bit sibling and every other text route still run without the #105/#106 rails; arming them is a config decision (infra).

**Verification:**
- **Red then green:** 6 tests, red with `vllm_mlx/` at `39d7aeeb`: the lazy restore is priced and shed for (the exact 10-23 arithmetic in the mocked scale: 56 would pass, 106 > 95 with the restore → one entry shed → admitted); the term scales with chunk × context and is capped by the prefill step; the solo guard sheds for a 100-token chunk at the end of a 10K chain but not on a short prompt; gate 4 gets the term; geometry from `text_config` / flat args / env, unknown → 0; the probe predicts a differently shaped SDPA call within 25 % at head_dim 256 and reads 0 at 128.
- **Laptop microbench** (`/tmp/oom-68k-work/sdpa_bench.py`, mlx 0.32.3 vs 0.32.4, 24/4/256): 1356×68846 → 4.50 / 4.48 GB; 2048×68846 → 6.82 / 6.79 GB. The dependency bump did not change the transient.
- **Real server (Studio, spare port, exact route cmd + env):**

| Run | Tree | Chain | Resting active between turns | Deep turn | Peak | Outcome |
|---|---|---|---|---|---|---|
| 1 | base `39d7aeeb` | 45K → 50.5K, 4 s gaps | 45–52 GB, 1 entry | 1,902 tok @ 50.5K | 56.7 GB | held |
| A | base | 66K → 71.5K, 0.5 s gaps | 45–49 GB, 1–3 entries | 2,533 tok @ 74K | 60.5 GB (+15 from 45.6) | held — from the 49 GB state two turns earlier it dies |
| B | #149 + #150 | same as A | **27.0–27.8 GB, 3 entries** | 2,533 tok @ 74K | **42.7 GB** (+15 from 27.8) | held; T=0 answer byte-identical to run A (`46a804b8…`); 0 pressure evictions, 0 relief passes needed |

- Suite: 4848 passed / 32 skipped / 56 deselected.
- **Guard wiring live** (spare port, `VLLM_MLX_BATCHED_SOLO_CEILING_PCT=45` to force it, 20K chain): every turn logged `solo guard made room: 390 tokens need ≈ 10.4 GB (64.0 KB/tok + 8192 MB transient + 1.5 GB restore + 0.3 GB attention scores at 20522 ctx) on top of 19.6 GB active > 45% … shed 1 entries`; the 2,053-token deep turn priced 12.3 GB (2.0 GB scores at 24104 ctx — the probe read 1.69 B/pair on this process), shed the bag and was rejected with the #104 503 (`solo_rejections` 1, `generation_recoveries` 0). At the deployed 95% ceiling and with #149 in place neither path fires in the 66K replay (run B).

**Upstreaming:** fork-owned.

## 151. `patch: atomic-prefix-cache-save` — saving the disk prefix cache no longer overwrites entries it has not read yet

**Files:** `vllm_mlx/memory_cache.py` (`save_to_disk`, `_CACHE_PERSIST_VERSION` 4 → 5), `tests/test_fork_invariants.py`, `tests/test_memory_cache.py`.

**Bug.** `load_from_disk` restores entries as lazy mlx arrays backed by `entry_N.safetensors`, mlx reads them by path and offset, and `save_prompt_cache` truncates in place. LRU order moves a hit entry to another slot, so `save_to_disk` could overwrite a file before the entry backed by it had been read. A smaller replacement fails the read: `[cache_persist] failed to save entry N: [read] Unable to read from file.`, 4 times on `Qwen3-VL-30B` between 10-17 and 10-29, each losing an entry. A same-size or larger replacement raises nothing and stores the other entry's bytes under this entry's tokens. The silent case is shown through the real save/load path in the test; it was not observed on a live route, because nothing on the route would log it. Only the MLLM (vision) cache uses this path. Upstream `3af7d7d6` has the same save/load shape.

**Fix.** Every entry goes to `entry_N.tmp.safetensors` / `entry_N_tokens.tmp.bin` first, which also materialises the arrays, so no lazy reference to the old files survives into the live process. Then `index.json` is removed, the files are renamed, and the index is written via its own rename. A crash mid-swap loads nothing instead of pairing one entry's KV with another's tokens; leftovers are removed at the start of the next save. The persist version bump discards existing saves, since any of them may hold swapped bytes: vision prefix caches start cold once.

**Verification:** 2 tests in `test_fork_invariants.py`, red before the fix (`assert 2.0 == 1.0`: entry A read back entry B's value, no error). Upstream's version-mismatch test updated for the bump.

**Upstreaming:** candidate; same bug upstream.

## 152. `patch: anthropic-stream-stop-reason` — streaming `/v1/messages` reports `max_tokens` and `input_tokens` (port of upstream PR #861) — **RETIRED 2026-11-29** into upstream `93d58b1f` (#861 merged; same code, upstream tests kept)

**Files:** `vllm_mlx/server.py` (`_stream_anthropic_messages`), `tests/test_server.py`.

Streaming hard-coded `end_turn`/`tool_use` and never reported `input_tokens`, so a client could not tell a truncated answer from a finished one. It now uses `_convert_anthropic_stop_reason`, like the non-streaming path, and includes `input_tokens` in `message_delta`. Code and test taken from the PR; drop this patch when it merges.

## 153. `patch: reconcile-every-generated-span` — #139 holds past the turn after the split

**Files:** `vllm_mlx/batched_system_kv.py` (entry `gen_spans`, `_insert_entry_locked`, `reconcile_generated`), `tests/test_fork_invariants.py`.

**Bug.** #139 only knew an entry's newest generated span, but the client re-renders every earlier parallel-call turn. Field trace on `Qwen3.8-27B-8bit`, 2026-11-01 07:00–07:01: turn N spliced at split 8243, and the adjacent turn N+1, with 253 new tokens, restored at 8179 and re-prefilled 3,895. The same repeat on 10-30 re-prefilled 24,238 on a prompt about 2.9K longer. That is what kept issue #75 open after #139.

**Fix.** Entries keep sorted `gen_spans`; absorbing a prefix chain carries its spans forward, including through the prompt-boundary store. `reconcile_generated` repeats for each span the prompt splits at, and donor ties go to the longest chain, or a stale shorter entry with the same split would stop the splice early. Spans live in RAM only: after an SSD promote the first re-render still misses, as it did before.

**Verification:** 2 new `test_139_*` tests plus a `gen_spans` assertion, red before the fix. Mutation check: dropping the span carry, the tie-break, or the per-span loop each fails a test.

## 154. `patch: media-digest-short-base64` — a small inline image keeps its content digest

**Files:** `vllm_mlx/mllm_media_key.py` (`image_digest`), `tests/test_fork_invariants.py`, `scripts/fork/e2e_persist_round_trip.py` (new), `scripts/fork/e2e_invalid_schema.py` (new), `scripts/fork/e2e_reconcile_generated.py`.

**Bug.** `image_digest` probes `Path(image).is_file()` for strings under 4096 chars, and past the filename limit that raises `ENAMETOOLONG`, which landed in the read-failure branch. An inline base64 image of 255–4095 chars, meaning under about 3 KB encoded, had no digest, so #142 silently skipped it: no store, no hit, no log line, and always a clean answer. Real photos are longer and were never affected. It does not explain GLM's empty disk cache on probe-only days: the probe and smoke images (96/224 px) make prompts that are very likely under the 128-token `min_prefix_tokens` floor, and the deployed fix still logged `nothing to save` after the smoke. Found when a persistence round trip stored nothing at 640px and worked at 768px.

**Fix.** A failed path probe means "not a path", so the string is hashed as content. A read failure on a real file still returns no digest.

**Verification:** `test_154_*`, red at 300/1500/4095 chars before the fix.

**Real-server check of #151/#153 (Studio prod venv, spare ports, off the live routes):** `e2e_persist_round_trip.py` 13/13 on GLM-4.6V-Flash: three server runs, entries saved and loaded back, reused at 1112/1113 tokens, every image answers its own colour. It cannot force the corrupting order, which needs an entry moved to the LRU end unread, so `test_151_*` carries that case. `e2e_reconcile_generated.py` with a third tool-loop turn: `splices=2`, turn 3 restored 1289/1289 against 1260 in control. `e2e_media_prefix_cache.py` 9/9. `e2e_invalid_schema.py` on the 9B route: 422 for the bad schema, co-batched peer 200. 9B route smoke 7/7.

## 155. `patch: responses-parse-raw-text` — non-streaming `/v1/responses` keeps gpt-oss tool calls

**Files:** `vllm_mlx/server.py` (`_run_responses_request`), `tests/test_fork_invariants.py`.

**Bug.** #72 moved the chat and Anthropic paths onto `_parse_source_text(output)` (the pre-clean `raw_text`), but `_run_responses_request` still handed `output.text` to the tool and reasoning parsers. For harmony, `clean_output_text` has already removed the `<|channel|>commentary to=functions.X…<|message|>` header there, so every non-streaming gpt-oss call came back as text: `Need the file.{"path": "/etc/hosts"}`, no `function_call` item (upstream issue #859's symptom). Streaming `/v1/responses` was fine, it parses the raw accumulation. Found in the 2026-11-10 upstream review; upstream's open PR #867 still has `output.text` on this line. Latent on the fleet: the gpt-oss route log shows only `/v1/chat/completions` traffic.

**Fix.** Both parser calls read `_parse_source_text(output)`. Content is still cleaned downstream, as on the chat paths.

**Verification:** `test_155_*` (TestClient `/v1/responses` with a mocked engine returning a real `GenerationOutput` with cleaned `text` + `raw_text`), red before the fix.

**Upstreaming:** candidate, same line upstream.

## 156. `patch: harmony-recipient-first` — a call with the recipient before the channel is a tool call

**Files:** `vllm_mlx/tool_parsers/harmony_tool_parser.py` (`_COMMENTARY_BLOCK_PATTERN`, named groups), `tests/test_fork_invariants.py`.

**Bug.** Harmony allows the recipient in the role header: `<|start|>assistant to=functions.X<|channel|>commentary json<|message|>…`. openai-harmony's `render_conversation` uses exactly that form for earlier assistant calls, so every multi-turn gpt-oss prompt (#75) shows the model this form. The #146 pattern only took the recipient after the channel; on this input it returned `tool_calls=None, content='assistant {"city":"Paris"}'` on every endpoint (streaming completes calls through the same `extract_tool_calls`). Not yet seen in captured prod output; how often it happens is unmeasured.

**Fix.** A second header alternative: an optional `<|start|>assistant`, then `to=functions.X<|channel|>commentary`, then the shared content-type / message / terminator tail. The optional start also covers a call that is the first generated message (` to=functions.X<|channel|>…`, with `<|start|>assistant` in the prompt), which upstream's open #867 misses.

**Verification:** `test_156_*`: 3 header forms through the parser plus an analysis→call output through `_extract_reasoning_and_tool_calls`; all red before. The #146 and #124 harmony tests still pass.

**Upstreaming:** fold into #867's review (the first-message form is the gap there).

## 157. `fix(mllm): audio-is-media-inline` — the chunked-prefill inline loop treats audio as media

**Files:** `vllm_mlx/mllm_batch_generator.py` (`install_chunked_prefill_mllm` short-request loop), `tests/test_fork_invariants.py`.

**Bug.** #55 moved two text-only selection filters onto `has_media`; the third, which inlines short pending requests during a long chunked prefill, kept `if r.images or r.videos: continue`. An audio request could be inlined through the text-only prefill and lose its audio. Upstream fixed the same site in #728 (merged after `3af7d7d6`). Latent: no live vision route takes audio.

**Fix.** `if r.has_media: continue`.

**Verification:** `test_157_no_text_only_filter_ignores_audio`, a source scan for any `X.images and/or X.videos:` test that never looks at audio. It flags exactly this line on the old tree. Driving the closure model-free costs more than the pin is worth.

## 158. `patch: tool-result-call-order` — parallel tool results reach the template in the order of their calls (port of oMLX #5012)

**Files:** `vllm_mlx/api/tool_result_order.py` (new, fork-owned), `vllm_mlx/server.py` (`_prepare_chat_messages`, `create_response`: one call each), `tests/test_tool_result_order.py` (new, 12), `tests/test_fork_invariants.py` (+2).

**Bug.** An agent that runs tool calls in parallel returns the results in the order they finished, each with its own id (Claude Code does this for `Read`/`Grep`/`Glob`). `anthropic_adapter._convert_message` appends `tool_result` blocks in source order and nothing later sorts them. Qwen templates render a result as a `<tool_response>` body without the id, and non-native routes rewrite it to `[Tool Result (id)]` user text, so the model pairs results with calls by position: two swapped results are each attributed to the other call. Found by reading oMLX #5012 (its issue #4999 has the two-file repro); not observed in captured prod traffic, frequency unmeasured.

**Fix.** `order_tool_results` puts every run of two or more consecutive `role="tool"` messages into the order of the `tool_calls` of the nearest earlier assistant turn(s). It steps over user/system messages between the calls and the run (an Anthropic user turn with text beside its results converts to a user message followed by the results) and never crosses another tool run. Results with an unknown or empty id follow the matched ones in arrival order. Messages are only moved; the input list is returned as is when nothing moves. It runs at the top of `_prepare_chat_messages` (chat completions and `/v1/messages`) and before `/v1/responses`' own `extract_multimodal_content`, in both cases before the conversion that drops ids on non-native routes. `VLLM_MLX_TOOL_RESULT_ORDER=0` turns it off.

**Cache effect.** The order is a pure function of the request, so a conversation renders the same prompt on every turn and prefix reuse holds. A conversation that was in flight across the deploy and has an out-of-order run in its history misses once from that run on.

**Verification:** 12 unit tests (swapped pair, already ordered / single / no calls returns the same list, unknown ids, two runs, text turn + call turns, pydantic messages, the env switch, the Claude Code shape through `anthropic_to_openai` with and without user text); `test_158_*` pin both call sites, native, non-native and MLLM. `test_158_prepare_*` is red with the switch off. Real server (`scripts/fork/e2e_tool_result_order.py`, Studio prod venv, Qwen3.5-4B-4bit hybrid, spare port, T=0): two parallel `read_file` results sent back b-before-a. Switch off: both `/v1/chat/completions` and `/v1/messages` answer `a=BANANA-7731; b=APPLE-2048` (the bug, reproduced). Armed: both answer `a=APPLE-2048; b=BANANA-7731`; no traceback in either log.

**Upstreaming:** candidate PR to waybarrios (the adapter has the same source-order append).

## 159. `patch: mllm-drafter-qwen` — the external MTP drafter runs on Qwen targets, fails loudly, and survives the thinking budget

**Files:** `vllm_mlx/mllm_batch_generator.py` (`install_mtp_mllm`), `vllm_mlx/constrained/thinking_processor.py` (`speculation_mask_ids`), `tests/test_mllm_drafter_159.py`, `tests/test_fork_invariants.py`.

**Context.** 2026-11-16 bench of `mlx-community/Qwen3.8-27B-MTP-8bit` (drafter head, block size 3) against the 27B-8bit: raw mlx-vlm 0.7.12 gains +33-49% decode on the M1 Ultra, the fork's `--mllm --mllm-draft-model` route gained nothing. Three causes, all in the fork's drafter step.

**Bug 1 — the drafter never ran on Qwen.** The step built a shared-KV payload with mlx-vlm's `_mtp_shared_kv_from_prompt_cache`, which reads `layer.layer_type`. Only Gemma-style layers have it; on Qwen3.5 it raised `AttributeError` on every decode step (3,476 times in one run) and the step fell back to plain decode. mlx-vlm itself hands the Qwen drafter an empty dict, and that drafter deletes the argument. **Fix:** a target whose layers define no `layer_type` gets `{}` and the helper is not called; a target that has it still must produce a payload.

**Bug 2 — the failure was silent.** One WARNING per token, an `errors` counter, nothing else. **Fix:** after `_MTP_DISABLE_AFTER_ERRORS` (8) consecutive draft/verify failures the drafter is switched off for the process with one ERROR line (with traceback); `get_mtp_stats()` gains `disabled` / `disabled_reason`. A success resets the run.

**Bug 3 — the thinking budget switched speculation off.** Any logits processor on any row bypassed the step, and every thinking request carries the budget processor (measured: 3,197 bypassed steps vs 56 attempted). **Fix:** `ThinkingAwareLogitsProcessor.speculation_mask_ids(next_token)` says, read-only, what the processor would do to the position after `next_token`: `()` pass-through (IDLE/THINKING), the two control-token ids (CONTENT, or the token closes the reasoning), or `None` (inner processor, within 2 tokens of the budget or watchdog, forcing the close). The step drafts only when every processor on every row answers, masks the verify position accordingly, and takes a plain step on `None`. Processors without the method (DRY, structured output) bypass as before. Looked up on the type, so a proxy object cannot claim it.

**Latent bug fixed on the way.** After an accepted draft the next step's processors ran on a context without that draft token (the caller appends it later). Unreachable before, because processors bypassed the step. The verified token now rides in the skip state as `pending_token`.

**Verification:** `tests/test_mllm_drafter_159.py`, 58 tests. The main one compares token streams: 12 seeds x 4 budgets, a fake model whose logits depend on the whole history and that tries to reopen the reasoning right after every close, speculative stream == one-processor-call-per-position reference. Mutation-checked: each of 9 single-line reverts fails at least one test (the hybrid-cache branch of the sampled-reject pending token is the one line no test drives). Suite 5406 passed / 32 skipped / 30 deselected (baseline 5347 + 59). `test_159_mllm_drafter_guards_survive_a_rebase` pins the guards.

**Not yet verified:** no real-server run. The drafter weights are only on the Studio; the check is `--mllm --mllm-draft-model ... --mllm-draft-kind mtp` on a spare port with the production thinking budget, expecting `attempted` >> `bypass_counts.logits_processors` and `errors == 0`.

**Scope.** This makes the existing `--mllm` path work; it does not make it the right route. That path has no usable prefix cache for this model (99 s per 21K turn against 0.9 s on the text route) and decodes ~20% slower than the text route before any drafter. The drafter on the cached text path is separate work, gated on a Studio spike.

## 160. `patch: text-mtp-drafter` — external MTP drafter on the text path, where the cache works

**Files:** `vllm_mlx/text_mtp.py` (new, fork-owned), `vllm_mlx/scheduler.py` (one hook line in `_create_batch_generator`), `vllm_mlx/constrained/thinking_processor.py` (`speculation_plan`, `disable_feeds`), `tests/test_text_mtp_160.py`, `tests/test_fork_invariants.py`.

**What.** `VLLM_MLX_TEXT_MTP_DRAFTER=<repo>` arms a drafter head (`mlx-community/Qwen3.8-27B-MTP-8bit`, loaded through mlx-vlm) on the BatchedEngine text route. Each round the head proposes the next token(s) from the target's last hidden state and the target verifies them in one forward. `VLLM_MLX_TEXT_MTP_BLOCK` sets verified positions per round (default 2 = one draft). Off unless the env is set; nothing is patched in a process without it.

**Why here and not `--mllm` (#159).** That route has no usable prefix cache for this model (99 s per 21K turn against under 1 s) and decodes ~20% slower before any drafter.

**Design.**
- *Transactional rollback.* The verify forward records the GatedDeltaNet state after every position (`_recording_gdn_call`: mlx-lm's layer body with the recurrence stepped per position, projections still batched), so a partial accept selects a state. No snapshot copy, no target re-run. KV layers are trimmed. The fork's `--mllm` drafter replays a full target forward on every reject.
- *The cache never shows an unemitted token.* `GenerationBatch.next()` returns one token per call, so a round can leave the cache up to `block - 1` verified tokens ahead. `extract_cache`, `filter` and `extend` are wrapped to roll the cache (and the processor token context) back to the emitted position first. A finish by `max_tokens`, a stop token or a stop string therefore stores the state plain decoding would.
- *Processors.* The thinking-budget processor runs for real on the first verified position and reports the rest with `speculation_plan` (exact: the phase machine on a copy of its state). The accept walk stops where the processor would force a token. `note_generated` feeds are switched off for the request, since their one-token-lag bookkeeping does not hold with multi-token steps. **DRY** depends only on the token context (`speculation_context_pure`), so it is called with each drafted position's context; live traffic made this necessary (3,413 of 5,683 logged requests on the 27B-8bit route send DRY, and the first deploy bypassed all of them). Structured output still bypasses the round.
- *Single stream.* More than one row in the batch takes the plain step (counted).
- *Failure.* A failing round restores the cache from a zero-copy snapshot and takes the plain step; 8 consecutive failures disable the drafter with one ERROR line.

**Measured (M1 Ultra, 27B-8bit, mlx 0.32.4 / mlx-lm 0.32.2 / mlx-vlm 0.7.12; data in `reports/mtp-drafter-2026-11-16/`).**

Offline spike on the text model, 342 runs (`step2-text-spike/summary.txt`), one draft per round, cold drafter:

| Context | Greedy | Production sampler |
|---|---|---|
| short | +24..53% | +25..28% |
| 21K | +27..34% | +24..29% (one prose baseline stalled; excluded) |
| 62K | +11..15% | +4..13% |

Two and three drafts per round are no better at short context and worse at 62K. A drafter KV prefilled from prompt hidden states adds 3-8 points, but those states do not exist on a cache hit, so it is not built. **4-bit pair: a loss** (-6..-35%, one +13..15% cell): plain 4-bit decode is ~32 tok/s and the verify pass is not cheap enough. Keep it off the 4-bit route.

Real server, production text-route flags, spare port, one run each (`step3-patch160-real-server/`):

| Test | No drafter | Drafter | Change |
|---|---|---|---|
| code / prose, 600 tok | 19.0-19.3 | 20.9-22.7 | +10..18% |
| tool calls | 19.4 | 23.5-24.4 | +22..25% |
| decode at 21K | 17.2-17.5 | 20.8-22.1 | +22..26% |
| 21K warm turn / new conversation TTFT | 0.74 s / 0.60 s | 0.92 s / 0.60 s | cache hits kept |

Drafter counters for that run: 2,056 rounds, 78.5% accepted, 0 errors, 0 bypasses, 5 finish-time rollbacks.

**The server gets less than the spike** (+10..26% against +24..34%). Plain decoding overlaps host work with the next forward (`mx.async_eval`); a round blocks on the verify and the queued tokens are returned by host-only steps. Launching the next round while the queue drains should recover it. Not built.

**Correctness.**
- Spike, real model: every greedy run matched plain decoding token for token (300/300, 8-bit and 4-bit), and all 48 cache comparisons against a one-token-at-a-time run showed zero difference. A deliberately wrong rollback gives 0.24 relative difference and diverges at token 68.
- Real server: both T=0 answers identical to the no-drafter run.
- `tests/test_text_mtp_160.py`, 48 tests on mlx-lm's real `BatchGenerator` with a tiny random Qwen3.5 and an oracle drafter that is wrong every third draft: tokens and finish-time cache equal plain decoding for block 2/3/4, finish inside a round, stop token inside a round, thinking budgets 0/2/5/11/1000, a second request joining mid-round, DRY + thinking together, a drafter failing before and after the verify. Mutation-checked: 15 of 16 single-line breaks fail a test; the survivor (re-adding the verified positions to a non-positive `left_padding` counter) changes nothing observable.
- Suite 5455 passed / 32 skipped / 30 deselected.

**Not verified.** SSD-tier restore after a restart of a drafter-written entry (the store path is unchanged and the entry is the plain state, but it was not exercised). Concurrent load beyond the two-request unit test. A real agent session. Memory admission does not count the drafter (~0.5 GB weights; peak was 29.0 GB short and 39.1 GB at 62K in the spike).

**Rebase notes.** `_recording_gdn_call` copies mlx-lm 0.32.2's `GatedDeltaNet.__call__`; `test_160_recording_forward_matches_mlx_lm` fails if that layer changes. `test_160_text_mtp_is_hooked_and_guards_the_cache` pins the scheduler hook and the four wrapped methods.

## 161. `patch: text-mtp-round-overhead` — the text-path drafter stops paying 24 GPU round trips per round; rounds launch early

**Files:** `vllm_mlx/text_mtp.py`, `tests/test_text_mtp_160.py`.

**Why.** #160 gave +10..18% on text on the real server where the offline spike gave +25..28%. Measured cause, in order of size:

1. **A per-round cache-shape check that read one scalar per recurrent layer off the GPU** (`left_padding.max().item()`, 24 round trips on the 27B, ~6-8 ms per round). Its answer cannot change while one request decodes alone, so it is now asked once per request (`_BatchState.cache_ok`, cleared by `forget()`).
2. **Rounds did not overlap with emission.** A round is now *launched* (`mx.async_eval`) as soon as its first token is known and *completed* when its results are needed; the previous round's tokens are returned by host-only steps meanwhile. This is worth only ~2%: on a graph this size `async_eval` spends nearly all of the GPU time inside the submit call (70.0 ms launch, 1.6 ms wait per round), so there is little to overlap. Kept because it costs nothing and removes the end-of-request over-draft (below). `VLLM_MLX_TEXT_MTP_OVERLAP=0` restores the blocking launch for A/B.

**Also.** A round is capped to the tokens the request may still return, so a `max_tokens` finish no longer needs a rollback. `get_mtp_stats()` gains `ms_per_round` (`launch`, `wait`, `between_steps`, `step`) and `overlap`.

**Undo paths with a launched round.** `_sync` (before `extract_cache` / `filter` / `extend`) now has three cases: a launched round whose first token was not returned yet is discarded from a zero-copy snapshot (which also carries the previous round's recorded states); one whose first token is already out is completed and its accepted drafts dropped; accepted drafts still queued are rolled back as before. A completion that fails after its first token went out undoes the round and verifies that token alone, without the drafter.

**Measured (Studio, 27B-8bit, production flags, spare port; `reports/mtp-drafter-2026-11-16/step4-patch161/`).**

| Test | No drafter | #160 | #161 | vs no drafter |
|---|---|---|---|---|
| code / prose, 600 tok (5 runs) | 19.0-19.3 | 20.9-22.7 | 22.7-25.2 | +20..32% |
| tool calls (3 runs) | 19.4 | 23.5-24.4 | 25.1-25.9 | +30..33% |

Round: 72.7 ms in the step + 1.75 ms between steps, against an ideal of ~67 ms (body 2 positions 59.5, head+argmax 2.5, drafter forward+argmax 3.2, sampler 1.8, log-softmax 0.3). Under 10% left in overhead.

**Refuted in the same session (do not re-propose without new evidence).**
- *Two drafts per round on the server:* 20.4-24.3 tok/s, worse than one (acceptance 62%, round 97 ms).
- *Drafting with two concurrent requests.* Forward cost relative to a plain 1x1 step (55 ms): 1x2 = x1.12, 2x1 = x1.20, 2x2 = x1.83, 2x3 = x2.57, 4x1 = x2.12. The second position is +12% for one request and +53% for two, so with ~78% acceptance a drafted pair yields ~29 tok/s aggregate against 30 for plain batching (per-row ragged accept would reach ~32, +6%, for a lot of machinery). The `concurrent_batch` bypass is the right behaviour. Plain batching itself is good on 8-bit: 30 positions/s at B=2, 34 at B=4, against 18 single.
- *CPU parallelism / the drafter's head as the bottleneck:* the head is 2.5 ms and the drafter 3.2 ms; decode is the 59.5 ms body on the GPU.

**Correctness.** `scripts/fork/e2e_text_mtp.py` on this build: 7/7 (answers identical cold / warm / follow-up with and without the drafter; a drafter-written SSD entry restores after a restart). `tests/test_text_mtp_160.py` 60 tests: adds a stop-token sweep over ten positions with a check that it reaches all three undo paths, a failure after the forward inside a launch, the length-finish cap, overlap off. Mutation-checked: 17 of 17 single-line breaks fail a test. Suite 5467 passed / 32 skipped / 30 deselected.

**#161 verification on the deployed build (2026-11-17, fork `2afd9037`; data in `reports/mtp-drafter-2026-11-16/step5-verification/`).** This closes the "not verified" items of #160/#161.

- **Long context, drafter on vs off** (`scripts/fork/e2e_text_mtp_long_ctx.py`, spare port, production flags, T=0, 400 tokens each):

  | Context | Turn | No drafter | Drafter | Change | TTFT (both) | Text |
  |---|---|---|---|---|---|---|
  | 21K | cold | 17.1 tok/s | 23.0 | +35% | 100.4 s | identical |
  | 21K | warm follow-up | 17.3 | 22.9 | +32% | 0.6 s | identical |
  | 62K | cold | 14.8 | 20.3 | +37% | 252 s | identical |
  | 62K | warm follow-up | 15.0 | 19.8 | +32% | 1.0 s | identical |

  Acceptance was 93% on this code-heavy prompt (834 rounds, 0 errors, 88 ms per round at depth), so this is the favourable end; the offline spike's 62K prompts accepted ~80% and gained +4..15% before #161. Peak memory 42.1 GB with the drafter, 41.7 GB without.
- **Agent session on the live route** (`scripts/fork/live_agent_session.py`, through llama-swap): 12 turns of a tool loop to a correct finish; every follow-up turn a cache hit (TTFT 0.85-2.05 s at 8-9K context); all tool-call arguments valid JSON; decode 20.6-24.4 tok/s, mean 22.2.
- **Concurrent load on the live route** (`scripts/fork/live_concurrent_load.py`): three staggered waves of four T=0 requests (one with DRY), then one alone. 12/12 answers correct with identical token counts per question in every wave; 67 drafted rounds interleaved with 122 `concurrent_batch` bypasses; the lone request drafted normally (191 rounds); 0 drafter errors, 0 generation recoveries; peak 34.6 GB.
- **Live route log since the deploy:** no traceback, no warning beyond the two startup notices, 27 stores and 4 SSD spills, no pressure eviction.

Still open: memory admission does not count the drafter (measured +0.45 GB peak at 62K).

## 162. `patch: text-mtp-admission` — the solo admission check prices the drafter

**Files:** `vllm_mlx/text_mtp.py` (`admission_extra_bytes`), `vllm_mlx/batched_system_kv.py` (`solo_prefill_verdict` hook, 3 lines), `tests/test_text_mtp_160.py`, `tests/test_fork_invariants.py`.

**Gap.** Admission here is measured: `mx.get_active_memory()` plus a projected need (#105/#150). Two things the text-path drafter (#160) adds were in neither:

- **Its weights.** They load on the first drafted round, which is after the first request's solo verdict. 451 MB on the 27B-8bit (239 MB for the 4-bit drafter).
- **One round's recorded recurrent states**, kept until the next round: one float32 state per verified position per recurrent layer plus the copy a rollback makes. 48 layers x 3 x 3.1 MB = 453 MB on the 27B at block 2.

Together ~0.9 GB for the first request after a route load and ~0.45 GB for every later one, against a wall the 2026-10-23 incident put at ~62 GB.

**Fix.** `text_mtp.admission_extra_bytes(scheduler)` returns weights-if-not-loaded (safetensors size on disk, resolved offline, cached) plus the round states (from the model's layer geometry and the block size); the solo hook adds it to `extra_bytes` and names it in the guard's log line (`+ 0.9 GB drafter`). 0 without the env or once the drafter is disabled; an unresolvable weight size prices only the states. Co-batch admission is unchanged: the drafter does not run with more than one row.

**Verification.**
- Real model on the Studio (27B-8bit, `adm_check.py` in `reports/mtp-drafter-2026-11-16/step5-verification/`): priced 451 MB weights + 453 MB states = 904 MB before load; loading the drafter added exactly 451 MB to active memory; 453 MB priced after.
- `test_162_admission_prices_unloaded_weights_and_round_states`, `test_162_admission_is_zero_without_the_env_and_fails_open`, and `test_162_solo_admission_hands_the_drafter_bytes_to_the_guard` (invariants: a spy guard receives the bytes and the detail string).
- Suite 5470 passed / 32 skipped / 30 deselected.

**Not verified.** A forced-ceiling run showing a request shed or rejected because of this term; the arithmetic is the guard's own (#105), only its input changed.

## 163. `patch: gen-span-registry` — #139's reconcile keeps working when the entry that recorded a span is gone

**Files:** `vllm_mlx/gen_span_registry.py` (new, fork-owned), `vllm_mlx/batched_system_kv.py` (registry wiring, `reconcile_generated` donor + span lookup, `_ssd_reconcile_donor`), `tests/test_gen_span_registry.py`, `tests/test_fork_invariants.py`.

**Field case (2026-11-17, opencode on the 27B-8bit, one 61K→87K conversation).** Turns 2, 4 and 6 restored their whole previous chain; turns 3 and 5 re-prefilled 15,490 and 7,477 tokens where ~1.5K were new (about 100 s and 60 s of extra TTFT at that depth). Each re-prefill split exactly where #139 had reconciled the previous turn (token 64,788 and 77,663).

**Cause.** #139 keeps the stretches of a chain the model generated as `gen_spans` on each cache entry, and passes them on only when a new entry absorbs an older one whose tokens are a prefix of it. Between turn 2's restore match and its own stores, two small background jobs (feed curator, invoice parser) stored entries and the RAM budget evicted turn 1's entry. Turn 2's entries therefore never absorbed it, knew only their own newest span, and turn 3's re-render of turn 1's output (whitespace only) found no span to repair; the request fell back to the last checkpoint before it.

**Fix.** A registry of generated spans that lives apart from entry lifetime:
- A span is stored as `(end, sha1(chain[:end])) -> start`, so any chain whose first `end` tokens hash the same contains it, from whichever entry or tier the chain came.
- Every inserted entry registers its spans (its own plus absorbed ones). `reconcile_generated` uses the donor entry's spans plus every registry span the donor contains.
- Bounded LRU (`VLLM_MLX_BATCHED_GEN_SPAN_MAX`, default 4096) and, with an SSD tier, persisted as `gen_spans.json` in the tier's directory, so it survives route reloads.
- The reconcile donor may also come from the SSD index (full-prefix or longest shared chain, index only, no blob I/O), asked only when RAM does not already cover the prompt.
- New stats: `reconcile_registry_spans` (spans the entry had lost), `reconcile_ssd_donors`, `gen_span_registry_size`.

**Verification.**
- `test_163_reconcile_survives_the_donor_being_evicted_before_the_store`: the field sequence; turn 3 restores the whole chain (3 splices, 1 span recovered from the registry). Fails without the registry lookup.
- `test_163_reconcile_after_a_restart_uses_the_ssd_chain`: a fresh process over the same SSD dir splices and goes to the SSD chain.
- `test_163_registry_only_applies_to_the_chain_it_was_recorded_on` and `tests/test_gen_span_registry.py` (prefix matching, LRU, persistence, a corrupt file).
- Mutation-checked: 6 of 6 single-line breaks fail a test.
- Suite 5477 passed / 32 skipped / 30 deselected.
- Real server, `scripts/fork/e2e_reconcile_evicted.py` (Studio, `Qwen3.5-4B-4bit` with the 27B-8bit's widened tool-call separator, spare port, one RAM slot, 1 MB co-batch deferral threshold): forces the field order, a background request finishing and storing after turn 2 was matched and reconciled but before turn 2 stored, evicting turn 1's entry. Previous build `2a00dc2d`: turn 3 restored 699 of 1,297 tokens. This build: 1,289 of 1,297, the whole turn-2 chain (2 splices, 1 span recovered from the registry). Every other check identical on both. Turn 3 must be a tool continuation: a new user message makes the template drop the earlier turn's empty `<think>` block, a split before the generated span that no whitespace reconcile can repair (the first draft of the script did that and failed on both builds).
- Deployed 2026-11-17 18:49 (route recycled once the opencode session ended): smoke request OK, `cache.gen_span_registry_size` present, `gen_spans.json` written next to the SSD tier, drafter running with 0 errors.

**Limit found on the way (not changed).** Grown stores never spill (#37 policy), so a turn whose finish store grew from its prompt-boundary entry leaves only the prompt on the SSD tier. After a route reload such a conversation restores from its last spilled chain, and the registry cannot help past it. Spilling grown chains would cost a full snapshot write per turn (~5.8 GB at 73K on the 27B-8bit) against a 20 GB tier.

## 164. `patch: spill-grown-chains` — a long agent session survives a route reload

**Files:** `vllm_mlx/batched_system_kv.py` (`_grown_spill_due`, store), `vllm_mlx/system_kv_ssd.py` (`kvseg` layer kind), `vllm_mlx/system_kv.py` (`state_arrays` walks segments), `tests/test_batched_system_kv.py`.

**Why.** #37 never spills a grown store: "a restart promotes the stored prefix and re-grows cheaply". For an agent session the stored prefix can be the first turn of a 100K chain. llama-swap starts the 27B-8bit route 39-59 times a day (2026-11-08..17), and of the 96 deep (>=20K) first requests after a start in that log, 30 recomputed more than half their prompt (1.34M tokens prefilled across the 96).

**Not at shutdown.** llama-swap allows ~5 s from SIGTERM to SIGKILL and the drain is bounded at 4 s (#49); a 6-7 GB chain does not reliably fit.

**Fix.** `VLLM_MLX_SSD_SPILL_GROWN_DELTA=<tokens>` (default 0 = off): a grown finish store spills once it is that many tokens past the longest copy of its chain already on disk (SSD index `lookup_prefix`, no blob I/O). The grown entry's KV is a list of segments shared by reference with older entries; it is written segment by segment as the new layer kind `kvseg`, so the spill copies nothing in memory, and read back as segments, which the batched restore handles natively (no O(chain) concat on promote). A pre-#164 reader meeting `kvseg` raises and quarantines the entry (same rollback cost as #81's `arrays3`). `state_arrays` now walks segment lists, so backlog and promote byte accounting see them. Stat `grown_spills`.

**Cost.** One full-chain write per DELTA tokens of growth (at 16384: a 100K session writes ~6 chains of 4-7 GB, older ones evicted by the tier's LRU) through the existing writer (idle windows, or after 30 s if memory allows; backlog cap unchanged).

**Verification.** `test_164_a_grown_chain_spills_past_the_delta_and_restores_exactly` (four grown turns, restart, the promoted chain is >= 700 of 800 tokens and restores bit-exactly), `test_164_off_by_default_grown_chains_do_not_spill`, `test_164_segmented_layer_round_trips_through_the_ssd_format`. Real server (`scripts/fork/e2e_grown_spill_turn_hold.py`, Studio, `Qwen3.5-4B-4bit`, spare port, DELTA=300): four turns, restart over the same SSD dir, turn 5 restored 2,129 of 2,162 tokens; control (DELTA=0) 773, turn 1's chain only.

## 165. `patch: turn-hold` — an agent's next turn goes before background work queued during its last one

**Files:** `vllm_mlx/batched_system_kv.py` (`note_turn_finished`, `_turn_hold_pick`, `next_admission`), `tests/test_fork_invariants.py`.

**Why.** 2026-11-17 on the 27B-8bit: the feed curator and invoice parser send 0.3-4K-token requests every few minutes. They cannot share a batch with an 80K opencode turn (padding a 3K row to 80K costs ~5 GB, over `PAD_WASTE_MB`), so they wait for it - and are admitted in the 1-5 s gap before opencode's next turn arrives (its tool execution time). That turn then waited for them: 17-73 s per turn, 5 of 6 turns in one session. SJF (#131) cannot help: when the gap opens the agent's turn has not arrived yet.

**Fix.** `VLLM_MLX_BATCHED_TURN_HOLD_S=<seconds>` (default 0 = off) and `VLLM_MLX_BATCHED_TURN_HOLD_MIN_TOKENS` (default 16384). When a turn of at least that many tokens (prompt + output) finishes normally with nothing else running, for up to HOLD_S only a request that arrived after it and shares at least half of its chain is admitted; it goes first, then the hold ends. If none arrives the hold expires and admission continues as before, so background work waits at most HOLD_S longer. An aborted turn arms no hold; a hold never applies while something already runs. Stats `turn_holds`, `turn_hold_hits`, `turn_hold_expired`.

**Verification.** `test_165_background_work_waits_for_the_agents_next_turn`, `test_165_hold_expires_and_ignores_unrelated_or_aborted_turns`, `test_165_off_by_default_and_only_when_idle`. Real server (same script, 1 MB co-batch threshold to keep the rows apart as padding does at depth, HOLD_S=6): a background request queued during a turn, the conversation's next turn 1 s after it ended - with the hold the next turn ran first (log `turn hold: admitting`), without it the background request did.

## 166. `patch: reconcile-tool-order` — #139's reconcile also repairs a tool call sent back with its arguments reordered

**Files:** `vllm_mlx/batched_system_kv.py` (`_canonical_call`, `_tool_canonical`, `tool_order_aligned_end`, `_tool_call_start`, `reconcile_generated`), `tests/test_fork_invariants.py`, `scripts/fork/e2e_reconcile_tool_order.py`.

**Field case (2026-11-18 07:42, Hermes cron job on the 27B-8bit).** A 35,302-token turn restored 14,080 and re-prefilled 21,222. The split was inside the model's previous turn: it had written a parallel `web_search` call as `<parameter=limit>` then `<parameter=query>`, joined to the first call by `\n\n`; Hermes sent the call back with `query` first, joined by `\n`. #139 only repairs whitespace, so it correctly refused.

**Fix.** `VLLM_MLX_BATCHED_RECONCILE_TOOL_ORDER=1` (default off; needs #139's `VLLM_MLX_BATCHED_RECONCILE_GENERATED`). When the whitespace match fails inside a generated span, the comparison restarts at the `<tool_call>` the split is in and compares both renderings with whitespace removed and each complete call canonical: Qwen XML-style parameters sorted by name, Hermes JSON bodies re-serialised with sorted keys. Equal means the same calls with the same values in another order (argument order means nothing to either tool parser); then the model's own tokens are spliced back from that call on, as #139 does. A changed value, a dropped argument or text between parameters does not match. Stat `reconcile_reorders`.

**Verification.**
- `test_166_reordered_arguments_restore_the_whole_chain` (the field sequence: reorder plus the `\n\n`/`\n` separator), `test_166_json_tool_calls_reordered_too`, `test_166_only_the_same_calls_in_another_order_are_rewritten` (changed value, dropped argument, flag off).
- Real server (`scripts/fork/e2e_reconcile_tool_order.py`, Studio, `Qwen3.5-4B-4bit`, spare port): turn 1 calls `web_search(query, limit)`, turn 2 sends it back with the arguments reversed. Control (#139 on, #166 off): split inside the call, turn 2 cached 744 of 789; armed: 1 reorder splice, cached 789 of 789.

## 168. `patch: qwen3vl-moe-no-sync` — Qwen3-VL-MoE decode without a host sync per attention layer

**Files:** `vllm_mlx/patches/qwen3_vl_moe_mllm.py` (new, fork-owned), `vllm_mlx/mllm_batch_generator.py` (applies it next to the Qwen3.5/Gemma4 patches), `tests/test_qwen3_vl_moe_mllm_patch.py`, `scripts/fork/e2e_qwen3vl_decode_sync.py`.

**Found by** a sync census (2026-11-18: `mx.array.item`/`tolist` wrapped, counted by call site, on a real `cli serve` with each vision route's prod flags, one image+text request of 300 tokens). GLM-4.6V-Flash: 1.17 host syncs per decoded token (the generator's own per-step `tolist`). Qwen3-VL-30B-A3B: 49 per token, 48 of them from `mlx_vlm/models/qwen3_vl_moe/language.py` `Attention.__call__`: `kv_seq_len = kv_seq_len.max().item()`. Under BatchKVCache `cache.offset` is an `mx.array`, so every attention layer of every token blocked on the GPU and `MLLMBatchGenerator._next`'s pipelining was gone.

**Fix.** The attention slices the mask after the cache update to the fetched keys' length (a host int), as mlx-vlm's dense `qwen3_vl` attention already does; everything else is upstream's method unchanged. On every cache the fork uses the mask covers exactly the fetched keys, so the slice is a no-op there either way. Applied only while the installed method still contains the syncing line; if upstream changes it, the patch logs and steps aside.

**Verification.**
- `test_168_patched_attention_matches_upstream_and_never_syncs`: a tiny real `qwen3_vl_moe` attention, left-padded 2-row BatchKVCache, prefill + 6 decode steps: output bit-identical to upstream's, zero `.item()` calls (upstream: one per call). `test_168_steps_aside_when_upstream_changes`.
- Real server (`scripts/fork/e2e_qwen3vl_decode_sync.py`, Studio, `Qwen3-VL-30B-A3B-Instruct-8bit`, prod route flags, spare port; control = the installed build, armed = this tree): decode **34.2 -> 58.2 tok/s (+70%)** (3 runs each: 34.18/34.25/33.71 vs 58.24/58.01/58.16), T=0 text identical in all 6 runs, no traceback.

**Not affected.** GLM-4.6V-Flash (already clean). The Qwen3.5 `--mllm` path has the same pattern in the fork's own `patches/qwen3_5_mllm.py` (`_cache_offset_to_int` per attention layer) plus two syncs in mlx-vlm's `Qwen3_5Model.__call__` B=1 branch; no prod route uses it, so it is left for when one does.

## 167. `patch: text-mtp-spec-sampling` — the text drafter speculates by sampling at T > 0

**Files:** `vllm_mlx/text_mtp.py` (`_ss_params`, `_sparse_dist`, `_q_sampler`, `_ss_targets`, launch/complete), `vllm_mlx/scheduler.py` (tags each sampling closure with its parameters), `tests/test_text_mtp_160.py`, `scripts/fork/e2e_text_mtp_spec_sampling.py`.

**Why.** Live decode on the 27B-8bit after #161 gained only +8..+20% (+8% past 90K), against +32..37% in the T=0 benchmarks. Splitting the live log into requests that decoded alone vs co-batched showed the same gain for both, so it was not the concurrency bypass. The route samples at T=1.0 / top_p 0.95 / top_k 20 (opencode and Hermes send no temperature), and #160 accepts a greedy draft only when the sampled target equals it, i.e. with probability p(argmax q). Offline spike (2026-11-18, real-shaped agent prompts = this repo's source as context, 20K/60K, prod sampling): greedy acceptance 0.59-0.69 on prose and review text, 0.84 on tool calls; at 60K prose the drafter cost 3% vs plain.

**Fix.** `VLLM_MLX_TEXT_MTP_SPEC_SAMPLING=1` (default off). For a request whose sampler is mlx-lm's temperature/top-p/top-k chain (temp > 0, no min-p, 0 < top_k <= 64) at block 2: the draft is drawn from the drafter's own filtered distribution q, accepted with probability min(1, p(d)/q(d)), and on rejection the token is drawn from norm(max(p - q, 0)); the bonus token is drawn from p at the next position. Output is distributed exactly as the request's sampler; acceptance becomes sum(min(p, q)). The filter is sparse: top-k by argpartition, top-p inside those k with full-vocabulary probabilities - the same token set as `make_sampler`'s top-p-then-top-k, no vocabulary sort (the spike's dense version cost ~6 ms per round). The mode is fixed per request (the draft a round verifies was drawn in the previous one). Greedy requests and everything not eligible keep exact matching. Stats `spec_sampling`, `ss_rounds`, `ss_acceptance_rate`.

**Verification.**
- `test_167_sparse_filter_is_make_samplers_distribution` (80 logit/parameter combinations vs `apply_top_p`+`apply_top_k`, max diff < 1e-5); `test_167_emitted_token_is_distributed_as_the_sampler` (a deliberately poor q, 6000 draws: TV to p < 0.03, acceptance = sum(min(p, q)) within 0.03); `test_167_sampled_stream_leaves_the_cache_plain_decoding_would` (tiny real model, 61 sampled tokens, then plain decoding replaying those tokens leaves the same cache); `test_167_only_tagged_sampling_requests_speculate_by_sampling` (off, greedy, min-p, top-k 0 / 100, block 3, untagged). All 72 drafter tests pass.
- Real server (`scripts/fork/e2e_text_mtp_spec_sampling.py`, Studio, 27B-8bit + MTP-8bit, prod flags and sampling defaults, spare port, each prompt prefilled once then asked 3x as a cache hit, 400 tokens): greedy -> ss median decode review@20K 21.5 -> 22.7 (+6%), prose@20K 21.2 -> 22.2 (+5%), review@40K 20.7 -> 20.8 (+0%), prose@40K 19.8 -> 20.6 (+4%); geomean +3.7%. Acceptance 0.782 -> 0.818 (3,489 ss rounds), 0 drafter errors.

**Not built.** An adaptive per-request gate (plain decode while drafting measurably loses): with speculative sampling the worst spike case was already +2% over plain, and the probe windows a gate needs would cost about that.

## 169. `patch: ssd-spill-min-tokens` — small one-off chains stay off the SSD tier; a route's chat template can come from its deploy config

**Files:** `vllm_mlx/batched_system_kv.py` (`_spill`, stat), `vllm_mlx/utils/tokenizer.py` (`_install_chat_template_file`), `tests/test_batched_system_kv.py`, `tests/test_fork_invariants.py`, `scripts/fork/e2e_template_file_effort.py`.

**Why (2026-11-19, 27B-8bit).** Every scheduled Hermes job started cold after a route reload (07:00-09:30: 0% cached, 41-69 s TTFT on 8.6-13.9K prompts; llama-swap restarted the route ~40 times in a day). The SSD tier held 37 entries, 31 of them the accounting classifier's ~2.1K-token bank-statement prompts: each ~600 MB on disk (hybrid checkpoints), unique content, never reused across a reload - together they filled the 20 GB tier and evicted every Hermes/opencode chain (147 spills since the previous deploy, up to 68K tokens, none left). When a Hermes chain did survive, a different job restored 8,303 of 9,465 tokens from it (the 11:30 brief).

**Fix 1.** `VLLM_MLX_SSD_SPILL_MIN_TOKENS=<n>` (default 0 = spill everything): a chain shorter than n tokens stays RAM-only. Stat `spill_skipped_small`.

**Fix 2.** `VLLM_MLX_CHAT_TEMPLATE_FILE=<path>`: the tokenizer's chat template is replaced by the file's at load (wrapped or plain tokenizer), logged with its sha1. A missing file fails startup. Reason: the 27B-8bit's custom template existed only as a hand-edited file inside an HF snapshot; 2026-11-18 a re-download moved `refs/main` to a snapshot with the stock template and the route silently ran it for 72 minutes. The template now lives in the infra repo (`mac-studio/templates/`).

**Verification.** `test_169_chains_under_the_minimum_stay_ram_only` / `test_169_off_by_default_every_chain_spills` (a restart over the same SSD dir finds the 600-token chain and not the 400-token one; the RAM entry still hits); `test_169_chat_template_file_replaces_the_snapshots_template`, `test_169_unset_is_a_no_op_and_a_missing_file_fails_startup`. Full suite 5504 passed / 32 skipped. Real server (`scripts/fork/e2e_template_file_effort.py`, Studio, 27B-8bit, spare port): both template files loaded (`[chat_template] from ...`), `spill_skipped_small` counted the short requests, no traceback.

## 170. `patch: ssd-supersede` — a growing session keeps one copy on the SSD tier, not one per spill

**Files:** `vllm_mlx/system_kv_ssd.py` (`supersede_slack`, `_supersede_prefixes`, `_supersede_key`, `gen_start` in `meta.json`), `vllm_mlx/batched_system_kv.py` (`disk` lineage on entries, `_lineage_disk_locked`, `_supersede_pick`), `tests/test_system_kv_ssd.py`, `tests/test_batched_system_kv.py`, `scripts/fork/e2e_template_empty_think.py`, `scripts/fork/probe_dequant_prefill.py`, `scripts/fork/bench_fork_vs_upstream.py` (`--env`).

**Why (2026-11-20, 27B-8bit).** After a reload, the fork-vs-upstream bench restored only a session's opening prompt (4,721 of 8.2K tokens): its later turns were under #164's 16K re-spill delta. Lowering the delta means more copies of the same session on disk, and nothing removed them. Every spill stayed in the tier until LRU reached it. At a 4K delta one 68K session would have left ~17 near-identical copies of itself, several GB each, pushing Hermes chains out of the 40 GB tier. Live write volume at 16K: 93-173 GB/day of spills, of which 28-77 GB were chains >= 20K tokens.

**Fix.** `VLLM_MLX_SSD_SUPERSEDE_SLACK=<n>` (default 0 = off). When a spill lands:
- **Strict-prefix copies** of it on disk are deleted, if the new entry has a checkpoint at most n tokens below their end. Hybrid models resume mid-chain only at a checkpoint, so whatever the old copy served, the new one serves for at most n extra prefill tokens.
- **The previous copy of the same conversation** is deleted under the same checkpoint condition. Finished turns end in the model's own thinking, which the client sends back re-rendered, so those copies are siblings rather than prefixes of the next chain (real server: only 1 of 4 older copies was a strict prefix). The RAM tier tracks lineage instead:
  - each entry carries `disk` = (key, prompt length) of the newest on-disk copy of its conversation, set when it spills or is promoted from SSD;
  - a grown entry inherits it from its donor only when it contains that copy's whole prompt, minus the 16-token generation header the next turn re-renders;
  - a different job restored from the same system prefix fails that test, so its spill never deletes the other job's chain.
- The prompt length is persisted as `gen_start` in `meta.json` (an additive key), so the lineage survives a restart.
- Stats: `superseded`, `superseded_bytes`.

**Deploy (27B-8bit).** Slack 512 with #164's delta lowered 16K -> 8K: a reload costs at most ~8K tokens (~38 s) of re-prefill, not ~16K (~76 s), at about twice the deep-spill writes. Not 4K: with no supersede the copies would fill the tier, and even with it, writes would roughly quadruple.

**Same day, infra repo (template, no fork code):** the 27B-8bit template renders a turn whose reasoning the client stripped (opencode, LiteLLM) with no think block wherever it sits. Under `preserve_thinking: false` it used to get an empty `<think></think>` inside the current tool loop and nothing once a user message followed. Each new user message therefore re-rendered every earlier turn: the bench's new user turn after a 6-turn loop re-prefilled 7,384 of 12,105 tokens. Turns that carry reasoning render as before (checked byte-identical).

**Verification.**
- **Unit tests:** `test_supersede_deletes_covered_prefix_copies_170`, `test_supersede_keeps_copy_without_nearby_checkpoint_170`, `test_supersede_off_by_default_170`, `test_supersede_named_key_and_gen_start_round_trip_170` (an unrelated chain sharing a prefix survives); `test_170_next_turn_inherits_the_disk_copy_of_its_conversation` (a different job sharing the system prefix does not inherit), `test_170_supersede_pick_needs_a_checkpoint_near_the_split`, `test_170_off_without_slack`. Full suite 5511 passed / 32 skipped.
- **Template A/B, real server** (Studio, exact live route command and env, spare port, `e2e_template_empty_think.py`, 4 agent tasks, reasoning stripped like opencode):
  - unparsed, duplicate or repeated tool calls: 0 / 0 / 0 for both templates;
  - tasks with a final answer: old 3/4, new 4/4;
  - new user turn TTFT: old 3.5 / 5.1 / 1.7 / 6.2 s, new 1.6 / 1.2 / 0.9 / 1.5 s.
- **Bench, same route** (`bench_fork_vs_upstream.py --env VLLM_MLX_CHAT_TEMPLATE_FILE=...`):
  - tool turns unchanged (5.5-6.2 s);
  - new user turn at 12.1K: **33.6 s -> 6.7 s**;
  - decode 23.1 -> 22.9 tok/s.
- **Supersede, real server** (delta 1024, slack 512, 4-turn session, then a restart): first run, before the lineage rule: the session restored 8,285 of 9,542 tokens after the restart (19.7 s -> 10.5 s TTFT against the 16K-delta bench), but only the prompt-boundary copy was superseded.
  - Rerun with the lineage rule: each of the 4 turns' spills deleted its predecessor ("superseded 4918-token copy by 6039-token spill (same conversation)", and so on), so the tier held one copy of the session throughout.
  - After the restart, the promoted 8,444-token copy was superseded by the next spill, so the lineage survived the restart via `gen_start`. Restored 8,239 of 9,491 tokens, TTFT 11.7 s.
- **Fix (2026-11-20, after deploy): the grown-spill delta counts from the lineage copy.** At production settings (8K delta), an 8-turn bench session spilled on EVERY turn (~2 GB each). #164 measured growth from the longest on-disk *strict prefix*, but a finished turn's copy ends in the model's raw output and is never a strict prefix of the next chain, so the check measured from the session's first prompt. Every turn of a session more than the delta past that prompt re-spilled, and this predates #170: under #164 at 16K, likely a large part of the 93-173 GB/day. With #170 deleting even the first-prompt copy, it measured from 0. `_grown_spill_due` now also takes the entry's lineage copy (`entry["disk"]`) and uses whichever shares more. Test: `test_170_grown_spill_delta_counts_from_the_lineage_copy`.

## 171. `patch: ssd-usable-promote` — an SSD entry is promoted only if a restore from it lands somewhere; JSON parameter values reconcile in any key order

**Files:** `vllm_mlx/batched_system_kv.py` (`check_ssd`, `_canonical_value`, stat `ssd_unusable_skipped`), `tests/test_batched_system_kv.py`.

**Why (2026-11-21, 27B-8bit overnight metrics after #170).**
- **Wasted promotes.** `check_ssd` returned the first shared-prefix row whose *common prefix* reached `partial_min`, whatever its `usable` (where a restore would land, which snaps down to the checkpoint ladder). On lazy-restore routes a `usable == 0` candidate fell through to `ssd_pending` and was promoted: a multi-GB read plus a RAM slot that can push out a useful entry, for a restore that then started at 0. Over the route's log, 466 of 715 promotes were followed by a cold prefill: 212 GB read. Since #169 that is 1-2 a day; 2026-11-21 09:30 read a 13K entry that shared 4,000 tokens with no checkpoint below them.
- **Nested JSON in tool calls.** #166 compared parameter values as raw text. A Hermes meta-tool's `calls` parameter (a JSON list of nested `{"arguments": {...}}`) came back with the nested keys in another order, re-prefilling 250-1,236 tokens a turn (02:02-02:03).

**Fix.**
- `check_ssd` scores the full-prefix row and every shared row by `usable` and keeps the best. It returns None when even the best lands under `partial_min`, counted in `ssd_unusable_skipped`.
- A parameter value that parses as a JSON object or array compares with its keys sorted at every depth. Anything else compares as text, as before. Same calls and values only, under `VLLM_MLX_BATCHED_RECONCILE_TOOL_ORDER`.

**Verification.**
- **Unit tests:** `test_171_best_usable_candidate_wins_not_longest_common`, `test_171_unusable_candidate_is_not_promoted`, `test_171_json_parameter_values_compare_in_sorted_key_order` (a changed value still differs). Full suite 5515 passed / 32 skipped.
- **Real data** (Studio, the 27B-8bit's live tier, index and meta copied): each of the 15 entries replayed as the request that wrote it, against the rest of the tier.
  - 3 cases where the old logic promoted for nothing, including the 09:30 incident: the new logic skips them.
  - The other 12: identical choice and restore position.

## 172. `fix: batched-kv-clear` — `DELETE /v1/cache/prefix` (and `/v1/cache`) free the batched system-KV bag

**Files:** `vllm_mlx/batched_system_kv.py` (`clear`), `vllm_mlx/scheduler.py` (`clear_prefix_cache`, `clear_runtime_caches`), `vllm_mlx/engine_core.py` (`AsyncEngineCore.clear_prefix_cache`, `EngineCore.clear_prefix_cache` return), `vllm_mlx/engine/batched.py` (`clear_prefix_cache`, `_clear_prefix_cache_on_owner`), `vllm_mlx/server.py` (`DELETE /v1/cache/prefix` handler), `tests/test_batched_system_kv.py`, `tests/test_fork_invariants.py`.

**Why (issue #108, upstream waybarrios/vllm-mlx#874).** `DELETE /v1/cache/prefix` answered `cleared` on every batched text route while freeing nothing. Two broken links, both on the call chain server handler -> `BatchedEngine._clear_prefix_cache_on_owner` -> `AsyncEngineCore` -> `EngineCore` -> `Scheduler` -> `BatchedSystemKV`:
1. **The engine wrapper (the one the real-server check found).** `BatchedEngine._engine` is an `AsyncEngineCore`, which had `clear_runtime_caches` but no `clear_prefix_cache`. `_clear_prefix_cache_on_owner` guards with `hasattr`, so it silently did nothing and the handler still set `cleared = True`. `DELETE /v1/cache` worked because its delegator exists.
2. **The scheduler.** With the bag on, `memory_aware_cache`, `prefix_cache` and `block_aware_cache` are all None (the bag replaces them), so both scheduler clears were no-ops even when reached.

The first cut of this patch fixed only link 2 and was tested only at the scheduler, so the real-server check failed (stats after the clear: 1 entry, 315.5 MB, unchanged).

**Fix.** `BatchedSystemKV.clear()` drops every resident entry and returns `(entries, bytes)`; both scheduler clears call it and report `batched_system_kv: true` plus `batched_system_kv_freed: {entries, bytes}`. `AsyncEngineCore.clear_prefix_cache` delegates to `EngineCore`, and the result travels back through `BatchedEngine` (still hopping to the generation worker). The handler adds that report as `freed` (additive; `status`/`rewarm_scheduled` unchanged) and answers `cleared` only if some cache was actually cleared; an engine that cannot reach one now gets `not_supported` and a warning log instead of a silent `cleared` (an engine returning None, i.e. one that does not report, is still trusted). The SSD tier is untouched (same as the memory-aware cache's clear), so on an SSD route the next request can promote from disk: not a true cold start. In-flight checkpoint ladders belong to running requests and stay. SimpleEngine has no `clear_prefix_cache` (`not_supported`, unchanged); the batched MLLM path clears its own prefix cache and now reports `{prefix_cache: true}`, or `not_supported` when it has none.

**Verification.** `test_clear_drops_entries_and_bytes` (entry_count 2 -> 0, memory_mb > 0 -> 0, fetch misses) and `test_scheduler_prefix_clear_reaches_batched_system_kv`. Pinned in `tests/test_fork_invariants.py`: `test_172_scheduler_cache_clears_empty_the_batched_bag`, `test_172_clear_under_requests_that_hold_entries`, and the through-path test that would have caught link 1: `test_172_http_cache_clears_reach_the_bag_through_the_real_wrappers` (FastAPI `TestClient` -> real `BatchedEngine` -> real `AsyncEngineCore`/`EngineCore`/`Scheduler`/bag, mocked model only; both endpoints; entries and bytes drop, the clear runs on the generation worker thread, the response reports what was freed). On the first-cut head it fails exactly like the real server: `/v1/cache/prefix` answers `cleared` with 2 entries left. `test_172_prefix_clear_is_not_cleared_when_nothing_is_reachable` pins the honest status.

**Thread.** Both endpoints hop to the single generation worker (`BatchedEngine._clear_*_on_owner`), the thread that runs `scheduler.step`, so a clear lands between steps, never inside one.

## 173. `patch: ssd-free-space-floor` — the SSD KV tier refuses a spill that would leave its volume under a free-space floor

**Files:** `vllm_mlx/system_kv_ssd.py` (`_disk_floor_ok`, `min_free_pct`, stat `spill_refused_low_disk`), `tests/test_system_kv_ssd.py`, `tests/test_fork_invariants.py`, `tests/conftest.py`.

**Why (issue #106 follow-up).**
- Every route's tier cap (`VLLM_MLX_SSD_SYSTEM_KV_GB`) is per store. The deployed caps sum to 360 GB worst case on a shared volume, and nothing checked free space; only operator discipline kept it safe. ENOSPC on that volume would hit every route and the OS.
- Measured on the Studio (read-only, 2026-11-23): volume 926 GiB, 280 GiB free (30%); the whole tier holds 66.4 GiB across 15 store directories (largest: 27B-8bit 37 GiB, 35B 20 GiB).

**Fix.**
- `VLLM_MLX_SSD_MIN_FREE_PCT` (default 10, 0 disables). Before a spill is written, `shutil.disk_usage` of the tier's data dir; if free space minus the snapshot's size would be under that percent of the volume, the spill is refused, counted in `spill_refused_low_disk`, and a warning is logged at most once a minute. Nothing is raised into the request path.
- The check runs twice per spill: in `enqueue_spill` (on the caller's thread, the same thread that already flattens the snapshot) and again in the writer thread before the write, for space that went between the two. One statvfs each, microseconds against a multi-hundred-MB write. An unreadable volume fails open: the write itself reports a real ENOSPC.
- The enqueue-time refusal matters: `enqueue_spill` returning False is how the RAM tiers learn a chain is not on disk. Refused only in the writer, the batched tier had already recorded the key as the entry's `disk` lineage (#170), so the next spill superseded a file that never landed and left the real older copy on disk, and the SimpleEngine slot was marked `active_spilled` (evicted first as "cheap to re-promote"). Pinned by `test_173_a_refused_spill_leaves_no_disk_lineage`. A refusal in the writer (space ran out after the enqueue) still has that gap, as any failed write does.
- Default 10 because the box is at 30% free today (floor = 93 GiB, 187 GiB of room before it bites) and 15% would have been 139 GiB, nearly the 146 GiB recorded free on 2026-09-17. Raise it per route to be stricter.
- Refusal only stops new spills; it does not evict. Entries already on disk keep serving promotes.
- `tests/conftest.py` turns the floor off by default so tests that write real entries do not depend on the dev disk's fullness (the dev laptop is under 10% free).

**Verification.** `test_low_disk_floor_refuses_spill_and_counts_173`, `test_min_free_pct_env_default_173`, `test_173_a_refused_spill_leaves_no_disk_lineage` (batched tier), fork invariant `test_173_ssd_spill_has_a_global_free_space_floor`. Mocked `disk_usage` only; no real-server check yet.

## 174. `patch: lazy-holds` — MLLM first-token logits and the MTP drafter's recorded states are not kept past their use

**Files:** `vllm_mlx/mllm_batch_generator.py` (`_detached_last_row`), `vllm_mlx/text_mtp.py` (`_drop_recording`), `tests/test_105_lazy_logits_hold.py`, `tests/test_text_mtp_160.py`, `tests/test_fork_invariants.py`.

**Why (audit #105, from mlx-vlm #2806 / #2525).**
- MLLM prefill (cache-hit-with-suffix and cold branches) took `logits[:, -1, :]`, a view that pins the whole `(B, T, vocab)` forward output, and kept `logits` bound through cache admission and the next row's prefill.
- The text MTP drafter leaves each verify's per-position recurrent states on every recurrent layer until the next verify; a row that decodes bypassed beside another request's prefill kept them for its whole life.

**Fix.** Take a detached last row and rebind `logits = None`; drop the recorded states in the `filter`/`extend` wrappers after `_sync`.

**Verification.** Mocked: view-pins / detached-frees accounting (64 MiB control), and a join test that fails without the fix. A join-then-leave test: the row speculates alone again with wrong drafts after the drop, and its stream and cache equal plain decode's (no rollback reads a dropped recording). The detached row is a copy, bit-equal to the slice (T=0 output unchanged). `test_fork_invariants.py::test_174_*` pins both sites. Not measured on the real model.

**Not covered.** The legacy `install_chunked_prefill_mllm` last chunk (`prompt_last_logits = logits[:, -1, :]`) keeps the same view through the next decode step; that path runs only with `--chunked-prefill-tokens`, which no route sets.

## 175. `patch: mlxlm-2082-compat` — the fork's mlx-lm hooks resolve on both models layouts, and an armed hook that cannot bind says so

**Files:** `vllm_mlx/mlx_lm_compat.py` (new, fork-owned), `vllm_mlx/moe_fusion.py`, `vllm_mlx/text_mtp.py`, `vllm_mlx/patches/qwen3_5_mllm.py`, `vllm_mlx/server.py` (`/v1/status` `moe_fusion`), `tests/test_mlx_lm_compat_175.py` (new), `tests/test_fork_invariants.py`, `tests/test_moe_fusion.py`, `tests/test_qwen35_mllm_patch.py`.

**Why (issue #118, pin-bump pre-read).** mlx-lm #2082 (merged as `2d4df8d`, not in a release yet; the pin is 0.32.2) turns each `models/<arch>.py` into a package that exports only `Model`/`ModelArgs` and moves the shared helpers to `mlx_lm.layers.{moe,attention,recurrent}`, with no shims. Three live fork sites hard-coded the old paths behind an `except`:
- **#96 MoE fusion** (4 routes arm it). `_switch_glu_class` returned `None` silently, but the class-NAME match still fused every `SwitchGLU`, and `FusedSwitchGLU.__call__` imported `_gather_sort` from the old module on every forward. Read, not run: on the new layout an armed MoE route would raise on its first decode.
- **#160 text drafter** (27B-8bit). `_install_class_patches` reads `qwen3_5.GatedDeltaNet`, which the new package does not export. Read, not run: the AttributeError would come out of `maybe_install`, i.e. out of the batch-generator build.
- **Qwen3.5 VLM attention patch.** `from mlx_lm.models.base import scaled_dot_product_attention` shared its `except ImportError` with the mlx-vlm import, so a moved helper looked like "no Qwen3.5 installed" (debug log, unpatched attention). No live qwen3_5 vision route.

**What.**
- `mlx_lm_compat.resolve(name)` looks each symbol up at the post-#2082 path first, then the 0.32.2 one: `SwitchGLU`, `_gather_sort`, `_scatter_unsort`, `gated_delta_update`, `normalize_qk`, `create_ssm_mask`, `create_attention_mask`, `scaled_dot_product_attention`, qwen3_5 `GatedDeltaNet`/`DecoderLayer`/`TextModelArgs`, `Qwen3NextDecoderLayer`. The paths come from the upstream tree at the merge commit. On 0.32.2 the new modules do not exist, so each lookup returns the very object the old import bound (a test asserts `is` for every one): **no behaviour change on the current pin.**
- **The trap.** `mlx_lm.models.cache.create_attention_mask` exists on both layouts with the signature `(N, offset, return_array, window_size)`. It is never a candidate, and resolved functions have their leading parameter names checked against a table, so a wrong binding raises `MlxLmSymbolMissing` instead of silently changing a mask. A test runs the real cache function through the check and expects a rejection.
- **Fusion**, when armed and a symbol is missing: one ERROR naming each missing symbol and every path tried. The model runs unfused (fail-open as before, never a crash), and `/v1/status` → `moe_fusion` = `{armed, fused, skipped, error}`. The sort helpers are bound when a module is fused, not imported per forward.
- **Drafter**, when armed and a symbol is missing: #159's semantics. One ERROR, `disabled: true` + `disabled_reason: "mlx-lm layout: ..."` in the `mtp` stats, no class patched, decoding continues. Routes without the env are untouched.
- **Qwen3.5 VLM patch**: a missing mlx-vlm module is still a debug line; a missing mlx-lm helper with mlx-vlm present is an ERROR.

**Not done here (TODO at release).** ~~The drafter's model-tree adaptation (B2 in #118's verdict).~~ **Done in #180**, built and tested against mlx-lm main (`6fe0ce48`) before the release: the drafter binds both qwen3_5 trees through `mlx_lm_compat.text_tree`, and `qwen3_next_mtp.py` goes through the resolver. Still open at the release: the built-in Qwen3.5 MTP patch (`qwen3_5_mtp.py`, no route uses it; it subclasses `TextModel`, so the new tree needs a real port, and it still fails loudly with an ImportError at injection), `text_model_from_vlm.py` (SimpleEngine only, needs a design change; see #180) and the gdn bench script.

**Verification.**
- `tests/test_mlx_lm_compat_175.py` (20). Installed layout: identity with the old imports and the signature table. Post-#2082 layout: a fake package tree in `tmp_path` mirroring upstream `2d4df8d`, the only faked paths in #175, with the stale `models/base.py`, `models/cache.py` and the `qwen3_5` package (exports only `Model`/`ModelArgs`) included so an old-first or cache-path resolver fails. Also covered: the trap, the "found nowhere" message, and a packaged module that raises a non-ImportError at import (a miss with the cause in the message, never a crash out of model load).
- `tests/test_fork_invariants.py`, no importorskip and no faked paths:
  - `test_175_moe_fusion_binds_on_installed_mlx_lm` fuses a real quantized `SwitchGLU` and checks exact equality on the decode and gather-sort paths.
  - `test_175_text_mtp_hooks_bind_on_installed_mlx_lm` walks a real tiny qwen3_5 model and requires every recurrent layer to be the resolved class.
  - `test_175_hooks_resolve_through_the_compat_module_only` checks that no old path is back at the three sites.
  - `test_175_armed_fusion_*` and `test_175_armed_drafter_*` check the ERROR and status semantics.
- `tests/test_moe_fusion.py` lost its `importorskip`, so it can no longer skip silently. `tests/test_qwen35_mllm_patch.py` stubs the resolver instead of faking `mlx_lm.models.base`.
- Full suite 5539 passed / 32 skipped (baseline 5515 + 24 new), laptop, mlx-lm 0.32.2.
- Not run against mlx-lm HEAD: the venv stays at the pin. The real check is #118's bump step (Studio cloned venv: suite, plus `moe_fusion.fused > 0` on the 35B-A3B and drafter `disabled: false` on the 27B-8bit).

## 176. `patch: llguidance-ws-prefilter` — the strict JSON Schema processor stops decoding the whole suffix every step

**Files:** `vllm_mlx/constrained/llguidance_schema_processor.py` (`_whitespace_prefilter`, `_whitespace_run_reached`), `tests/test_llguidance_whitespace_prefilter.py`.

**Why (issue #126, side finding of #107).** Every step the processor decoded the full generated suffix and scanned it in Python only to ask whether it ends in 256 or more non-progress whitespace characters. That is O(n) per step on the decode path of every strict-schema request, O(n^2) per request.

**Fix.** The processor walks back from the end of the suffix, adding an upper bound on the whitespace each token can contribute, and decodes only if the bound reaches 256. "Maybe" tokens (own decode empty, whitespace, or holding a replacement character: a partial multi-byte sequence that can complete into U+0085 or U+00A0 with its neighbour) are bounded by the longer of their decode and their piece. Any other token ends the walk: it decodes to a complete non-whitespace character followed by a fixed whitespace tail (`"}\n\n"` -> 2) that its neighbours cannot change, and that tail is added. Below 256, the answer is no without decoding. Tokens outside the vocab, or a tokenizer that cannot give piece lengths, always take the full decode. The walk is at most 256 tokens and usually one. The #89 stop protocol (`is_accepting`) is untouched.

**Review fix (first cut was unsound).** The first cut asked only whether the last `ceil(256 / longest maybe piece)` tokens were all "maybe", ignoring the whitespace tail of the text token just before them: `"}" + 20 spaces` then a 250-space token is a 270-character run the window missed. Not reachable on the Qwen3 or Llama 3 vocabs (window 2, longest piece 128, longest tail 12 newlines), reachable on any vocab whose longest piece leaves less slack than its longest tail. Pinned by `test_176_whitespace_tail_of_a_text_token_counts` and a boundary sweep in the fuzz test.

**Measured** (mocked suite host, real Qwen3 tokenizer, real processor, mean of the 19 steps before step n):

| generated tokens | step before | step after |
|---|---|---|
| 100 | 0.36 ms | 0.35 ms |
| 500 | 0.46 ms | 0.31 ms |
| 2,000 | 1.03 ms | 0.45 ms |

What remains growing is `tokens.tolist()` plus the consumed-prefix list compare (about 0.1 ms at 2,000), which the logits-processor interface forces.

**Verification.** `test_176_*`: random suffixes against the full decode (3000 cases, over 100 long-run hits), a boundary sweep of runs that start inside a text token's tail, in-string whitespace, no decode on normal steps, bare tokenizer fallback, out-of-vocab fallback, and the cached Qwen3 and Llama 3 tokenizers with adversarial suffixes: partial UTF-8 halves of U+00A0 / U+0085 / U+3000, empty special tokens, the widest whitespace tokens, text tokens with newline tails (skipped if absent). Real-tokenizer per-check cost at 2,000 tokens: 0.002 ms against 0.2 ms for the full decode, compact and pretty-printed JSON.

## 177. `patch: templated-prompt-reuse` — a templated prompt's miss checkpoints the shared prefix; the SSD tier's entry cap is a knob

**Files:** `vllm_mlx/batched_system_kv.py` (`_note_miss_divergence_locked`, `fetch`, stat `miss_cuts`), `vllm_mlx/system_kv_ssd.py` (`_default_max_entries`), `tests/test_fork_invariants.py`, `tests/test_system_kv_ssd.py`.

**Why (fork issue #127, route logs 2026-11-14..23, read-only).** Two daily classifier batches, served from different routes, missed the cache for two different reasons.
- **Dense 14B (email classifier): the tier's fixed 64-entry cap.** The job re-sends the same ~90 short prompts (~520 tokens) every day, in the same order. The route unloads between runs (`ttl`), so only the SSD tier carries them over. Through 11-13 the batch was 21 prompts: every one hit from SSD (1-token prefill). From 11-14 it was ~90: each day's 90 spills cycled through a 64-entry LRU, and every entry was evicted just before it was needed again. Result: 0 hits a day (898 requests), with 5.2 GB used of a 20 GB tier. Cold median 3.17 s vs 1.85 s on a hit (n=898 / 976), so ~1.3 s per request, **~2 min/day**. `SystemKVSSDConfig.max_entries` had no env knob.
- **Hybrid 27B-8bit (bank-transaction classifier): no checkpoint where the prompts part ways.** ~55 serial ~2.1K-token prompts a day, ~14 s apart. Each has fixed instructions, then the transaction, then ~1.6K tokens of rules, all in ONE user message. Consecutive calls share ~481-519 tokens. The only checkpoints are the uniform interval (2048) and the end of the prompt: no template marker sits at the split, and #126's anchor needs one. So restore position was 0 for 358 of 541 divergence events. #117's cut at the divergence never fired, because it is recorded only on a hit. Recoverable: ~490 tokens at ~215 tok/s ≈ 2.3 s per call, **~2 min/day**.

**Fix.**
- `fetch` on a miss with a request id: if the longest raw LCP against any entry is >= `partial_min` and inside the prompt, it is recorded as the request's divergence. `add_divergence_cut` then cuts the cold prefill there, exactly like #117's hit-path cut. The checkpoint lands at the split (flagged as a boundary), and the next call restores there. The positions converge down to the true template end: a later hit snaps to the lowest such checkpoint and inherits it. A hit clears a stale miss cut (lazy routes re-match at admission). On an all-attention model a shared prefix that long is always a hit, so this only fires on hybrids. Stat `miss_cuts`. The miss path's LCP pass reads the #178 match memo that `_best_match_locked` just filled, so the admission sequence still scans the bag once.
- **The miss cut is OFF by default, opt-in per route: `VLLM_MLX_BATCHED_MISS_CUT=1`** (also `true` / `yes`; unset, `0` or anything else = off). Unarmed, `fetch` is exactly main's: no miss record, no pop of `_divergence` on a hit, no extra prefill stop or checkpoint. **Why off:** the real-server check (below) found that splitting the cold prefill at the cut is not bit-identical to one segment on every hybrid's recurrent kernels. On a Qwen3.5-9B-4bit route the third templated request's T=0 output changed with the cut armed (identical with it off and on the deployed build); on the 27B-8bit target all three requests were byte-identical armed, unarmed and deployed. Same risk class as the #117 / #88 cuts, but new for this traffic, so a route takes it deliberately.
- **Intended opt-in:** the 27B-8bit route (the bank-transaction classifier traffic in Why), where it was verified byte-identical and 2.3 s faster per call.
- `VLLM_MLX_SSD_SYSTEM_KV_MAX_ENTRIES=<n>` (default 64, unchanged). The GB cap still applies. **Independent of the miss-cut flag:** a separate knob, read by `SystemKVSSDConfig` (so it also applies to SimpleEngine's SSD tier), with no effect unless a route sets it.

**Cost (armed routes only).** Miss cut: one extra prefill stop (extract + eval of the recurrent state, milliseconds) and one extra recurrent checkpoint per affected entry, ~150 MB on the 27B-8bit (ledger), in RAM: these ~2.1K chains are under #169's spill minimum, so it never reaches SSD. It is charged to the entry's `bytes`, so the RAM budget and relief see it. Hits inherit the cut by reference, so the bag holds about one copy per new LCP low, not one per entry (flood test below: one copy). 14B: no RAM. On disk, ~90 entries x ~85 MB ≈ 7.7 GB inside the existing 20 GB cap. Proposed 14B route env: `VLLM_MLX_SSD_SYSTEM_KV_MAX_ENTRIES=256` (the 20 GB cap binds first at ~235 such entries).

**Not addressed.** A news-summary job on the 27B-8bit shares only 157 tokens (< `partial_min` 256). That is 18-75 calls a day at ~0.7 s each, under a minute a day. Bigger levers sit in the clients, not here:
- both classifiers re-send the same items every day;
- both put the variable item before the fixed instructions. The 14B prompts share ~25 tokens; with the rules first they would share ~360 of ~520, and the 27B ones ~2,000 of ~2,100.

**Verification.**
- **Unit tests** (the cut tests arm the flag explicitly):
  - `test_177_miss_cut_is_off_by_default` pins the default and the accepted spellings.
  - `test_177_unarmed_a_shared_prefix_miss_is_exactly_main`: unarmed, a shared-prefix miss records nothing, prefills with only the uniform stop, stores no checkpoint at the split, and the next call misses again. `test_177_unarmed_a_hit_leaves_divergence_to_117`: unarmed, a hit leaves `_divergence` to #117.
  - Armed: `test_177_a_templated_miss_cuts_the_prefill_where_it_parts_ways` (the next templated call restores at the split), `test_177_no_miss_cut_under_the_floor_or_when_off`, `test_177_a_later_hit_drops_the_cut_a_miss_recorded`, `test_177_armed_miss_scan_reads_the_178_memo` (one LCP per entry across both passes).
  - `test_177_a_shared_system_prompt_flood_does_not_cut_per_request` (the reviewer's scenario): armed, 40 marker-less prompts under one 600-token prefix, each with a 0-40-token coincidental shared head, through a 4-slot bag. Result: 6 miss cuts (one per new LCP low, re-minted after the lowest holder is evicted), 33 of 40 restore at >= 600, one checkpoint copy in the bag, no leaked `_divergence` / `_pending`. Unarmed: all 40 restore 0, as on main.
  - `test_177_entry_cap_comes_from_the_env`.
  - Full suite after the merge of main (#172-#176, #178): 5584 passed / 32 skipped.
- **Real server** (spare ports, production route command and env, fresh SSD dirs; three non-streamed T=0 requests, each one user message of ~500 fixed tokens, a distinct item, ~1.5K fixed tokens):
  - 27B-8bit, armed: request 3 restores at 499/2079 and is 2.28 s faster than unarmed (4.15 s faster than request 1). Output byte-identical armed / unarmed / deployed.
  - Qwen3.5-9B-4bit, armed: request 3 restores at 499/2079 (0.63 s faster), but its T=0 output differs after ~100 characters of reasoning. Identical unarmed and deployed. This is why the default is off.
  - 14B dense, `VLLM_MLX_SSD_SYSTEM_KV_MAX_ENTRIES=256`, 90 distinct ~694-token prompts, restart, the same 90: 90/90 SSD promotes with restore > 0 (default cap 64: 60/90), tier 10.0 GB of its 20 GB cap. Only if pass 1 is paced (4 s gap here): sent back to back, the 16-slot spill queue drops ~70% of spills and only 22-24 of 90 promote whatever the cap.

## 178. `patch: match-memo` — one request's admission sequence scans the bag once, not once per question

**Files:** `vllm_mlx/batched_system_kv.py` (`open_match_memo` / `close_match_memo`, `_entry_lcp_locked`, `_ssd_probe`, `check_ssd` split into `_check_ssd_best`; callers `_best_match_locked`, `note_divergence`, `reconcile_generated`, `_ssd_reconcile_donor`; hooks `fetch_for_request` opens, `materialize_pending_restore` closes; stats `match_memo_hits`, `match_memo_ssd_hits`, `match_memo_open` (should read 0 when idle)), `vllm_mlx/system_kv_ssd.py` (`_SystemKVIndex.version`, `SystemKVSSDStore.index_version`), tests. Kill switch `VLLM_MLX_BATCHED_MATCH_MEMO=0` (default on).

**Why (issue #109 audit).** A request's add_request -> solo verdict -> admission sequence asks the bag the same question up to ~7 times with the same prompt (reconcile, the SSD-vs-RAM peek, the lazy peek, the divergence log, the admission peek, fetch), each a `common_prefix_len` per entry (O(prompt), about 1 ms per 100K tokens), and probes the SSD index twice for each of `check_ssd` and the reconcile donor. All of it runs on the generation worker between decode steps, so it stalls the batch.

**Fix.** A per-request memo, keyed on the request's prompt list *object* (held by strong reference, checked by identity plus (length, first, last) token):
- RAM: `{entry key: (chain length, lcp)}`. Entry keys are a monotonic sequence never reused, and a chain is never mutated: grow, absorb, supersede and SSD promote insert a NEW key, eviction removes the key, so a memo slot can only ever answer for the chain it was computed on. The length is checked anyway.
- SSD: the `lookup_prefix` + `lookup_shared` result (shared by `check_ssd` and the reconcile donor) and `check_ssd`'s scored candidate, each tagged with the index write version. `_SystemKVIndex` bumps it after every `insert_entry` / `delete_entry` commit (spill, supersede, capacity eviction, quarantine, reconcile); the version is read before probing, so a write that lands mid-probe invalidates.
- Lifetime: opened by `fetch_for_request` (re-opened when #139 reconcile replaces the prompt), closed at the end of every `materialize_pending_restore`, by `discard_pending` (abort, reject, recovery) and by `store`; at most 64 open regardless. Answers are identical to the unmemoised path; the counters (`hits`, `misses`, `ssd_unusable_skipped`, ...) move exactly as before.

**Measured (laptop M1 Pro, mocked bag, n=15 medians, same method as the #109 audit).** Real mlx-lm cache classes, 8 layers (6 KVCache + 2 ArraysCache), KV `(1, 2, N, 64)` bf16 shared by every entry. E chains of N tokens sharing a 20K system prefix, a checkpoint every 8K, a generated span over the last 5K, all spilled to a real SSD tier (writer drained). Prompt = chain 0's first P-1000 tokens + 1000 new ones (divergent from every entry). Flags: LAZY_RESTORE, RECONCILE_GENERATED, DIVERGENCE_LOG, SSD tier. Timed `fetch_for_request` + `solo_prefill_verdict` + `materialize_pending_restore` (the restore itself included in both).

| bag | before | after | saved | `common_prefix_len` calls | SSD probes |
|---|---|---|---|---|---|
| 1 x 50K, prompt 45K | 9.9 ms | 6.3 ms | 3.6 ms | 8 -> 3 | 4 -> 2 |
| 2 x 50K | 13.8 | 7.5 | 6.3 | 14 -> 4 | 4 -> 2 |
| 4 x 50K | 22.7 | 10.0 | 12.7 | 26 -> 6 | 4 -> 2 |
| 1 x 100K, prompt 90K | 20.2 | 12.4 | 7.8 | 8 -> 3 | 4 -> 2 |
| 2 x 100K | 28.3 | 14.6 | 13.7 | 14 -> 4 | 4 -> 2 |
| 4 x 100K | 44.3 | 19.7 | 24.6 | 26 -> 6 | 4 -> 2 |
| 8 x 100K | 67.7 | 24.2 | 43.5 | 50 -> 10 | 4 -> 2 |

Reproduce: `scripts/fork/bench_match_memo.py E N P [n]`, once with `PYTHONPATH` at the parent commit and once at this one. What remains is one scan per entry, one SSD probe pair, the `tuple`/`list` copies of the prompt and the restore build. Not measured: the Studio itself, and a production-size SSD index (the bench index holds only the E chains; a bigger index makes the halved probe cost worth more).

**Verification.** Unit tests `test_178_memo_serves_repeated_scans_with_identical_answers`, `test_178_memo_never_serves_a_stale_entry` (grow, evict-all, re-store under a new key, in-place prompt mutation), `test_178_ssd_probe_shared_until_the_index_changes`, `test_178_ssd_index_version_moves_on_every_row_write`, `test_178_memo_does_not_outlive_the_request`, `test_178_kill_switch`; invariant `test_178_match_memo_preconditions_hold` (never-reused entry keys, admission closes the memo, index version moves). A mutation that serves memo slots by position instead of entry key fails two of them. Full mocked suite green. No real-server check yet (laptop-only pass).

## 179. `patch: moe-decode-kernels` — opt-in port of the mlx-lm MoE single-token kernels (#2053 + #2054), default OFF, on no route

**Files:** `vllm_mlx/moe_kernels.py` (new), `vllm_mlx/moe_fusion.py` (`maybe_fuse` calls it after #96), `vllm_mlx/mlx_lm_compat.py` (two more candidates), `vllm_mlx/server.py` (`/v1/status` `moe_kernels`), `tests/test_moe_kernels_179.py` (new, 30), `tests/test_mlx_lm_compat_175.py`, `tests/test_fork_invariants.py` (`test_179_*`).

**Why (fork issue #111).** Two open mlx-lm PRs by pierreablin fuse the batch-1 MoE decode path:
- #2054 (`04ecae9`, `softmax_topk`): the router softmax and top-k in one kernel.
- #2053 (`8467a54`, `switch_glu`): one token's expert GLU, down projection and weighted sum in two kernels.

Measured on the Studio in a standalone `generate_step` loop (not the server): Qwen3.6-35B-A3B-4bit-DWQ, 4,058-token prompt, 256 tokens at T=0, n = 10-12 per variant, ranges not overlapping. Both kernels together on top of #96: **+14.2 % decode** (90.57 → 103.45 tok/s). Both kernels without #96: +14.3 %. Prefill unchanged. Full table: issue #111 and draft PR #132 (bench script `scripts/fork/probe_moe_kernels_111.py`).

**T=0 output changes when armed** (first difference at token 73 of 256 on the 35B; deterministic, same tokens on every run). The issue's kill gate is T=0 identity, so this ships OFF and the verdict stays "take them at the mlx-lm pin bump". This port exists so a route can try the win before then, deliberately.
- #2054 picks the top-k from the fp32 logits. Stock runs `argpartition` over the bf16-rounded softmax, so two logits one bf16 step apart round to the same probability, and stock breaks that tie by position while the kernel takes the larger logit. That happened in 17 of 160 random single-token cases on the real 35B layers. `test_bf16_probability_tie_can_pick_a_different_expert_set` shows the mechanism.
- #2053 rounds differently from `gather_qmm`: 1.3 % relative error worst case on the real layers, 1.1 % on the test model. That is bf16 accumulation order, not a bug.

**What it does.**
- `VLLM_MLX_MOE_DECODE_KERNELS=1` arms it (named after #96's `VLLM_MLX_MOE_GATEUP_FUSION`). Default OFF. With the flag off `maybe_fuse` imports the module (strings and functions only, no Metal) and returns, nothing is touched, and output is byte-identical to before (tested on a real tiny Qwen3.5-MoE model, with and without #96 armed).
- **Port.** The Metal source is upstream's (MIT, Apple Inc.), credited in the module. One edit: the gate/up kernel takes two more template ints, `ES` (rows per expert) and `GO` (gate row offset). Upstream's separate tensors are `ES=N, GO=0`, the same arithmetic as upstream. #96's fused `[up; gate]` tensor is `ES=2N, GO=N`. Checked once on the laptop against the upstream PR files at the 35B's shapes (2048→512, 256 experts, top-8, 4-bit g64) and three smaller ones: bit-identical, both layouts.
- **Memory cost: no second weight copy.** With #96 armed the kernel reads #96's fused tensor; without it, the module's own gate/up tensors. Per armed forward there is one K×N activation (8×512 bf16 = 8 KB on the 35B) plus the JIT pipeline state of one compiled function per (activation, group size, bits, layout).
- **Scope.** Only `Qwen3NextSparseMoeBlock` instances, the class the 35B-A3B runs (`qwen3_5`/`qwen3_5_moe` import it; Coder-Next is `qwen3_next` itself). Text path only. Every other MoE class (gpt-oss, gemma-4, GLM, qwen3_moe) is untouched.
- **Guards, kept from upstream, plus one.** One token per forward (`x.size == x.shape[-1]`), not training, Metal GPU, no `sharding_group`. For the combine kernel, also #2053's `can_combine`: SwiGLU, affine 2/3/4/5/6/8-bit, group 32/64/128, all projections alike, scales in the token's dtype (bf16/fp16), quantization biases, no linear bias, no global scale, D and N multiples of 16. If the combine guards fail, routing still uses #2054 and the experts run stock. **Fork difference:** upstream #2054 also routes prefill and multi-token forwards. Here prefill, a co-batched decode (B > 1) and an MTP verify step all run the stock path, byte-identical (tested). **But** mlx-lm holds the last prompt token back and runs it as the first one-token step, so for a request alone in its step that token's KV/SSM state, and every generated token's, is kernel-computed. Cached snapshots that include them (grown sessions, generated spans, #170 spills) differ in rounding from what an unarmed route stores, and the SSD tier carries them across a flag flip.
- **Per instance, not per class.** An armed block's `__class__` becomes a subclass of the stock class. `isinstance` still holds, and the mlx-lm class keeps its `__call__` (pinned in `test_179_*`).
- **Armed but cannot bind** (the #125 / #175 hook pattern). This covers a missing class, a stock `__call__` that no longer contains the lines the armed forward mirrors, and a load-time self-test on the model's own weights, run once per distinct expert quantization config (not only the first block: a mixed-precision quant needs other specialisations). It fails if either kernel raises, the routing is not exactly the stock top-k logits or its weights are more than 1e-2 off the stock softmax, or the combine is more than 5 % off `gather_qmm`. Each logs ONE ERROR naming what is missing, and the model runs with no kernels. Load never raises. If the body changed because mlx-lm already routes through `softmax_topk`/`.combine(`, the message says the flag is redundant.
- **mlx-lm symbols go through `mlx_lm_compat` (#175).** The block class and `SwiGLU` are resolver candidates: `qwen3_next.Qwen3NextSparseMoeBlock` (post-#2082 `mlx_lm.models.qwen3_next.layers`, 0.32.2 `mlx_lm.models.qwen3_next`) and `SwiGLU` (post-#2082 `mlx_lm.layers.common`, where `layers/moe.py` imports it from; 0.32.2 `mlx_lm.models.switch_layers`). Paths read from the upstream tree at `2d4df8d`, whose `Qwen3NextSparseMoeBlock.__call__` still contains every needle. A symbol that resolves nowhere is the same single ERROR, naming the symbol and every path tried. On the pin each lookup is the object the old import bound (asserted with `is`).
- **`/v1/status` → `moe_kernels`**, a sibling of #175's `moe_fusion` (`{armed, fused, skipped, error}`) with the same shape: `{"armed": <flag set>, "blocks": <MoE blocks running the kernels>, "skipped": <supported blocks found but left stock because the kernels could not bind>, "error": <why, or null>}`. Flag off: `{"armed": false, "blocks": 0, "skipped": 0, "error": null}`. A refusal before the model walk (class missing, body changed) reports `skipped: 0`, since nothing was counted; a self-test or install failure reports every block found.

**Verification (laptop only, no Studio access in this pass).**
- 30 tests in `tests/test_moe_kernels_179.py`, all running the real Metal kernels on a real tiny quantized Qwen3.5-MoE text model:
  - flag-off byte identity over prefill + 8 decode steps, stock and with #96;
  - flag-on within tolerance and not equal: combine 3 % bound (1.1 % measured), whole block 3 % where the expert sets agree (1.5 % measured), first decode logits 5 % (2.1 % measured);
  - fused layout bit-identical to separate;
  - prefill / B=2 / B=3×T=4 byte-identical to stock;
  - the tie mechanism, and routing weights within 1e-2 when the sets agree;
  - six refusal paths (one is a wrong-but-in-range routing, which the self-test now catches; the missing-class and missing-`SwiGLU` ones hide the symbol from the resolver, as #175's tests do): one ERROR each, model unchanged and still runs.
  - the status block after an arm, after a self-test refusal and with the flag off, and `/v1/status` carrying `moe_kernels` next to `moe_fusion`.
  - one self-test per distinct expert config (a mixed 4/8-bit model runs two).
- Plus `test_179_decode_kernels_cannot_arm_without_their_flag` and `test_179_kernels_resolve_through_the_compat_module_and_bind` (no hard-coded mlx-lm path in the module; on the installed mlx-lm the targets bind with no error).
- `tests/test_mlx_lm_compat_175.py`: the fake post-#2082 tree gains `layers/common.py` (`SwiGLU`) and the block in `models/qwen3_next/layers.py`; both new candidates resolve at the packaged path there and to the old objects on the pin.
- After merging `main` at `4bbb6540` (#172-#178): flag-off identity re-run (prefill + 8 decode steps, stock and with #96; the do-not-arm flag values; multi-token forwards byte-identical) all pass. Full mocked suite 5618 passed / 32 skipped. Changed-lines black and ruff F821/F401 clean.
- **Not measured through the server.** The +14 % is the standalone loop. Nothing has run on a real route, under BatchedEngine (where B > 1 steps fall back), or with the MTP drafter. **Not enabled on any route.**

**Reconciled with #175 (`mlx_lm_compat`)** in the merge of `main` at `4bbb6540`: see the resolver and `/v1/status` bullets above. The draft's guesses were both wrong on the upstream tree: the block moves to `qwen3_next/layers.py` (the package `__init__` exports only `Model`/`ModelArgs`), and `SwiGLU` is defined in `layers/common.py`. `moe_fusion.py` merged without a conflict (#175 changed `fuse_moe_gate_up` and `FusedSwitchGLU`, this patch only `maybe_fuse`). The kernels read `FusedSwitchGLU` by its `gate_up_proj`/`down_proj`/`activation` attributes, which #175 did not change.

**Retire** at the mlx-lm pin bump that merges #2053 and #2054. The needle check then refuses with the "redundant" hint, and the upstream path takes over (with its own new T=0 baseline).

## 180. `patch: text-mtp-2082-tree` — the text drafter binds the qwen3_5 model tree of both mlx-lm layouts

**Files:** `vllm_mlx/mlx_lm_compat.py` (`text_tree`, `TextTreeView`), `vllm_mlx/text_mtp.py`, `vllm_mlx/patches/qwen3_next_mtp.py`, `tests/test_text_mtp_160.py`, `tests/test_fork_invariants.py`, `tests/test_moe_kernels_179.py`.

**Why (issue #118, step 3 of its order of work; B2 in the verdict).** #175 made the drafter's *symbols* resolve on mlx-lm's post-#2082 layout, but the qwen3_5 *tree* changed shape too, so on the next mlx-lm release the #160 drafter on the 27B-8bit route would disable itself at load ("exposes no hidden-state model") and the route would decode plain:

| what the drafter walks | 0.32.2 | mlx-lm main (`6fe0ce48`, past #2082) |
|---|---|---|
| text model (`TextMTP.lm`, `drafter.reset(lm)`) | `Model.language_model` (`TextModel`) | gone; nearest is `Model` itself |
| inner model, called for hidden states (`lm.model(x, cache)`) | `TextModel.model` (`Qwen3_5TextModel`) | `Model.model.language_model` (`Qwen3_5TextModel`, body unchanged); `Model.model` is `Qwen3_5Model`, not callable, no `embed_tokens` |
| recurrent layers (`_supports_recording`, #162 pricing) | `lm.model.layers[i].linear_attn` | `Model.model.language_model.layers[i].linear_attn` (same class, same body) |
| head (`_head`) | `lm.args.tie_word_embeddings`, `lm.model.embed_tokens`, `lm.lm_head` | `Model.args.text.tie_word_embeddings`, inner `embed_tokens`, `Model.lm_head` |
| what mlx-vlm's `AutoregressiveMTPDraftModel.bind` finds | `lm.model.embed_tokens`, `lm.lm_head` | on the bare `Model`: nothing (`AttributeError`) |
| `GenerationBatch` (`_step`, `extract_cache`, `filter`, `extend`) | | identical class body |

**What.**
- `mlx_lm_compat.text_tree(model)` returns `(text_model, how)`, the object with the legacy `TextModel` surface (`.model`, `.args`, `.lm_head`):
  - **legacy**: `model.language_model`, the very object #160 used (`getattr(model, "language_model", model)`), so **0.32.2 behaviour is unchanged** (an invariant asserts `is`);
  - **packaged**: a `TextTreeView` over `model.model.language_model` + `model.args.text` + `model.lm_head` (None when tied). It has no `language_model` or `embed_tokens` of its own, so mlx-vlm's `bind` lands on the inner `embed_tokens` and that `lm_head`, the same objects it binds on the old tree;
  - **flat**: `model` itself (the old fallback).
  It matches shape only and never raises. A packaged tree without `args.text` returns None with a message naming it.
- `text_mtp`: `ensure_loaded` and `_round_state_bytes` (#162) walk through `text_tree`. Everything downstream (`lm.model(...)`, `_head`, `_supports_recording`, `drafter.reset(lm)`) is untouched and gets the same surface on both layouts.
- **Failure semantics stay #175's:** a tree the walk cannot bind is one ERROR (`[text-mtp] DISABLED: load failed: TypeError: ... exposes no hidden-state model (<what is missing>)`), `disabled: true` + `disabled_reason` in the mtp stats, the drafter is never loaded, and nothing raises into model load or the batch-generator build. The same holds for the head (review fix): a walked tree without text args, or untied without an `lm_head`, is refused at load (`... is untied but exposes no lm_head (<how>)`). Before, mlx-vlm's `bind` silently fell back to the embedding as the drafter's head and `_head` then failed every round until the error-count disable. A real loaded model always has its head, so nothing changes on a live route.
- **Built-in Qwen3-Next MTP** (`qwen3_next_mtp.py`, `--enable-mtp`, no route uses it): its masks and `Qwen3NextDecoderLayer` come from the resolver. The qwen3_next tree itself did not change, so that is the whole fix. A miss is still an ImportError (`MlxLmSymbolMissing`) at injection, as before.
- **Tests that hard-coded the old tree:** `test_text_mtp_160.py` takes its `mtp.lm` from `text_tree`. `test_moe_kernels_179.py` builds its fixture as `Model` when `TextModel` is gone and takes the block class from the resolver. The two `test_179_*` invariants do the same. None of this changes anything on 0.32.2.

**Not done (listed for the release; #118 rows E and C):**
- **Built-in Qwen3.5 MTP** (`patches/qwen3_5_mtp.py`, no route uses it). It subclasses `TextModel` and patches `__call__`/`mtp_forward` against `self.model.embed_tokens` and `self.args`. On the new tree that is a port of the subclass onto `Model` (inner = `self.model.language_model`, args = `self.args.text`), plus its callers, and it needs real MTP weights to verify. Left as is, it still fails **loudly** at injection (`from mlx_lm.models.qwen3_5 import TextModelArgs` is an ImportError). Routing only its imports through the resolver would have moved that failure to the first forward, so they were left alone on purpose.
- **`text_model_from_vlm.py`** (SimpleEngine only; every vision route is BatchedEngine). It needs a design change (#118 row C): no class on the new tree has the old `model.*` + `lm_head` layout, so it needs a fork-side wrapper or a weight-key remap. Until then it returns None and SimpleEngine falls back to the cacheless MLLM path, which is the existing silent fallback, unchanged by this patch.

**Verification (laptop only, mocked/tiny random-weight models; no real weights, no Studio).**
- New layout: a scratch venv with the shared venv's Python 3.12.12, mlx 0.32.4 and every other package at its shared-venv version, plus mlx-lm from GitHub `main` at `6fe0ce48c90cec11f2c305830ceba461051c33b2` (`0.32.3.dev22`). `uv pip check` is clean.
- `tests/test_fork_invariants.py` + `tests/test_text_mtp_160.py` + `tests/test_moe_kernels_179.py` + `tests/test_mlx_lm_compat_175.py` are green on **both** layouts: old 364 passed; new 363 passed / 1 skipped (#175's legacy-only identity test).
  - `test_180_text_mtp_binds_the_installed_qwen3_5_tree[tie]` is the invariant, with no importorskip. On the installed mlx-lm it requires the walk to match `mlx_lm_compat.layout()`, the recording check to pass, `_head(lm, lm.model(x))` to equal `model(x)` exactly, mlx-vlm's real `bind` to land on the inner `embed_tokens`/`lm_head`, and #162 pricing to be non-zero. On 0.32.2 it also asserts `lm is model.language_model`.
  - `test_180_qwen3_next_builtin_mtp_injects_on_installed_mlx_lm` injects into a tiny qwen3_next model. Logits must equal stock, and the hidden state and `mtp_forward` must have the right shapes.
  - `test_text_mtp_160.py` `test_180_*` cover four things: `ensure_loaded` end to end (the drafter's `reset` gets the walked object, and the stream and cache equal plain decoding), the packaged view on a faked post-#2082 tree, an unbindable tree (one ERROR, disabled, never loads, never raises) and #162 pricing on the packaged tree.
- Full mocked suite on the old layout: 5625 passed / 32 skipped (30 deselected by `pytest.ini`). It was not run in full on the new layout, where #118's other rows (C, E, the `sys.modules` fakes) are still open.
- **Not run:** the real 27B-8bit + Qwen3.8-27B-MTP drafter on either layout. The check is in the PR: on the Studio, prod venv, spare port, show drafter `disabled: false`, the acceptance rate, decode tok/s and T=0 byte identity against production; then the same in a scratch venv on the mlx-lm release.

## 181. `patch: vision-unified` — images through the TEXT scheduler (`--vision-unified`, default OFF)

**Status: stages 1-3 built, laptop-verified and Studio-checked on the 27B-8bit (PASS); not enabled on any route.** Not the two-scheduler design of draft PR #141 (`feat/vision-split`, rejected by the owner): one engine, one scheduler, one batch.

**Stage 1 — numerical proof (passed, laptop, `mlx-community/Qwen3.5-0.8B-4bit`).**
- **Files:** `vllm_mlx/vision_unified.py` (new), `scripts/fork/vision_unified_parity.py` (new), `tests/test_vision_unified_181.py` (new), `tests/test_fork_invariants.py` (`test_181_*`).
- **How positions reach mlx-lm's class, with no site-packages edit and no upstream-file seam.** Qwen3.5 attention uses interleaved 3-axis MRoPE (`mrope_section`, e.g. `[11, 11, 10]`); mlx-lm's text class applies plain 1-D RoPE at `cache.offset`. When all three axes are equal (text) the two are the same function, so only two things differ for a media request: the per-token 3-axis positions of the prompt (image tokens get their T/H/W grid), and a constant shift `delta = max_position + 1 - prompt_len` (negative: an image of `h*w` tokens advances positions by `max(h, w)`) for every token after the last image, decode included.
  - `install_mrope(text_model, mrope_section)` wraps each full-attention layer's `nn.RoPE` in `MRoPEDispatch`. Outside `mrope_positions(...)` it calls the wrapped `nn.RoPE` with the same arguments. Inside, it rotates the first `dims` features (half-split pairing) by explicit `(3, B, L)` positions, matching mlx-vlm's `Qwen3_5RotaryEmbedding` to 6e-6 (fp32).
  - The delta needs no dispatch at all. mlx-lm's `BatchKVCache` uses `offset` only as the RoPE position (mask and buffer index use `_idx` and `left_padding`), and `filter`/`extend`/`trim`/decode carry it per row. `install_batch_cache_delta()` patches `BatchKVCache.merge` (adds a row's `rope_delta`, stamped on its single-row `KVCache` layers, to that row's offset). Rows without a delta get no extra op.
  - Both are installed only by `--vision-unified`; nothing in the module runs at import.
- **Results** (`vision_unified_parity.py`, 16/16):
  - text-only, patches installed vs not: logits **bit-identical** (max |d| = 0.0), greedy tokens identical single-stream and through `BatchGenerator` (2 rows).
  - image prompts, mlx-lm text model + mlx-vlm's merged embeddings + MRoPE positions vs mlx-vlm's own forward (one image L=219 delta=-182; two images L=415 delta=-364; image then a later text turn L=242): **greedy tokens equal** on all three (full answers, up to 17 tokens). Logits are not bit-equal, and cannot be: the two stacks are not bit-equal on plain text either. Tolerance asserted: mean |d| over all positions <= 2x the text-stack floor (mlx-vlm vs mlx-lm on a text prompt of the same length). Measured mean |d| 0.057 / 0.062 / 0.066 vs floor 0.034 / 0.035 / 0.035 (1.7-1.9x); last-position max |d| 0.66 / 0.97 / 0.81 vs a text floor max of 0.33. Negative control: the same embeddings with 1-D positions give mean |d| 0.42-0.51 (7-8x worse), so positions are doing the work.
  - through a real `BatchGenerator` next to a text row: the media row (prefilled out of band to the last token, or to the end of the image with the trailing text prefilled in the batch) produces mlx-vlm's tokens, and the text row's tokens equal the text row alone. (The stage-1 `extract` patch was later removed; see stage 3.)

**Stage 2 — media requests through the text scheduler, uncached (passed, laptop).**
- **Files:** `vllm_mlx/vision_unified_engine.py` (new: engine, config check, server seams), `vllm_mlx/vision_unified.py` (`MediaInputs`, `MediaRows`, scheduler hooks), thin seams in `scheduler.py` (add_request: a media request skips the cache fetch; `_schedule_waiting`: encode + out-of-band prefill, plain insert, no cacheless retry; `_process_batch_responses` and `_cleanup_finished`: no extraction, no store), `batched_system_kv.py` (`capture_checkpoints` skips media rows), `text_mtp.py` (drafter bypass `media_row`; `count_bypass` takes a new key without pre-registering it, so text routes' stats keys are unchanged), `server.py` (per-request MLLM message prep and the #65 guard through `request_is_mllm`/`engine_serves_media`, the `load_model` branch, `/v1/status` `vision_unified` only when present), `cli.py` (`--vision-unified`), `scripts/fork/e2e_vision_unified.py` (new), `tests/test_vision_unified_181_engine.py`, `tests/test_vision_unified_181_scheduler.py` (new).
- **One load, one scheduler.** `VisionUnifiedEngine` is a `BatchedEngine(force_text_only=True)` whose `_prepare_llm_model` loads the checkpoint once through mlx-vlm, builds the text model with `build_text_model(enable_mtp=False)` and puts it in the outer `mlx_lm.models.qwen3_5.Model` class a `--text-only` load builds (no new arrays; every fork hook that walks the tree sees the `--text-only` shape). The tokenizer is the one `--text-only` gets (mlx-lm `load_tokenizer`, config eos ids, the Qwen3 `<|im_end|>` override, custom template, `VLLM_MLX_CHAT_TEMPLATE_FILE`), a separate object from the processor's.
- **A media request.** `chat()` renders the template with `{"type": "image"}` parts (the tokenizer's template emits the vision placeholders; the engine refuses with 400 `media_not_supported` if the rendered prompt has a different number of image placeholders than images). The processor (`prepare_inputs`, off the event loop, numpy out) expands the placeholders and produces pixel values and grids. The expanded ids go to `AsyncEngineCore` as the prompt, so the prompt ceiling (#50) and every admission gate count image tokens; the `MediaInputs` rides on `Request.images` (attached by prompt-list identity in a wrapper around `EngineCore.add_request`; no `engine_core.py`/`request.py` change). (Superseded by "Chunked media prefill" below.) At schedule time, on the generation worker, `MediaRows.prefill` runs mlx-vlm's `get_input_embeddings` (vision tower + merge + `get_rope_index`), prefills through the end of the last image (its `vision_end` included) into a fresh single-row cache with MRoPE positions, stamps the delta and returns the trailing tokens; the scheduler inserts them like a prefix-cache hit. A failed encode/prefill finishes only that request (`error_kind=media_error`, 503 shape); there is no "retry without cache" for a media row (it would prefill placeholder ids without the image).
- **Bypassed in this stage (correct but cold):** every cache read (fetch) and write (prompt-only store, finish extraction/store, checkpoint captures) for media requests. Abort, disconnect and the error-recovery ladder treat a media row as any other row; the processed pixels stay on the request until it finishes (so a cache-error reschedule re-encodes), the embeddings and the out-of-band cache are dropped once inserted.
- **Text MTP drafter / speculative sampling:** bypassed for a media row (counted `bypass_counts.media_row`); the row decodes plainly. Detection is the cache itself: a row whose `offset != _idx - left_padding`. The drafter only speculates for single-row batches anyway, and greedy verification makes T=0 output the same either way; acceptance on image context is unmeasured, so bypass is the safe choice.
- **Refused at startup, never degraded** (`check_vision_unified_config`, in the CLI before any download and again in `load_model`; `checkpoint_support` on the config): no `--continuous-batching`; `--text-only`; `--mllm`; residency (`--auto-unload-idle-seconds`, `--lazy-load-model`); an MLLM draft model; `--enable-mtp`; `--compile`; `--models-config`; `--max-kv-size` (rotating caches do not carry the delta); `--chunked-prefill-tokens`; `VLLM_MLX_MOE_GATEUP_FUSION`; a checkpoint without `vision_config`, a text `model_type` outside `qwen3_5`/`qwen3_5_moe`, no 3-axis `mrope_section`, or non-interleaved MRoPE; `build_text_model` returning None.
- **Results.** Mocked: a media request through the REAL `Scheduler` (tiny random Qwen3.5, batched system-KV on, a fake vision model with mlx-vlm's `get_input_embeddings` shape) decodes the single-stream MRoPE reference tokens while a text request in the same batch decodes exactly what it decodes alone; the media row is never fetched, stored or checkpointed; a failed encode rejects only that request. Real server (`e2e_vision_unified.py`, laptop, 0.8B, `E2E_STAGE=2`): 30/31 on the first run, the miss being the script's own counter threshold (7 media requests counted, threshold 8: the disconnect probe can abort before it is scheduled; threshold now 7). Text byte-identical to `--text-only` and with identical `cached_tokens` on all five text cases (incl. 1378/1379 re-send hit) and Anthropic; red/blue/two images in order/image in an earlier turn/Anthropic image all answered; video 400; concurrent image + text both finish and the text equals the reference; disconnect mid image stream leaves 0 running/0 waiting and the next image request answers; a ceiling of 80 tokens 400s the 88-token image prompt and serves the 25-token text one; no traceback. Metal active after load: 0.42 GB `--text-only` vs 0.63 GB unified (the 0.2 GB vision tower).

**Stage 3 — caching for media requests (passed, laptop).**
- **Files:** `vllm_mlx/vision_unified.py` (`media_cache_key`, `key_media_request`, `insert_media_row`, restore-aware `MediaRows.prefill`), `vllm_mlx/vision_unified_engine.py` (the key is computed with the processed inputs), `scheduler.py` (the stage-2 seams now test `media_uncached`; a keyed media row is inserted through `insert_media_row`; `all_tokens` gets the real ids, never the key), `batched_system_kv.py` (the capture skip tests `media_uncached`), `tests/test_vision_unified_181_cache.py` (new), `docs/fork/vision-caching.md`.
- **The key.** `media_cache_key` replaces the k-th image-placeholder run of the prompt with negative values derived from SHA-256(image content digest + its `(t, h, w)` grid) (the #142 digest: full bytes of a data URL/file; an `http(s)` URL has none, and such a request stays uncached). The scheduler adopts it as the request's `prompt_token_ids`, so the unchanged batched system-KV matches, stores, checkpoints and spills on it (the SSD index stores int32 tokens; the fingerprints fit). The real ids still go to the model and to `all_tokens` (logits processors). Same image + same text -> same key; another image, or the same bytes at another grid, parts at its first placeholder, so only the text before it (1-D positions, delta 0) can be shared. Text keys hold no negative values, so text never matches into an image span, and a media request can restore a text entry's prefix (the system prompt).
- **The delta is not a separate field; the key fixes it.** The grid is in the fingerprint, so a key prefix determines every MRoPE position up to its end. An entry is a delta-free snapshot (stock `BatchKVCache.extract`; the stage-1 extract patch was removed so text extraction gets no extra sync), and a media restore recomputes the delta from the request's own positions (`get_rope_index` on ids + grids). An entry therefore cannot be restored with a delta other than the one it was made with: a request with other positions has another key. Pinned by `test_181_different_images_never_share_a_key_past_the_image` and `test_181_snapshots_carry_no_rope_delta`.
- **A restore of `n` tokens.** If it covers the last image (`n >= cut`), the vision tower does not run at all; the delta is computed from the grids and the rest is ordinary batched prefill. Otherwise `[n, cut)` is prefilled out of band into the restored cache (the vision tower runs for the whole prompt; per-image partial encoding is not done). After an out-of-band prefill the recurrent state at the end of the last image is checkpointed (`note_scheduled` + `capture_segment`), and the row is inserted as one segment at its absolute start, so the prompt-end checkpoint and the finish store land where a text row's would.
- **Results.** Mocked (tiny model, real scheduler + bag): a re-send restores past the image, skips the encode and decodes the cold tokens; a follow-up turn (prompt + output + new text) restores at least the previous prompt and decodes what a cold run decodes; a different image with the same text restores nothing past the image and decodes its own cold tokens; a text request with the same ids never matches into the media entry; an unkeyable request stays cold. Real server (`e2e_vision_unified.py`, laptop, 0.8B, 1.4K system prompt + image): first image turn restores 1356 (the system prompt a text request stored); its re-send 1443/1444 with the same answer; the follow-up text turn 1425/1464 (the image-end checkpoint: the re-rendered assistant turn diverges before the prompt-end one, as on text); the same text with another image 1356/1444 (system only) and the right colour; that image's re-send 1443/1444; 3 re-encodes skipped. All e2e checks passed (the count was misreported as 35; the script had 30 checks then), no traceback.

**Answers (laptop; no Studio in this pass).**
- **Drafter / speculative sampling:** bypassed for media rows (stage 2). Not run with a real drafter.
- **`qwen3_5_moe`:** same route in code (same mlx-lm `TextModel`, same attention module, `build_text_model` supports it; `checkpoint_support` accepts it). **Not verified**: no small MoE vision checkpoint is cached and none was downloaded. The live 35B route's DWQ checkpoint has no vision tower (PR #141's config reading), so it cannot be a unified route at all.
- **Multi-image and image-in-later-turn:** verified (stage 1 numerics; e2e two images in order, image in turn 1 answered in turn 2).
- **Video/audio:** 400 `media_not_supported` (verified for video; audio takes the same branch).
- **Extra resident memory:** the vision tower (0.21 GB on the 0.8B: 0.42 -> 0.63 GB active after load; 0.92 GB bf16 on the 27B-8bit per its checkpoint), plus per media request the transient vision activations and merged embeddings during its prefill and the host-side pixel array until it finishes. No second copy of the text weights; no separate vision cache budget (media KV lives in the batched system-KV under the route's budget).
- **What of mlx-vlm is still needed:** the load (vision tower + processor), `prepare_inputs` (image loading/resizing/patching, placeholder expansion) and `get_input_embeddings` (vision tower, merge, `get_rope_index`). The processor's chat template is not used: the text tokenizer renders.
- **Custom templates (`VLLM_MLX_CHAT_TEMPLATE_FILE`):** the prompt is rendered with the route's text template, so the file applies to image requests too. The 27B-8bit file in the deploy repo renders `{"type": "image"}` as `<|vision_start|><|image_pad|><|vision_end|>` (read, not run), like the stock template. A template that renders no placeholder, or a different count, gets a 400 rather than an image the model never sees.

**Not done / known limits.**
- The vision encode is atomic: it holds one scheduler step (measured on the 0.8B below; unmeasured on the 27B). The rest of a media prefill is chunked (see "Chunked media prefill").
- Admission and relief price image tokens (they are in the prompt) but not the vision tower's activations.
- mlx-lm post-#2082: `build_text_model` returns None (#180 / #118 row C), so the route refuses to start at that pin bump.
- SSD tier with media keys: not exercised (no SSD dir in the e2e).
- `--max-kv-size`, `--enable-mtp`, `--compile`, residency, chunked legacy prefill: refused.

**Verification (after the chunked-prefill change).** Mocked: `tests/test_vision_unified_181*.py` 39 tests (`_181` 10, `_engine` 10, `_scheduler` 4, `_cache` 9, `_chunked` 6), plus `test_181_*` in `test_fork_invariants.py` (6). Full mocked suite 5676 passed / 33 skipped / 30 deselected. Real (laptop, `mlx-community/Qwen3.5-0.8B-4bit`): `vision_unified_parity.py` 16/16; `e2e_vision_unified.py` 32/32 at the default `--prefill-step-size` and 32/32 at 512. The 32 checks are 30 + the long-prompt image answer + `/health`.

**Review fixes (independent review of PR #144).** (1) #139 reconcile is skipped for media requests (`fetch_for_request`): it rewrites `prompt_token_ids`, which on a media request is the content key, and a length-changing splice misaligned the key with the real ids the media prefill continues (wrong context on a follow-up whose earlier answer re-rendered with other whitespace; the 27B-8bit route arms reconcile). (2) An unkeyed media request takes no #131 admission re-match and its solo verdict prices no restore: the re-match built a restore copy the media prefill then ignored and left `cached_tokens` reporting it. (3) `vision_unified` imports `mlx.nn` lazily: the module is imported on every route, and the no-MLX CI job's stub has `mlx.core` only (CI was red). Tests: `test_181_reconcile_never_splices_a_media_key`, `test_181_unkeyable_media_takes_no_admission_rematch` (both red without their fix). The e2e prints 30 checks at stage 3 (30/30 pass), not 35.

**Chunked media prefill (review item 4, fixed before any Studio run).** The out-of-band prefill used to run as one synchronous block inside one scheduler step and covered everything up to the end of the last image, the text before the first image included. Every other row's decode waited, aborts could not interrupt it, #48 relief did not run during it, and no #88/#126 checkpoints were taken in that prefix. Now a media request has three parts:
- **Text before the first image** is an ordinary `BatchGenerator` row, inserted through the same cuts `insert_segmented` makes (#88 message boundaries from the rendered prompt, #126 end-of-system, #117 divergence, the uniform interval), plus one forced cut at the first image. It prefills in `prefill_step_size` chunks next to decode, with relief once per step and checkpoints at its segment ends, like a text row. When its last prefix segment ends, the row is extracted (cache at exactly the first image) and removed from the batch. One extra placeholder token sits in the row so that it never moves to generation; it is never prefilled.
- **The image span** `[first image, end of the last image)` is a job on `MediaRows`. Each scheduler step does one unit of media work, after the batch's own step: the vision encode (`get_input_embeddings`, atomic) or one `prefill_step_size` chunk with embeddings + MRoPE positions. So other rows decode between chunks, an abort lands at the next step (`_do_abort_request` drops the job), and relief runs before every chunk. One job advances per step (oldest first). A failed chunk rejects only that request (`media_error`), except "Insufficient Memory", which goes to the step's ordinary OOM recovery like a text prefill. Generation-error recovery and cache-error reschedule drop all jobs: aborted requests are gone, and rescheduled ones are re-planned and re-encoded.
- **Text after the last image** joins the batch as a row again (cache with the delta; checkpoint at the image end), through the same segmented insert at its absolute start. Message boundaries in it are checkpointed.
- **Which boundaries are checkpointable:**
  - Before the first image and after the last image: all of them. Positions there are 1-D, or 1-D + delta, both fixed by the key prefix.
  - Inside an image span: none on purpose. A restore that ends inside an image still has to run the vision tower for that image, so a checkpoint there would save prefill but never the encode, and it would cost a recurrent-state copy per chunk.
  - The image end is checkpointed. A restore exactly at the first image (another image after the same text) starts the job directly, with no prefix row.
- **Measured** (laptop, 0.8B; `e2e_vision_unified.py`: a 600-token text stream decoding while a ~9.9K-token request is sent):

  | Extra request | Longest inter-token gap, step 2048 (median ~4.9 ms) | step 512 |
  |---|---|---|
  | none | 13.5 ms | 13.5 ms |
  | long system prompt, text only | 1106 ms | 302 ms |
  | long system prompt + image, new code | 1106 ms | 304 ms |
  | long system prompt + image, before this change (`f7cc373d`) | 5326 ms | not run |

  An image request now stalls a decoding stream exactly as much as a text request of the same length: one prefill chunk.
- **Vision encode** (the one atomic piece), 0.8B, n=3: 27-45 ms at 256 px (64 tokens), 68-70 ms at 448 px (196), 436-441 ms at 1024 px (1024), 1470-1491 ms at 1536 px (2304). It grows faster than linearly with image tokens. It is unmeasured on the 27B; its tower is ~4.6x the 0.8B's by weight (0.92 vs 0.2 GB), so expect a large image to hold one step for several seconds there.
- **Minors from the review, fixed:**
  - The go-cold branch resets `cached_tokens` and `cache_hit_type`.
  - The drafter bypass keys on a registry of media-row uids, so a delta-0 media row is bypassed too, and the per-step GPU read of the offsets is gone.
  - `/health` on a unified route reports `model_type: "mllm"` and `serves: ["text", "image"]`; it is unchanged elsewhere.
  - The placeholder-count 400 names both causes (the template, or a literal placeholder token in the text).
  - The e2e count is corrected (see Verification).
- **Tests** (`tests/test_vision_unified_181_chunked.py`, 6):
  - With `prefill_step_size=4`, a media request with a 40-token prefix and a 17-token image span never runs a forward longer than one chunk. A decoding text row gets a token in every step, and the media row still decodes the single-stream reference tokens.
  - The text before the image gets a checkpoint at the first image, and another image after the same text restores exactly there.
  - An abort mid-span drops the job at the next step, with no further media forward.
  - Relief runs before every image chunk and during the prefix.
  - The delta-0 drafter bypass works.
  - The go-cold reset works.

**Studio check on the 27B-8bit (PASS, PR #144 verdict; head `47ee0d70`, the route's real env on a spare port).**
- Text is byte-identical to `--text-only`, with the same `cached_tokens`, on every probe (short, 5.3K system prompt and its re-send, parallel tool calls and their follow-up, Anthropic, thinking on).
- Decode at 5.3K: 21.77 vs 21.87 tok/s (-0.5%, n=3). The drafter counters are identical; image rows are bypassed (`media_row` 244 / 324).
- Image answers are correct (colours, both orders of two images, an invoice, a 2048² page behind a 23K prompt).
- The image chain hits past the image warm and after an SSD restart (6469/6476).
- Active memory after load: +0.92 GB.
- **Vision encode, the one atomic step:**

  | Image | Image tokens | Encode |
  |---|---|---|
  | 256² | 64 | 0.05-0.10 s |
  | 1024x512 | 512 | 0.24 s |
  | 1024² | ~1024 | 0.53 s |
  | 2048² | 4096 | 4.2 s |
  | 4096² (processor maximum) | 16,384 | **49.1 s** (every other row waits) |

- **Peak memory:** 43.6 GB with a 2048² image behind a 23K prompt co-batched next to a stream, vs 38.5 GB for the same-length text. That is +5.1 GB. There was no relief, OOM or swap growth.

**Per-image token cap (`VLLM_MLX_VISION_MAX_IMAGE_TOKENS`, default 4096; `0` = the processor's own limit, 16,384 on Qwen3.5/3.8).**
- **How it caps.** At load, `apply_image_token_cap` lowers the route's image processor `max_pixels` to `cap x (patch x merge)²` (32² px per token on Qwen3.5). An image above the cap is downscaled by the processor's own `smart_resize`: aspect kept, both sides floored to the 32 px grid, so it encodes to at most `cap` tokens. It is never rejected. Grid, MRoPE positions and pixel values all come from the same resize.
- **Refused at startup:** a malformed or negative value (CLI check and load); a cap below the processor's minimum (64 tokens); a processor without `max_pixels`/`patch_size`/`merge_size` unless the cap is 0.
- **Cache.** The fingerprint is seeded with the post-resize grid, so it follows what is encoded. The same bytes under two caps that both resize give two grids and two keys, which part at the first placeholder. An image under the cap gets the processor's unchanged grid, so its key is byte-identical to before.
- **Counting.** The prompt ceiling and admission read the processor's output ids, so they count the post-resize tokens. `/v1/status` `vision_unified.image_cap` reports the cap, the processor maximum, `max_pixels` and the token size; `media_images_downscaled` counts images the cap shrank.
- **Off the flag** nothing reads the knob: only `vision_unified_engine.py` references it (test). MLLM routes keep the processor limit.
- **What the default costs:**
  - Encode is bounded at about the measured 4.2 s on the 27B-8bit, not the 49 s at the processor maximum.
  - Peak memory: the +5.1 GB measured above with a 2048² image is the cap-sized case.
  - Detail:
    - Up to 4096 tokens (~4.2 Mpx: 2048², 2560x1600) is untouched.
    - A 3840x2160 screenshot (8100 tokens) is downscaled by ~0.71 linear to ~2730x1536.
    - A 5120x2880 screenshot by ~0.53.
    - An A4 page at 300 dpi (2480x3508, ~8500 tokens) by ~0.69, i.e. to ~207 dpi.
  - Small UI text and fine print lose legibility in proportion. A route that reads dense documents or high-DPI screenshots may want 8192 (about 4x the encode time, unmeasured on the 27B; the encode grows faster than linearly) or 0.
- **Tests** (`tests/test_vision_unified_181_imagecap.py`, 9, using mlx-vlm's real `Qwen3VLImageProcessor` without weights):
  - default and env parsing;
  - an over-cap 4096x2048 image (8192 tokens) encodes to ≤ 1024 tokens with its 2:1 aspect;
  - an under-cap image keeps its grid and its byte-identical key;
  - the same image under caps 4096 and 1024 never shares a key past the first placeholder;
  - cap 0 leaves `max_pixels` alone;
  - the refusals;
  - the downscale count;
  - only the unified engine module reads the knob;
  - the CLI config check refuses a malformed value.
  - Plus invariant `test_181_image_cap_follows_the_encode_not_the_bytes`.
- **Laptop e2e:** the unified session runs with a cap of 256 (`E2E_IMAGE_CAP`). A 1024² image (1024 tokens uncapped) is answered "green" at 257 tokens; its re-send restores 1635/1636 with the same answer; `media_images_downscaled` is 2. The 256 px probes (64 tokens) are untouched, and every earlier check is unchanged.

**Parity on larger checkpoints: C3 on the 4B is a bf16 near-tie, not a bug (2026-11-27, Studio).**
- **Finding.** `vision_unified_parity.py` C3 failed on `Qwen3.5-4B-4bit` (the trailing text prefilled through the batch answered `' red'`, mlx-vlm `'Red'`). It failed the same way on both package sets (mlx 0.32.4 / mlx-vlm 0.7.12 and 0.32.5 / 0.8.1). The 16/16 was measured on the 0.8B only.
- **Margins (bf16, first token, "one image" prompt, L=219, delta -182, cut 201).** On mlx-vlm the top four are `'Red'` 23.75, `' red'` 23.5, `'red'` 23.375, `' Red'` 22.875. That is a 0.25 margin, two bf16 steps at that magnitude. In the batch, `' red'` leads `'Red'` by 0.25 (logprobs -1.0 vs -1.25). The text-stack floor at the last position is 0.41.
- **The batch is not the cause.** A single stream with no `BatchGenerator` flips the same way when it uses the batch's chunk shape: media prefill to the image end, then the trailing text minus its last token, then the last token. Prefilling the trailing text in one forward keeps `'Red'`, with 3-axis MRoPE positions or with `nn.RoPE` at offset + delta alike. Positions after the image are 19..36 on all three axes, the expected `L - 1 + delta` = 36. Embeddings are bf16 on both paths, and the trailing embeddings are bit-equal to `embed_tokens`.
- **float32 decides it.** With every activation in float32, the following all give `' red'` (margin 0.456 over `'Red'`) and agree to max |d| ≤ 0.002: mlx-vlm, the whole-prompt MRoPE path, every split variant, the media row alone in the batch, next to a text row in either order, and the C1 shape. So mlx-vlm's bf16 `'Red'` is the rounded side of the tie.
- **Other sizes.** On the 0.8B, C3 passes (margin 1.9). On the 9B (`Qwen3.5-9B-4bit`) C3 passes: `' Red'` with a 2.1 margin, float32 margin 1.74, every path within 0.003 in float32.
- **Script change** (`scripts/fork/vision_unified_parity.py`):
  - New section **F** reruns B, C1 and C3 with float32 activations (`fp32_activations()`). It requires identical greedy tokens and logits / first-token logprobs within `--fp32-tol` (0.02). Measured: at most 0.0026 on the B paths, at most 0.00017 on the batched rows.
  - A bf16 greedy mismatch in B, C1 or C3 is reported `NEAR-TIE` instead of `FAIL`, but only when the first differing pick lies within the text-stack last-position floor on both stacks (`classify_greedy`). F still gates it: a near-tie whose float32 rerun disagrees fails.
  - `--inject-delta-error N` is a self-test. An off-by-one RoPE delta passed every bf16 greedy check on the 0.8B and the 4B, so the old script could not see it. F fails it on both, with first-token logprob max |d| of 0.09-0.20 against a float32 floor of 6e-5 to 2e-4.
  - Results: 0.8B 26/26; 4B 25/26 + 1 near-tie (C3), RESULT PASS; 9B 26/26; 0.8B and 4B with `--inject-delta-error 1`: FAIL on F C1 and F C3.
  - Tests: `tests/test_vision_unified_181_parity.py` (8, model-free) covers the classifier and the float32 switch.

**Verification (current).**
- Mocked: `tests/test_vision_unified_181*.py` 56 tests (`_181` 10, `_engine` 10, `_scheduler` 4, `_cache` 9, `_chunked` 6, `_imagecap` 9, `_parity` 8), plus `test_181_*` in `test_fork_invariants.py` (7).
- Full mocked suite: 5694 passed / 33 skipped / 30 deselected.
- Laptop, 0.8B: `vision_unified_parity.py` 16/16 (before section F); `e2e_vision_unified.py` 34/34 (the 32 earlier checks plus the two over-cap checks).
- Studio, prod stack, mlx 0.32.5 / mlx-vlm 0.8.1: `vision_unified_parity.py` 26/26 on the 0.8B and the 9B; 25/26 + 1 near-tie on the 4B.
- Longest inter-token gap while a 9.9K-token request is prefilled: 1114 ms for both the text and the image request.

**Status:** the Studio check passed; merge is the owner's call. Enabling it on the 27B-8bit route is a deploy decision: accept the cap's encode stall and the +5 GB peak, or pick another cap.

## 182. `patch: inkling-parsers` — reasoning and tool-call parsers for Inkling 2's message blocks

**Files:** `vllm_mlx/inkling_blocks.py` (new, the shared scanner), `vllm_mlx/reasoning/inkling_parser.py` (new), `vllm_mlx/tool_parsers/inkling_tool_parser.py` (new), both `__init__.py` registries, `tests/test_inkling_parsers.py`.

**Why:** Thinking Machines' Inkling 2 Mini (`inkling2_loop`, 26.4B looped MoE, text + image, Apache-2.0) frames every part of a turn as a typed message block: `<|content_thinking|>` is reasoning, `<|content_text|>` the reply, `<|content_invoke_tool_json|>` a tool call (`{"name":..,"args":{..}}`, tool name in the `<|message_model|>` header), each closed by `<|end_message|>`. Without parsers the control tokens leak into `content` and calls are never recognised. Neither upstream nor mlx-lm 0.32.2 knows the model; it loads only through mlx-vlm >= 0.8.1, so it runs on the MLLM BatchedEngine path.

**What:** `--tool-call-parser inkling` (alias `inkling2`) and `--reasoning-parser inkling`. Both read the raw stream (`CONSUMES_RAW_STREAM`, like harmony #112) through one incremental scanner, so streaming and non-streaming, and the two parsers, cannot disagree about block boundaries. The scanner costs O(delta) and holds back a marker split across deltas. The grammar is the checkpoint's own `response_template` (tokenizer_config.json): `text` / `tool_error` / `invoke_tool_text` blocks are content, every kind may repeat, the `<|message_model|>` header is optional. A call cut off by `max_tokens` is a call only if its JSON is already complete; a closed block with unparseable JSON keeps its raw text as the arguments under the header's name. No engine or server change was needed.

**Upstream:** not offered yet (upstream has no Inkling support at all).

**Verification:**
- `tests/test_inkling_parsers.py`: 45 tests (non-stream, streaming at chunk sizes 1/3/7/16/1000, truncation, split markers, resync). With the neighbouring parser suites: 542 passed. ruff and black clean.
- **Studio, real model, 2026-11-27.** `thinkingmachines/Inkling-2-Mini` (the vendor checkpoint, 20.2 GB with its drafter; mlx-vlm loads it natively) in a **separate venv** (`~/vllm-mlx-inkling-env` = prod freeze + `mlx-vlm==0.8.1 --no-deps`; prod stays on 0.7.12), spare port, `--continuous-batching --max-num-seqs 2 --tool-call-parser inkling --reasoning-parser inkling --default-chat-template-kwargs '{"reasoning_effort":"medium"}'`, `HF_HUB_OFFLINE=1`:
  - Smoke 9/9: plain answer + reasoning split (non-stream and stream), tool call (non-stream and stream), tool-result round trip, Slovak, `reasoning_effort=none` (reasoning empty), image input, no control token in any `content` or `reasoning`. Four parallel calls in one turn came back as four calls, and the turn after their results answered in text.
  - Speed: decode 21.5 tok/s after the first token (700 tokens). Cold prefill 3.3K in ~3 s, 13.7K in ~19 s, 45K in ~100 s end to end.
  - Memory (Metal active / peak): 22.5 / 22.7 GB after load and short turns; 26.5 / 28.4 GB after a 45K-token prompt with 4.9 GB of prefix cache held. Recall correct at 45K (needle and highest note number).
  - Prefix cache (the MLLM path's `MemoryAwarePrefixCache`): an identical prompt and a follow-up turn reuse the whole previous prompt (TTFT 5.4 s -> 0.2-0.4 s at 3.3K, 25 s -> 0.2 s at 13.7K). **Known gap:** a shared system prompt under a different first question is not reused (cold again). `media_prefix_enabled` is false for this architecture (#142 has not been swept on it).
- **Not run:** contexts past 45K, concurrent requests, the bundled DSpark drafter (`mtp.safetensors`), and the fork's full mocked suite on mlx-vlm 0.8.1.

## 183. `patch: mllm-system-prefix-checkpoint` — a hybrid MLLM prompt checkpoints the end of its system prefix, so a new session reuses the system prompt

**Files:** `vllm_mlx/mllm_batch_generator.py` (`_prefill_checkpoint_plan`, `_system_prefix_boundary`, `_encode_user_markers`, `_first_subsequence`), `vllm_mlx/system_kv.py` (`TEMPLATE_MARKERS` gains `inkling`), `tests/test_mllm_system_prefix_checkpoint.py` (new), `tests/test_fork_invariants.py`, `scripts/fork/e2e_mllm_system_share.py` (new).

**Why:** issue #152, the biggest opencode gap on the `Inkling-2-Mini` route: every new session paid the full system-prompt prefill. On mlx-vlm 0.8.1, `inkling2_loop` builds every layer as `CacheList(AttentionSinkKVCache, ArraysCache(4))`, which pairs a sliding-window or global KV cache with short-convolution recurrent state. A stored prompt therefore can never be trimmed back (`fetch()` refuses LCP and supersequence reuse for non-trimmable entries). The only entry the MLLM path stored was the whole prompt with its last logits (upstream `dcfb4997`). That served exact re-sends and follow-up turns but nothing that branched inside it, and a second conversation diverges right after the system prompt. `_prefill_checkpoint_plan` returned `(None, None)` for every hybrid. Upstream's #843 and #871 add a mid-prefill checkpoint, but only at the *conversation* boundary near the end of the prompt (think-suffix based). That doesn't help a new session. Both were rejected at the 11-01 and 11-29 rebases because no hybrid route ran on the MLLM path; Inkling is the first.

**What:** the fork-side equivalent of #126/#132 (anchor at the end of the system prompt) for the MLLM scheduler. When the fresh prompt cache has a non-rewindable leaf, the plan returns the first user-turn marker's position as the checkpoint. The existing plumbing in both prefill paths (`_run_chunked_text_prefill` and the interleaved `_partial` path) then cuts the chunk there, snapshots, `prepare_store`s the prefix and continues the cold request from a clone of that snapshot, so a later hit replays exactly what the cold request computed. The full prompt and its last logits are still stored after prefill, unchanged. Markers come from patch #20's `TEMPLATE_MARKERS` in family order. `inkling` (`<|message_user|>`, verified against the checkpoint's `chat_template.jinja`: tool declarations, system messages and the thinking-effort block all render before the first user turn) is added before the bare `[INST]`. Only encodings that start with a special or added token are used, because on Inkling's vocabulary ChatML's `<|im_start|>user\n` encodes as plain text and could match prose inside a system prompt. No cut is made when the prefix is under `min_prefix_tokens` (fetch would refuse to serve it), when it is already resident, when there is no user marker, or when the cache is rewindable (a plain-KV prompt is trimmed back at fetch). **Second fix, found by the e2e:** the prefix-hit branch of `_process_prompts` (a restored prefix plus a remainder under one prefill step) never stored the extended prompt. The miss branch and the interleaved path do, and the completion store cannot rewind a hybrid past its output, so the turn after any short-remainder hit fell back to the entry it was restored from (Studio: an exact re-send got only the 3623-token system prefix). `_publish_prompt_after_hit` now stores it the same way the miss branch does, with the full prompt plus raw last logits and the same cancellation guard. It is a no-op for rewindable caches. This predates #183, but #183 makes it hit every new session's first turn. `commit_prepared` already keeps prefix entries when a non-trimmable entry is stored (#138), and `_find_superseded_lru` evicts a system checkpoint first only once no session has touched it since its conversation's entry.

**Scope:** the MLLM path only. On the Studio that is Inkling alone (GLM-4.6V and Qwen3-VL-30B are retired or plain KV; the 27B serves images through the text scheduler, #181).

**Upstream:** not offered. It builds on fork-only plumbing (#20 markers), and upstream took the conversation-boundary design instead.

**Verification:**
- `tests/test_mllm_system_prefix_checkpoint.py`: 10 tests. They cover the plan's cut and skips, ignoring text-encoded markers, the issue #152 scenario through the interleaved path (session 2 restores `cached_tokens == len(system)` and prefills only the rest, with both entries resident), a follow-up turn still hitting the full prompt, and the cold request's final state equalling an uncut run. `test_fork_invariants.py::test_183_*` pins the plan and the marker row.
- 13 tests in `test_mllm_system_prefix_checkpoint.py` (adds the hit-branch store for hybrid vs plain KV, and a source pin). Full suite: 5779 passed.
- **Studio, real model, 2026-11-30** (`scripts/fork/e2e_mllm_system_share.py`, rsync'd source on the prod venv with mlx-vlm 0.8.1, spare port 8768, bench lock held, HF_HUB_OFFLINE, HOME redirected; 3.6K-token system prompt with 3 tools, `reasoning_effort=none`, T=0): 7/7 PASS. Session 1 cold (0/3640). **Session 2 on the same system prompt: cached 3623/3637** (was 0). Exact re-send 3637/3637, answering byte-identically. Follow-up turn 3640/3689. No traceback. Before the hit-branch fix, the re-send check failed at 3623/3637.
- **Not run:** depth (~80K), concurrency, and system-checkpoint survival under cache pressure.

## 184. `patch: mllm-cache-reload` — persisted prefix-cache entries of mlx-vlm caches load back, exact hits included

**Files:** `vllm_mlx/prompt_cache_io.py` (new), `vllm_mlx/memory_cache.py` (`save_to_disk`, `load_from_disk`, `_persistable_auxiliary`), `vllm_mlx/prefix_cache_disk_gc.py` (`_ENTRY_FILE` gains `_aux`), `tests/test_prompt_cache_io.py` (new), `tests/test_memory_cache.py` and `tests/test_fork_143_prefix_cache_disk_gc.py` (their fake mlx-lm modules register `MockKVCache`), `tests/test_fork_invariants.py`, `scripts/fork/e2e_mllm_cache_reload.py` (new), `scripts/fork/e2e_persist_round_trip.py` (adds a "no failed entry loads" check).

**Why:** issue #152, raised to first priority. Every reload of the `Inkling-2-Mini` route logged `SAVED 1/1 entries`, then `[cache_persist] failed to load entry 0: array([[[[...` and `LOADED 0 entries`. Inkling shares the heavy group with `Qwen3.8-27B-8bit`, which the brief feed and Hermes hit every few minutes, so each swap back cost a full cold prefill of about 4 min at 96K (three times in one opencode session on 2026-11-30). The cause: `save_to_disk` wrote every entry with mlx-lm's `save_prompt_cache`. Since mlx-lm #1778 (see #137) that function speaks only mlx-lm's own protocol. It records a bare class name per layer, saves `c.state` with no `meta_state`, and `load_prompt_cache` rebuilds each layer as `mlx_lm.models.cache.<name>.from_state(state)`. Inkling 2's layers are mlx-vlm 0.8.1 `CacheList(AttentionSinkKVCache, ArraysCache(4))`, and mlx-vlm keeps the legacy protocol. The name `CacheList` resolved to mlx-lm's class, whose state setter expects `(state, class_name)` pairs, so it indexed `globals()` with the KV tensor (the `KeyError: array(...)` in the log; reproduced on the Studio against the saved 3.5 GB file). Even had it resolved, the save had already dropped the meta: the `AttentionSinkKVCache` window and its true offset. **Second gap, found by the e2e:** an exact hit on a hybrid replays the stored prompt's `last_logits` (the entry's `auxiliary`, upstream `dcfb4997`), because a non-trimmable cache cannot step back one token to recompute them. Those logits were never persisted, so a reloaded entry served continuations but an exact re-send prefilled from scratch (Studio: 0/2924 cached after restart, follow-up 2924/2939).

**What:** `prompt_cache_io.save_prompt_cache_any` keeps mlx-lm's format when it round-trips: every layer, and every `CacheList` child, is mlx-lm's own class under that name. So the text fleet and the plain-KV vision routes (GLM-4.6V's caches *are* mlx-lm classes on mlx-vlm 0.8.1) write and read exactly as before, and their existing files stay valid. Any other cache is written in the fork format `fork-legacy-v1`. Each layer records its class by import path (`module:qualname`, restricted to `mlx_lm.` / `mlx_vlm.` / `vllm_mlx.`) and its legacy state and meta through `cache_state_compat` (#137). Arrays go in the safetensors body, the nesting skeleton goes in as JSON in the safetensors metadata, and the layer is rebuilt with `from_legacy_state`. The index records each entry's `format` (none means mlx-lm, i.e. pre-#184 files). An entry's mx-array `auxiliary` goes in an `entry_N_aux.safetensors` sidecar, flagged `"auxiliary": true` in the index, and is loaded back into the entry and its memory accounting. The sidecar is written to a temp name and swapped like the other files (#151). A slot saved without logits deletes any old sidecar, so one entry's logits are never paired with another's KV. The #143 disk GC drops unlisted sidecars. `_CACHE_PERSIST_VERSION` is unchanged: a pre-#184 reader skips a fork-format entry with a warning (rollback costs one cold start, nothing worse) and ignores sidecars.

**Upstream:** offerable. Upstream's `save_to_disk` has the same mlx-lm-only assumption, and upstream serves Inkling-class mlx-vlm caches too.

**Verification:**
- `tests/test_prompt_cache_io.py`: 11 tests. They pin mlx-lm's loader failing on a vlm `CacheList` (so a fixed mlx-lm is noticed), the vlm `CacheList` round trip (classes, state, offsets), the `AttentionSinkKVCache` window and true offset past the window (mlx-vlm 0.8+, runs in CI and on the Studio), mlx-lm caches keeping mlx-lm's format with pre-#184 index entries still loading, mixed lists, refusing a class outside the allowed packages, unknown formats, the end-to-end `save_to_disk` → `load_from_disk` → `fetch` path, exact-hit logits surviving a reload, a stale sidecar never pairing with new KV, and the GC pattern. `test_fork_invariants.py::test_184_*` pins that a foreign cache is written in the fork format and loads back. Full suite: 5790 passed locally; on the Studio prod venv (mlx-lm 0.32.2, mlx-vlm 0.8.1) the new file plus all fork invariants: 256 passed.
- **Studio, real model, 2026-12-01** (`scripts/fork/e2e_mllm_cache_reload.py`, rsync'd source on the prod venv, spare port 8769, HF_HUB_OFFLINE, HOME redirected, `--cache-memory-mb 4096`; 27B-8bit route resident and idle): **11/11 PASS.** Run 1 was cold (0/2924; the prompt is past the 1024 window), saved 3 entries in `fork-legacy-v1`, and run 2 loaded them with no failed load. **The exact re-send after the restart hit 2924/2924 and answered `6` again at T=0** (correct). The follow-up got 2924/2940. Before the sidecar, the re-send check failed at 0/2924.
- **Studio, GLM-4.6V-Flash-4bit** (`scripts/fork/e2e_persist_round_trip.py`, three server runs): 14/14 PASS, including the new "no failed entry loads" check. Entries stay in `"format": "mlx_lm"` with `"auxiliary": false`, and run 3 reuses persisted entries (1112 cached).
- **Not run:** a ~100K-token entry reload on the live route (load time and memory of a 3.5 GB fork-format entry). Watch the first deploy's `[cache_persist] loaded entry` lines.

## 185. `patch: mllm-dspark` — block (DSpark / DFlash) speculative decoding on the batched MLLM path; Inkling 2's bundled drafter runs

**Files:** `vllm_mlx/mllm_dspark.py` (new), `vllm_mlx/mllm_scheduler.py` (dflash dispatch), `vllm_mlx/models/mllm.py` (`load_dflash_drafter`), `vllm_mlx/cli.py` and `vllm_mlx/server.py` (`--mllm-draft-kind dflash` accepted with continuous batching), `tests/test_mllm_dspark.py` (new), `tests/test_fork_invariants.py`, `scripts/fork/e2e_mllm_dspark.py`, `scripts/fork/ab_inkling_dspark.py`, `scripts/fork/probe_inkling_dspark_context.py` (new), `docs/fork/speed-lever-ledger-2026-09.md`.

**Why:** issue #152 item d. Inkling 2 ships `mtp.safetensors`, which mlx-vlm 0.8.1 loads as `inkling2_dspark`: a dflash-kind block drafter (3 layers, block 8, fed by the target's hidden states at layers 5/23/41/48), not an MTP head. The batched MLLM path accepted only `--mllm-draft-kind mtp`, and `install_mtp_mllm` drafts one token per verify step, so the drafter could not run on the route.

**What:** `install_dspark_mllm` replaces the generator's `_step` and wraps `_next`, the same seam MTP uses, so the base and the chunked-prefill decode paths both get it. Each round is mlx-vlm's `DFlashBatch.step`: draft, one verify forward with hidden capture, acceptance walk, and the cache transaction that commits accepted tokens and rolls back the rest (including Inkling's recurrent `ArraysCache`). The fork owns:
- **Per-request drafter state** (pending target features plus draft caches), keyed by uid, so rows join and leave the continuous batch freely. A `DFlashBatch` view is assembled per round.
- **The token contract.** `_step(y)` feeds pending `y` and returns the next pending token. A round commits `y` plus the accepted drafts and returns a new bonus, so `_next` emits the drafts right after `y` in the same call, checking stop tokens and `max_tokens` per token. A row that finishes inside a drafted run has the committed-but-unemitted tail added to its completion-store trim count.
- **Rounds run only when every row is eligible:** opted in (`mllm_draft` / `--default-mllm-draft`), text-only, no MRoPE deltas, no logits processors, one shared sampling setting, budget left, and the pending token not a stop token. A row finishing on its pending token never gets drafts committed after it (pinned in `test_fork_invariants.py`). Otherwise a plain step runs that still captures target features, which keeps the drafter's context continuous and bootstraps new rows.
- **No prefill capture:** a probe showed the last 64 positions of features equal the full prompt for acceptance.
- **Failure handling:** a round that raises leaves the cache as it was (mlx-vlm aborts the transaction), and the step decodes plainly. After 8 consecutive failures the drafter is switched off for the process, as in #159.
- **Stats:** `/v1/status` `mtp` block with `implementation: dspark`: rounds, drafted, accepted, tokens per round, bypass counts. Drafted tokens carry placeholder logprobs; MLLM response logprobs are not consumed downstream. mlx-vlm's round history lists are trimmed so a long-lived server does not grow them.

**Sampling semantics:** at T=0 the output is not byte-identical to plain decoding. Every observed first divergence is a near-tie in plain decoding (top-2 logit gap 0.007–0.069) that the 8-token verify forward rounds the other way. Sampled requests stay exact in distribution: a draft is accepted only when the target's own sample at that position equals it.

**Not enabled on any route.** Enabling means adding `--mllm-draft-model thinkingmachines/Inkling-2-Mini --mllm-draft-kind dflash --default-mllm-draft` to the Inkling route. That is a decision for the infra repo: the gain is large on structured output and agent turns and negative on free prose (see Verification).

**Upstream:** offerable once mlx-vlm's `DFlashBatch` API is stable (it is private-ish today); upstream has the same MTP-only restriction.

**Verification:**
- `tests/test_mllm_dspark.py`: 8 tests with a scripted round (emit order, stop inside a drafted run plus the trim count, exact `max_tokens`, pending-stop guard, bypasses keep capturing features, opted-out rows use the original step, failure fallback and disable, a leaving row drops its state). `test_fork_invariants.py::test_185_*` pins the dflash dispatch and the finishing-row guard. Full suite green.
- **Studio, real server, 2026-12-01 23:56–00:04** (`scripts/fork/e2e_mllm_dspark.py`, rsync'd source on the prod venv, spare port 8771, the route's flags, plain then drafted). The run used a **frozen Studio**: the 27B and Inkling routes were removed from llama-swap, HA preload and reload were held, everything was restored afterwards and the config verified byte-identical. **All checks PASS:**
  - JSON output parses (12 objects); `max_tokens=37` gives exactly 37 tokens and `length`; a sampled request completes; the tool call parses.
  - The prefix cache reuses 2277/2277 with the drafter on, and the cached answer is correct; two concurrent requests complete.
  - 1408 rounds, 3.79 tokens/round, 35 % acceptance, 0 errors, no traceback.
- Speed (server log, same requests): JSON non-stream to completion **21.5 → 41.7 tok/s (1.94x)**, 2 concurrent 1.74x / 1.40x, tool call 1.16x, JSON stream 1.24x, code 1.11x, sampled code 0.98x, **prose 0.83x**. Ledger entry 2026-12-01/02.
- **Incident while testing:** a first spare-port run gated only at start; the live 27B loaded mid-run and Metal OOM aborted 7 of its streams. The e2e now carries a whole-run watchdog (live heavy route loading, sustained critical pressure, swap growth), and the passing run used the freeze.
- **Not run:** a real opencode session with the drafter on, and depth (~80K context).

## 188. `patch: content-part-reject` — an unsupported content part is a 400 that names it, never a silent drop

**Files:** `vllm_mlx/api/content_parts.py` (new), `vllm_mlx/api/utils.py` (`extract_multimodal_content`), `vllm_mlx/api/models.py` (`ContentPart` keeps extra fields), `vllm_mlx/api/anthropic_adapter.py` (`_convert_message`, system blocks, `_image_block_to_part`), `vllm_mlx/server.py` (`_prepare_chat_messages`, `_response_content_to_chat_content`, `_responses_input_to_chat_messages`, `_prepare_responses_request`, a `ContentPartRejected` exception handler), `tests/test_content_part_reject_188.py` (new), `tests/test_anthropic_adapter.py` (one upstream test adapted), `tests/test_fork_invariants.py`.

**Why:** issue #158. Every content-part walker skipped what it did not know and the request answered 200, so the model never saw the content and the client got no signal. Verified on `2c378f4b`: `extract_multimodal_content` had no `else` (`file`, `input_file`, `input_audio` vanished); worse, `ContentPart` dropped unknown *fields* at parse time, so a `file` part reached it as a bare type. `_response_content_to_text` kept only text parts (`input_image`, `input_file` vanished), and an untyped Responses message (EasyInputMessage) holding an `input_image` failed the typed model, fell through as a dict with no `type` and was skipped *whole*. The Anthropic adapter had no `document` branch, skipped any unknown block type in messages and system, and dropped images inside `tool_result.content`. The MLLM branch of `_prepare_chat_messages` bypasses `extract_multimodal_content` entirely, so fixing that function alone would not have covered vision routes.

**What:**
- **One policy module** (`content_parts.py`). `ContentPartRejected` carries `code` (`content_part_not_supported`) and status, and is deliberately *not* a `ValueError`, so the Anthropic route's generic `ValueError → {"detail": …}` catch does not flatten it. A FastAPI exception handler renders it as an OpenAI error (`{"error": {"message", "type": "invalid_request_error", "param", "code"}}`) or, on `/v1/messages*`, as an Anthropic error (`{"type": "error", "error": {"type": "invalid_request_error", …}}`). The message names the type and lists the supported ones.
- **OpenAI chat:** `normalize_chat_messages` runs first in `_prepare_chat_messages`, before the MLLM / text split. Messages that need no rewrite are returned as the same objects (hot path byte-identical). Supported: `text`, `image_url`, `image`, `video`, `video_url`, `audio`, `audio_url`; an assistant `refusal` part becomes text. Everything else (`input_audio`, `file`, `input_file`, unknown) is a 400. `extract_multimodal_content` normalizes too (direct callers, e.g. the Responses text path and `BatchedEngine.chat`), with an explicit `else: raise`.
- **Responses:** `input_image` (URL or data URL) maps to the chat `image_url` part; `file_id` images are a 400 (no Files API). Text-only content stays the same plain string as before. Untyped message items with a `role` are messages again. A request with media now takes `_prepare_chat_messages` (MLLM / vision-unified keep the parts in the messages; the #65 guard applies, so a text route gets `400 media_not_supported` instead of the engine's defence-in-depth raise surfacing as a 500); text-only requests keep the old path exactly. The streaming path's pre-stream conversion in `create_response` already ran the converter, so stream and non-stream both get a real 400 for unknown parts.
- **Anthropic:** message blocks `text`, `image`, `tool_use`, `tool_result`, `thinking`, `redacted_thinking` (history reasoning, still not replayed, as before) are accepted; anything else is a 400, as is a non-text system block. **Media inside `tool_result.content` never ends a session** (a 400 there would repeat on every later turn, because the tool result stays in the history). That is the `tool-result-media-placeholder` follow-up commit, decided by Tim 2026-12-02:
  - **Images on a vision route** (MLLM or `--vision-unified`) are *converted*. A tool message is text-only in the chat templates and in `extract_multimodal_content`'s `role == "tool"` branch, so the image travels in a user message right after the tool messages, labelled `[Image from tool result <id>]`, through #116's `image → image_url` conversion (`_image_block_to_part`).
  - **Images on a text route** become the placeholder `[image omitted: this model route has no vision]`, appended to the tool message, one line per image. The adapter does not know the route, so `_prepare_anthropic_invocation` decides it where the #65 guard runs (`engine_serves_media`). `omit_tool_result_images` drops the adapter's image message and appends the placeholder to the matching tool message (`tool_call_id`). The string is byte-stable, so the cache keys stay stable across turns.
  - **Non-text documents** (a PDF, binary, a `url`/`file` source) become `[document omitted: <media_type> not supported]` on every route (`source type <t>` when there is no media type). Malformed documents and oversized files (#189's 413) are still errors.
  - **`tool_reference`** (Claude Code tool search) is dropped with a debug log, as before #188. Any other unknown `tool_result` item is a 400.

**Fork semantics kept:** #65 / #116 are unchanged for top-level content. A text route still answers a user image with `400 media_not_supported`, and that now also applies to a Responses `input_image`, which used to vanish. A top-level PDF `document` is still a 400 (#189). Only media nested in `tool_result` gets a placeholder, because a 400 there would end the session: before #188 a Claude Code session that read an image on a text route carried on with an empty tool result, and now it carries on with the placeholder.

**Upstream test adapted:** `test_typed_system_blocks_ignore_empty_unknown_and_preserve_tool_order` (#646) put a synthetic `cache_control`-typed block in a system message and expected it skipped; the block is removed (an unknown type is a 400 now; `cache_control` is a field, never a block type).

**Not changed:** unknown Responses *item* types (not content parts) are still skipped with an INFO log (`item_reference`, hosted-tool calls); that is item-level and out of #158's scope.

**Upstream:** offerable; upstream skips the same parts on all three surfaces.

**Verification:** `tests/test_content_part_reject_188.py` (33 tests): pass-through identity, rejection by name, `refusal`, the parse-time field loss, end-to-end 400 bodies on `/v1/chat/completions`, `/v1/messages` and `/v1/responses` (stream and non-stream, engine never called), Responses `input_image` mapping (typed and untyped items), `file_id` rejection, media reaching an MLLM engine as parts, the text-route 400, the Anthropic thinking / unknown-item / system cases. It also covers the follow-up: on a text route a tool-result image returns 200 with the placeholder in the prompt and the engine is called (stream and non-stream), a top-level image is still a 400, a vision route keeps the image message unchanged, and there are the document placeholders, the top-level PDF 400 and the `tool_reference` drop. `test_fork_invariants.py::test_188_*` pins the normalize-before-MLLM-split order, the strict walkers, the handler, the placeholder string, and the text-route omission running before `_prepare_chat_messages`. **Real-server check pending** (`scripts/fork/e2e_*` on a spare port: a text route and the 27B vision-unified route, one request per surface).

## 189. `patch: text-file-parts` — text-like files become one deterministic `<file>` text part on all three APIs (first cut, no new dependencies)

**Files:** `vllm_mlx/api/content_parts.py` (file conversion), `vllm_mlx/api/anthropic_adapter.py` (`_document_block_to_text`, `document` blocks in messages and in `tool_result.content`), `vllm_mlx/api/anthropic_models.py` (`AnthropicContentBlock.title`), `vllm_mlx/server.py` (Responses `input_file`), `tests/test_text_file_parts_189.py` (new), `tests/test_fork_invariants.py`.

**Why:** issue #159, the one-route design: one route takes text, images and files, all cached RAM→SSD. Files are converted **deterministically** into parts the cache already understands, so no cache code changes: the same file gives the same bytes, the same tokens and the normal prefix / system-KV hits. Before #188 these parts were silently dropped; after #188 alone they are a 400.

**What — accepted inputs:**
- OpenAI chat `{"type": "file", "file": {"file_data", "filename"}}` and `{"type": "input_file", "file_data", "filename"}` (payload at top level); Responses `input_file` (same fields).
- Anthropic `document` with `source.type: "text"` (`data` is the text) or `"base64"` with a text media type; `title` names the file. Also inside `tool_result.content`.
- `file_data` may be bare base64 or a base64 `data:` URL; whitespace in it is ignored (line-wrapped base64).

**Wire format** (`wrap_file_text`; changing it invalidates every cached file prefix, pinned by `test_189_*`):

```
<file name="NAME">
TEXT
</file>
```

`NAME` is the `filename` / `title` (default `file` / `document`) with `& " < >` escaped as entities and newlines as spaces. `TEXT` is the file decoded as **strict UTF-8**, a leading BOM removed, nothing else touched (line endings kept). The part sits where the client put it and is an ordinary text part from then on (the text path joins a message's text parts with `\n`; MLLM routes keep it as a part).

**Refused (400, OpenAI or Anthropic body via #188's handler):** a PDF (declared `application/pdf` or bytes starting `%PDF-`), any declared non-text media type (`image/*`, `application/zip`, …), bytes that are not UTF-8 or contain NUL, invalid base64, `file_id` references (no Files API), `file_url`, and Anthropic `url` / `file` / `content` document sources. Each message says **PDF support is pending** (code `file_type_not_supported`; malformed parts `invalid_file_part`). Inside `tool_result.content` a non-text document becomes a placeholder instead (see #188). Text media types: `text/*`, `+json` / `+xml` suffixes and a short list of `application/*` (json, jsonl, ndjson, xml, yaml, toml, javascript, typescript, x-sh, x-python, sql, csv, markdown); an absent or `application/octet-stream` type is decided from the bytes.

**Size cap:** `VLLM_MLX_MAX_FILE_PART_BYTES` (decoded bytes per file, default 1 MiB = 1048576, `0` disables) → **413** `file_too_large` (Anthropic body type `request_too_large`). An oversized base64 payload is refused before it is decoded. The prompt-token ceiling (#50) still applies to the result.

**Not in this cut:** PDF (text layer per page, image fallback through #181) waits on the dependency decision in #159 (pypdf vs pypdfium2).

**Upstream:** offerable together with #188.

**Verification:** `tests/test_text_file_parts_189.py` (29 tests): pinned wire format and name escaping, bare / data-URL / octet-stream / wrapped base64 all give the same bytes, BOM, PDF / binary / NUL / image / invalid-base64 refusals, the 413 cap and its env knob, chat `file` and `input_file`, `file_id` / `file_url` / empty refusals, the chat and `/v1/messages` routes reaching the engine with the wrapped text, the PDF 400 bodies on both, Anthropic base64 documents, non-inline sources and documents inside `tool_result`, Responses `input_file` and its `file_id` refusal. `test_fork_invariants.py::test_189_*` pins byte equality across the three surfaces and the PDF refusal. **Real-server check pending** (same run as #188; a repeated file request should show `cached_tokens` covering the file).
