# Self-Play

`forge/self_play/` — the unified infinite loop (tool-use + AZR
curriculum), sandbox, discovery subsystem, GRPO trainer.

## Infinite loop (`infinite_loop.py`)

`Self-Play → Export → Finetune/GRPO → Evaluate → Promote/Demote → Repeat`

`LoopConfig` defaults:

| Param | Value | Param | Value |
|---|---|---|---|
| tasks_per_epoch | 60 | ft_max_steps | 100 |
| max_gen_tokens | 256 | ft_lr | 5e-5 |
| temperature | 0.7 | ft_batch_size | 1 |
| top_k / top_p | 80 / 0.95 | ft_seq_len | 1024 |
| grpo_group_size | 4 | ft_warmup_steps | 20 |
| kv_cache | config-aware: spark->standard, else spectral | ft_optimizer | muon_sf |
| decoding | standard (auto-upgrades to mtp_selfspec when the checkpoint has mtp_head) | ft_lora | True |
| eval_threshold | 0.5 | ft_sift | False |
| strict_promote | True | max_epochs | 50 |
| promote_margin | 0.02 | ft_pack_sequences | config-aware: OFF on spark |
| archive_keep | 8 | staging_dir | (empty = checkpoint_dir) |

R73 quota+spark round: Phase 1 is now QUOTA-driven —
`--solve-quota N` (0->tasks_per_epoch) proposes+solves rounds until N
VERIFIED rows land (`--quota-max-rounds` 4, `--quota-max-rollouts`
0->quota*K*10); replay/QA/failures never count. `--ref-fill` exports the
proposer's executor-verified impl on solver-missed tasks (STaR-style,
`--ref-fill-frac` 0.4 cap); `--export-per-task` 2 ships up to 2 distinct
passes/task. Spark correctness: `_finetune` passes `--chat-format
spark`; curriculum derives eos/stop/keep/think-end ids from the loaded
tokenizer (was hardcoded Jamba {2,519,542} — banned spark's real eos);
`sft_train` auto-detects fused `qkv_proj` LoRA targets. `--solve-group-size`
4, `--ft-grad-mixup` 3; fast_eval early-aborts once promote/demote is
bound-proven at `decision_margin` = promote_margin.

Per-epoch: frozen 8-item `_CAPABILITY_PROBE` scored on the candidate;
`capability_score` + `capability_trajectory` (last-25) land in
status.json (`--no-capability-probe` to disable) — audit A14.

## SIFT-RSI fine-tune path (R72)

`--ft-sift` routes per-epoch FT through the SIFT slice trainer in place
of LoRA: `--ft-sift-score-mode fro|smean|obs`, `--ft-sift-calib-batches`,
`--ft-sift-newton-passes`, `--ft-sift-es-polish`, `--ft-sift-lr`.
`--ft-loss-band "LO HI"` forwards mid-loss-band data culling.
`--ft-anchor FILE` + `ft_l2_lambda` = L2-SP anti-drift anchor (takes a
safetensors **file**, not a dir). `--ft-warmup-steps` (default 20) — keep
well below `--ft-steps`: a 20-step warmup eats a whole 20-step SIFT-RSI
epoch. `--lenient-promote` flips `strict_promote` off. Strict wins must also clear `--promote-margin` (default 0.02, about one question of quality) so a one-question noise flip cannot promote. `--ft-bitnet-everywhere` now defaults ON only for forgelm*/lfm* configs (ternary QAT wrecked spark candidates); `--ft-pack-sequences` toggles sequence packing (previously hardwired on).

## fast_eval harness (`discovery/fast_eval.py`)

In-process base-vs-candidate eval inside the loop: one engine, state-dict
weight swap, `heldout_q`/`adjacent_q` split in the results JSON. Both
sides answer ONE shared question set (per-side builds let the base's
banned high-scorers + RNG drift give each side different tests —
bit-identical ckpts once scored 0.54 vs 0.34).

`--eval-online N` samples N items each from real downloaded DBs
(GSM8K/MMLU/ARC-Easy/BoolQ via HF `datasets`, disk-cached, per-DB
graceful skip); `--eval-scale` multiplies procedural generators;
`--eval-seed` fixes the suite. 299 tests at scale=2/online=60 vs old ~35.
The HELDOUT-vs-ADJACENT split separates memorize from generalize.

**Never-ban policy**: the ban list applies to procedurally regenerated items (rand_*/needle_*/math_err_* names; static CATEGORIES are a fixed yardstick and are never banned either)
only — real-benchmark items (`HELDOUT_CATS`) are never banned. They are
a fixed external set resampled per seed; banning base's passes leaves
only its failures → survivorship inversion → fake promotions.

**Prompt cap**: curriculum prompts >12000 tokens are truncated
head(4000)+tail(8000) before generate — RoPE tables are built for 16384
and a runaway 78k-token task prompt crashed `_apply_rope`.

**Per-config chat format**: all self-play + eval prompts render via
`render_messages_for_config(config_name)` — `spark*` presets get
`spark_render_messages` (faithful port of Spark's chat_template.jinja:
sentence-marker System/User/Bot/Tool turns, think/direct gen prompts),
`llama*` gets ChatML no-think, forgelm keeps Jamba think-ChatML.
fast_eval `_translate_prompt` rewrites its hardcoded ChatML items and
neutralizes the Jamba identity preamble for non-forgelm configs;
non-forgelm uses the tokenizer's own eos id.

## Long-running / unattended operation

Soak-tested multi-hour loop behavior (8-epoch runs on spark_x26_1p7b):

- **`--staging-dir DIR`** saves each epoch's ~4GB candidate to fast local
  scratch (e.g. an NVMe spool). Only a PROMOTED candidate pays the slow-
  volume copy into `checkpoint_dir` (weights + `.meta.json` + `.train.pt`
  sidecars move together); demoted candidates archive beside the staging
  dir, so rejected weights never touch the SMR drive.
- **`--archive-keep N`** (default 8) bounds demoted archives: after each
  demotion the oldest archives past N are deleted with their sidecars.
  `archive_keep=0` deletes demoted candidates immediately. Promoted
  checkpoints in `checkpoint_dir` are never rotated.
- **Base-eval caching**: `fast_eval` caches the base pass + question set
  keyed on (path, mtime, seed, scale, online, config). An unchanged best
  checkpoint skips the ~46-generation base pass (~55-65s vs ~110-147s);
  the candidate still answers the same frozen set, so pairing is intact.
  Promotion changes the key - next epoch re-baselines automatically.
- **`decoding` default is `standard`**: `mtp_selfspec` silently degraded
  on Spark (no `mtp_head`). Engine auto-detection still upgrades to MTP
  self-speculation when a checkpoint actually carries MTP weights (V14).
- **In-process SFT SIGINT handler** now weakrefs model+optimizer and
  restores the prior handler on completion - the signal-table closure
  chain previously retained every epoch's model (CPU) + optimizer (GPU),
  leaking ~4.3GB RSS + ~0.2GB VRAM per epoch.
- Loop exit still shuts down the sandbox ThreadPool and frees the engine
  (sleep level 2 + CUDA cache + ModelLoader cache).

## Discovery subsystem (`self_play/discovery/`)

**Tool registry** (`discovery_tools.py`):

| Tool | Purpose |
|---|---|
| `think` / `sudo_think` | thought / meta-reasoning recording |
| `run_script` | sandboxed Python (8 s timeout, no network) |
| `web_search` | DuckDuckGo HTML, no key |
| `save_research` / `propose_theory` / `update_theory` / `record_discovery` | research ledger |
| `query_db` | read-only SQL on memory DB |
| `migrate_schema` | audited DDL (CREATE/ALTER/INDEX only) |
| `summarize_context` | model summarizes its own context |
| `finish_session` | end session |

**Tool-call format** (`qwen_adapter.py`): literal text markers;
3-phase parse fallback (marker-JSON → bare JSON → LFM2.5 Pythonic);
`json_repair` for malformed output; **xGrammar** constrained decoding —
free text until `{`, then grammar enforces valid JSON + tool-name enum.
Known quirk: model sometimes emits `<tool_call:` with a colon — parser
compensates.

**Context manager** (`discovery_loop.py`): 32K token budget, 4K reserved
for gen; compresses at 75%; keeps system + tool defs + last 6 turns;
never splits tool_call/tool_result pairs; heuristic or model summaries.

**Discovery DB** (`discovery_db.py`): SQLite, 11 tables — sessions,
thoughts, scripts, research, theories, discoveries, events,
schema_migrations, epochs, distill_runs, `tool_trajectories` (full
multi-turn conversations + reward for SFT/RL).

**Epoch manager** (`epoch_manager.py`): DB quality = coverage 40% +
resolution 20% + script quality 20% + trajectory quality 20%; distill
every 12 epochs else finetune; promote/archive on quality+skill+compute.

## Codebase-grounded selfgen RFT (2026-11-07)

`scripts/gen_sft3_data.py --mode selfgen` — anti-fixed-pool-overfitting
task supply. Tasks are REAL functions harvested from ForgeAI production
code (`forge/`/`scripts/`/`research/`, GUI excluded): AST eligibility
(top-level, public, 3-45 lines, <=4 params, stdlib+builtins free names,
deterministic) + type-annotation-fuzzed inputs + per-input-isolated
sandbox ground truth (>=2 valid inputs, >=2 distinct outputs) + solver
rollouts execution-matched on the reference-valid subset + Goldilocks
keep (`0 < solve_rate < 1`: always-solved = no signal, never-solved =
broken) + 8-gram novelty gate + source-hash dedup + resume markers.
Undocumented functions get a describe-first pass (model describes
existing code); unannotated params get name-heuristic types.

Measured dead end: model-AUTHORED task proposals (from-scratch and
seed-variation) = 0/10 + 0/4 valid on the 1.7B — the model solves well,
it does not invent well. Staged plan: (1) this codebase batch -> (2)
retry model-authored prompts after variety training -> (3) external DBs
(shortlist + licenses in AGENTS.md "Spark selfgen staged plan":
opc-sft-stage2/KodCode -> OpenCodeReasoning -> ReflectionEvo ->
MixChain/TokenSkip; no public DB teaches self-goal-proposal — the AZR
path remains the unique lever there).

External task supply is LIVE: `--external data/external/
opc_sft2_tasks.json` (500 compiler-validated tasks from
`OpenCoder-LLM/opc-sft-stage2 educational_instruct` — instruction +
reference + literal asserts; the reference must pass its own asserts in
the sandbox before a task is used). Full run: 392 fresh tasks → 48
goldilocks + 3 easy → 75 verified rows (~12% goldilocks rate —
educational exercises are genuinely hard for the 1.7B).
`--keep-easy-prob` additionally admits 1 row from always-solved tasks —
all-k-pass rows are the strongest-verified and still novel variety.
ReflectEvo `D+` ships as two row types per source: `reflect_prompt`→
`reflections` (honors the ≤100-word contract) and synthesized
question+own-error-analysis→corrected-CoT (raw `reason_prompt[1]`
unusable — its history leaks the solved trajectory). All of it trained
into sft4: 646-row `spark_sft_v3.jsonl`, val 0.694→0.649 monotone.

**sft4 evaluation (2026-11-08)**: format-validity saturated (16/16
unseen incl. repair prompts) — execution correctness is the real
metric now. Held-out pass@4/temp0.8 on 117 GT-verified opc-sft2 tasks:
sft3 1/117, sft4 0/117 — indistinguishable (the unfiltered slice is
above the 1.7B ceiling). On-manifold check (60 known-solvable corpus
tasks): 3/60 vs 3/60 — no regression, no gain measurable at k=4;
per-attempt pass ~5-6% either way. Stage-2 retest (model-authored
task proposals on sft4, two few-shot formats): **0/56 valid — still
a dead end at 1.7B**; outputs collapse to empty fences. External
verified DBs remain the task supply (opc-sft2 pool ~118k rows,
~660 consumed). Evaluation caveat learned: kept-task `solve_rate` is
a tail-lucky single-draw estimate — re-solve at k=4 is much lower;
evals now log per-attempt + per-assert accuracy (dense signal).

**sft5 round (2026-11-08)**: 1169-row corpus (43 new sft4-solved
external rows + 600 fresh ReflectEvo + 526 replay) → 275 steps,
val .5629→.5297, `sft5_fq` packed. Solves still noise-flat (held-out
0/117 both; on-manifold sft4 3/60 vs sft5 1/60) but the LEADING
metric moved the wrong way: runnable-code extraction per rollout =
102 (sft3) → 83 (sft4) → 53 (sft5; bestval arm identical — not a
late-drift artifact). Each SFT round so far makes the model less
code-forward — the reflection-heavy mix is the prime suspect; sft6
corpus should rebalance toward verified code rows (bigger external
supply) and track attempt-rate, not binary pass@k (ceiling-bound).

**sft6 round + abstention root cause (2026-11-08)**: 520-row
code-heavier corpus (112 new sft3-solved opc_sft2_c rows — best yield
yet, 72 goldilocks + 3 easy of 589 tasks — + 200 ReflectEvo slice-C +
208 v2 replay) → sft5→sft6, early-stopped @101/175 (bestval step26
val .4941, final .5042). `sft6_fq` + `sft6.bestval_merged_fq` packed
(bestval adapter merged into sft5 base first, then packed). On-manifold:
sft6_fq **5/60 pass@4 — best solve count yet — but only 25/240 rollouts
yield runnable code** (24% precision); bestval arm 1/60, 45 runnable.
Extraction decline continues (102→83→53→25) while solve precision rose
~4×. Raw-output peek pins the mechanism: **empty-fence abstention** —
the model emits ` ```python ` then an empty body on hard prompts, a
learned give-up pattern traced to the corpus itself: v5 fenced-code
bodies median 228ch vs v2's 770ch, 32% are <60-char stubs. Short repair
rows + short external solutions taught stub/abstain responses. sft7:
complete-function floor on corpus rows, cut/reformat reflection rows
that end in stubs, replay long v2-style solutions; lineage continues
from sft6_fq (higher solve precision), not bestval.

**sft7 negative result + sft8 re-base fix (2026-11-08)**: sft7 tested
the corpus hypothesis — pure-code corpus (0 reflection, all rows
stub-cleaned; stored selfgen rows now truncated after the verified
fence by `clean_for_store`) chained sft6→sft7: extraction still
collapsed (1/60, 32 runnable). The decline is **cumulative weight
drift across chained LoRA rounds**, not corpus composition — matching
the ReST-EM literature (M-step must restart from base each round).
Two repairs verified: 0.5·sft3+0.5·sft6 weight soup recovered 53
runnable (partial); the canonical re-base — one round from the base
checkpoint on the union of all verified data (290 external rows + 209
v2 replay, 0 reflection, val .4482, `sft8_fq`) — restored extraction
to **101/240, the sft3 peak**, at 2/60 pass@4 (noise-equal). Rule for
future rounds: retrain from base on the union corpus; never chain
sftN→sftN+1. Open gap: solve precision (~3%) — next lever is a bigger
verified union per round.

## Sandbox

All model-generated code routes through `research/persistent_executor.py`
(persistent workers) or `build_once_script()` (one-shot): PEP 578 audit
hook denies process/network/ctypes/frame/code-obj events, confines
fs ops to a per-worker jail, restricted builtins, env scrub, Windows Job
Object (tree-kill + memory cap). `self_play_sandbox.py` wraps persistent
+ once fallback; `infinite_curriculum._execute_sandbox` same containment.
Details in [[Security]].

## Live-learning flags

`--flux-gen-live` (implies `--flux-gen-channels`), `--flux-gen-consolidate`
per-epoch complement. L1/L2 stack validated on `lfm3_1p7b_cc_fq`:
L1 = SuffixMemory exact traces (recall CE 5.10→2.45); L2 = sleep-cycle
LoRA consolidation (lr 5e-4 + replay: fact CE 7.22→5.42, drift +0.31;
lr 3e-3 forgets catastrophically — rollback required by design).
`engine.consolidate_pairs()` is the in-engine L2 API.

## Spark micro-epoch SFT (2026-11-15)

Measured on spark_x26_1p7b / spark_sft_v9 (LoRA-r32, bs2): hardest-first **frontier** curriculum (--ft-curriculum frontier, new default) 0.566 vs 0.580 shuffled; warmup auto-clamped to `min(steps, max(2, steps//4))`; heldout still improving at 60 steps (no overfit upturn) � per-epoch budget is signal-limited, not overfit-limited. `--curriculum` was dead code until now (val-split + prefetcher shuffles destroyed ordering � fixed). Proposer: baseline prompt = 87.5%% solvable-valid; all prompt variants lost; `_DESC_HINT_BANK` deduplicated, logic/data_structures banks 5->10.

Engine fixes (same round): `auto_activate` no longer probes free VRAM before the allocator settles (was silently capping KV at 64 tokens � starved >64-tok generation); SDPA bias `.contiguous()` at call sites fixes static-graph decode crash. Scale confirm: 512-row ord_hard 0.5438 vs 0.5467 shuffled @60 steps � frontier holds at 2x scale; B=32 gen ~913 tok/s.

## Bonsai teacher bank + student GRPO (2026-12-01)

The robust coding RSI path is now split into a teacher bank and a student loop:

1. `scripts/selfplay_bonsai.py --mode propose` builds/extends a validated task bank while owning llama-server startup and cleanup.
2. `--mode solve` resumes solver work in batches keyed by `(task, solver configuration)`; `<run>.STOP` and `--max-minutes` interrupt cooperatively without counting incomplete attempts as done.
3. `--mode export-pool` writes external task pools. Keep train and frozen eval pools disjoint (`bonsai_task_pool_train.json` vs `bonsai_task_pool_eval.json`).
4. `infinite_loop.py --task-source external --training-mode grpo` trains the student on-policy and gates promotion with `_coding_evaluate` pass-rate delta on the frozen coding pool, not the chat/QA fast_eval score.

Measured control default: medium reasoning with 3072 solver tokens solved 37/50 fixed-harness banked tasks.

Stability details: chat/API completions are parsed as replies rather than concatenated with few-shot prompts; verify-script string args are repr-escaped; correctness-only all-pass GRPO groups are dropped; dead-sample filtering applies unconditionally; ExGRPO replay snapshots write atomically; STOP-requested GRPO cleanup exits without orphan candidate checkpoints; checkpoint sidecars move/archive/delete with their weights; directory checkpoints weight-swap through inner `model.safetensors`.