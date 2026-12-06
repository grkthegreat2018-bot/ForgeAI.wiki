# Evolution & RSI Loop

`forge/evolution/` — three layers: **ForgeEvolve** (domain optimizer),
**CodeEvolve** (program evolution), **RSI loop** (evolve → SFT export →
LoRA hone → next round). Roadmap: `docs/EVOLVE_ROADMAP.md`.

## ForgeEvolve (`engine.py`, `domain_spec.py`, `domains/`)

MAP-Elites/bandit evolutionary optimizer over `BaseDomain` specs.
CLI: `python -m forge.evolution --domain <name>`. `scout.py` =
OpenEvolve-lite discovery engine (TPE proposer + domain bandit +
cross-domain param priors). Non-code domains exist: `cev_math_solver`
(accuracy), `cev_rle_codec` (compression ratio). `Target.resolve` checks
`targets/` then `domains/`, both in `DEFAULT_TARGETS`.

## CodeEvolve (`code_evolve.py`)

OpenEvolve-style **program** evolution. `Target` files declare
`SEED_CODE`/`REQUIRED`/`test(ns)`/`bench(ns)`/`METRIC`/`GOAL`. Proposers
(`mut`/`mix`/`llm`/`basin`/`api`/`bes`/`none`) emit candidates → free gates → isolated
eval (`_candidate_eval.py` subprocess or persistent `EvalPool` workers)
→ replicated verify → promote on verified win only.

**Proposer**: LFM3-1.7B (`lfm3_1p7b_cc` port, fp32 parity 3.6e-5, `_fq`
1.43 GB pack). Tools in-context: `SEARCH:`/`FETCH:`/`INSIGHT:` with
budget+cache caps (`research.py` free keyless chain: ddgs → arXiv +
Semantic Scholar → tavily/exa fallback; `jina_fetch` → trafilatura).
`--proposer-think` (reasoning prefill), `--proposer-compile`,
`--lora-root`/`--lora-tag` (tagged adapters), `--no-eval-pool --workers 1`
(serial debug). `LLMProposer.release_engines()` frees VRAM between
evolve/hone; `safety_margin_gb=3` keeps the compositor alive.

**API proposer (`--proposer api`, `APIProposer`)**: remote teacher over
any OpenAI-compatible chat endpoint (`api_url` / `FORGE_API_PROPOSER_URL`,
default `api.deepseek.com`, model `deepseek-flash`, key from
`api_key_env`/`DEEPSEEK_API_KEY` or `.env`). Zero VRAM — the GPU stays
free for training/eval between bursts. Reasoning teachers emit a
`reasoning_content` channel wrapped in `<think>` and traced to
`results/api_proposer_traces.jsonl` — a free reasoning-distillation
corpus. `api_workers` parallel requests, transport via `curl.exe`.

**BES proposer (`--proposer bes`, `forge/evolution/bes_proposer.py`)**:
bidirectional-search proposals — a backward goal-decomposition pass asks
the model for a bounded numbered sub-goal list (`bes_subgoals`, ≤8:
contract, steps, edge cases, the metric-winning property), then a
forward joint-solve pass emits ONE fenced program satisfying all of
them. Wraps `LLMProposer` (same engine/LoRA/SEARCH machinery), so each
proposal costs 2 gen passes; bursts batch both phases. Decompose
failure degrades to a plain `llm` call.

**Auto-targets**: `auto_targets.py` — `@self_improve` harvester →
`targets/auto_*.py` specs from live production source; 12 functions
annotated, merged into `rsi_evolve` by default.

**LLM-generated targets**: `scripts/gen_llm_targets.py` →
`targets/llm_*.py` (111 specs — attention scores, RoPE, quant packing,
string/geometry kernels; `TAGS=['llm-generated']`). Grew the target pool
26→137 (34.3% of generations valid — see [[Tried-Inventory]]).

**Steal-first features** (shipped): FunSearch k=2 parents, STaR repair
regen, engine_tools web fallback, hint bandit (`_HINTS` Beta arms →
`mutator_op_stats`), eval-cascade cheap gate, FunSearch island cull+clone,
MAP-Elites bins, hardened `_extract_code` (think-strip, leaked ChatML
markers, fence variants, required-name preference, prose salvage),
primed prompts, conditional output contract, same-batch dedup,
`_tried_gists` anti-dup, proposal telemetry, `export_validity_pairs`.

## RSI loop (`scripts/rsi_evolve.py`)

Per round: run target set → `export_sft` (verified child>parent pairs) +
`export_validity_pairs` (malformed/dup as rejected — validity-DPO) →
`finetune_proposer --mode lora` hones tagged adapters that hot-swap next
round. **The proposer trains on its own verified wins.**

```powershell
.\venv\Scripts\python.exe -u scripts\rsi_evolve.py `
  --model research\checkpoints\lfm3_1p7b_cc_fq `
  --lora-root forge\evolution\loras_lfm3 `
  --proposer basin --llm-every 1 --basin-batch 32 `
  --min-new 32 --finetune-every 1 --research `
  --db forge_evolve.db --status results/rsi_lfm3 --minutes 60
```

Other CLIs: `scripts/fn_evolve.py` (single target), `evolve_all.py`
(evolve-only), `evolve_watch.py` (live status), `show_winners.py`
(review promoted code), `ledger_audit.py` (promotion-ledger audit).

## Durability (what survives SIGKILL)

- `code_programs` rows — every candidate INSERTed per eval (code,
  metrics, score, stage, prompt, parent_hash)
- `code_insights` — verified wins land immediately
- `mutator_op_stats` — mutator bandit persisted, warm-starts
- Incumbent resume (`cfg.resume` default): re-gates all-time best
  through CURRENT test, repopulates island elites + dedup from
  `code_programs`
- WAL journal on the DB

Lost on kill: in-flight evals, per-island bandit arms (memory-only),
the `runs` summary row.

## Promotion policy

Promote on **verified** win only. Reverted examples (synthetic-metric
reward hacks): MoE top_k=1 (trivial non-ensemble), RoPE θ=10M (angle
diversity ≠ quality), warmup=0 (AUC ≠ stability), label-smoothing 0.29.
Scoring now has diversity/compat/stability/smoothing penalties.

## Queued work (roadmap)

Randomized bench inputs (reward-hack armor) · API-teacher **ensemble**
proposals (single-endpoint `api` proposer shipped; ensemble over the
`forge/distillation` free-tier pool remains) · GemLite+HQQ proposer path
· `sft_train --distill` implementation · LoftQ/QA-LoRA init · expanded
auto-target coverage · AWQ/GPTQ-style `prequant_forge_quant` quality.

## 2026-12 proposer-training correctness update

- Canonical proposer-base resolution now lives in `forge/evolution/proposer_base.py`: explicit `--model`/`--base` wins, otherwise only Forge-native LFM3 checkpoints with `forge_convert.json` are valid defaults. Raw HF Qwen is never a silent LoRA-training fallback because trained adapter keys cannot hot-swap there.
- `scripts/rsi_evolve.py` resolves the proposer base once before burning eval budget and passes the same artifact to `scripts/finetune_proposer.py`; LoRA hone mode requires conversion metadata rather than guessing HF key names.
- SFT export now attributes each verified child to the actual evaluated parent (candidate-hash or embedded-current-best evidence), rejects cross-target parent collisions, and exports validity-DPO chosen/rejected rows beside positive SFT rows. Explicit per-row rewards are mean-normalized per output file/tag while legacy rows without rewards keep weight 1.0.
## 2026-12-05 gate-audit update: metric regressions + editor probe

Audit found replicated verify, noise-aware margins, isolated promotion
evals, and the regression ratchet already in place — the missing halves
were granularity and editor/target separation:

- **Per-metric repair/regression tracking** (code_evolve.py): the
  _verified gate now collects per-rep metric dicts for both sides;
  metric_deltas() flags any key moving >5% with heuristic polarity
  (higher-better vs lower-better by name). Win insights and logs carry
  egress:/epair: key lists — a promotion trading memory or accuracy
  for the target metric is now visible in the ledger instead of hidden
  inside a single scalar.
- **Editor-vs-target separation** (self_play/infinite_loop.py): the
  Gödel-guard. A frozen 4-seed _EDITOR_PROBE scores each epoch
  candidate's ability to emit parseable task proposals (greedy =>
  deterministic given weights), parsed through the canonical
  _parse_proposal on a stub host so curriculum state is untouched.
  editor_score/editor_trajectory land in status.json beside the
  capability probe — editor regressions are visible even when task
  scores keep rising.