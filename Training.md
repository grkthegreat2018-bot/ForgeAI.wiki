# Training

`forge/training/` — `runners/` (sft_train etc.), `losses/`, `optim/`,
LoRA variants, `training_utils.py`. Training venv: `venv_train`
(`requirements_train.txt`).

## `sft_train` (`forge/training/runners/sft_train.py`)

```
python -m forge.training.runners.sft_train --data <jsonl> \
    --checkpoint <ckpt> --save <out> --max-steps 30 --lr 1e-5
```

**Data formats**

- `tool_use_fc`: JSONL `{"messages":[...]}` — multi-turn function calling
- `short_cot`/`code`/`tool_use`: `{"prompt":…, "response":…}` single-turn
- `--chat-format spark` — Spark tokenizer chat format + tokenize
  normalization (Spark gotcha: plain-HF tokenizer fallback needed —
  gigatoken can't parse its CJK pre-tokenizer)

**Features**

- Completion-only loss (prompt masked −100); per-turn splitting
- **Chunked CE** (`losses/chunked_ce.py`) — fused linear+CE, no [B,T,V]
  logits materialization (2–3× slower than Liger Triton but universal)
- `teacher_logp` distill path — `--distill*` consumes teacher logprobs
  (`scripts/score_teacher_logprobs.py` char-offset teacher→student map;
  validated 150 rows / 0 unmapped)
- LoRA (`--lora-*`), gradient checkpointing, EMA, torch.compile
  (`--compile` is neutrality-verified on Spark SFT), cosine+warmup,
  grad clip 1.0
- `--resume <ckpt>` — consumes `.train.pt` sidecar
  (`load_training_state`: weights+optimizer+RNG+EMA+step,
  `start_step=step+1`, overrides `--checkpoint`); SIGINT handler
  emergency-saves `interrupt_stepN`
- `--stop-file` — graceful detached-trainer interrupt
- Atomic writes on `.lora.safetensors` + SFT/validity exports
  (tmp + `os.replace`)
- `--distill` flag is parsed but **STUBBED** in one path — check help

**Correctness fixes baked in** (don't regress)

- `_tokenize_cached` namespaces disk/LRU token cache by tokenizer
  identity (cross-vocab poisoning → CUDA embed gather assert)
- tokenizer selection is checkpoint-aware when `--tokenizer` absent
- `use_chunked_ce`/`ce_chunk_size`/`use_mtp` synced onto `model.config`
  post-build
- uniform-1.0 `sample_weights` → None so chunked-CE/`teacher_logp`
  engages
- `save_training_checkpoint` meta records `tokenizer_path` →
  `from_checkpoint` `_tokenizer_from_meta` reads it (bare `.safetensors`
  otherwise silently got the canonical 65536-vocab tokenizer)
- `_resolve_tokenizer_source` (2026-11-07): `--tokenizer` -> ckpt dir ->
  bare-file `.meta.json` `tokenizer_path` -> canonical default; vocab
  guard = hard error when tokenizer vocab > model vocab (spark sft3
  mis-tokenized every row via the default fallback: loss ~10 vs CE 0.64)
- Loader dedup keys on prompt+response — RFT k-variants survive
  (prompt-only dedup had dropped 259 to 50 proposer rows)
- Periodic step saves under manual LoRA are adapter/qscale-only by
  default (`--full-step-saves` opts out): ~7x less SMR I/O per save and
  no full-weight CPU copy (the RAM-spike kill moment). Resume detects
  `lora_only` in the sidecar and re-injects adapters onto
  `base_checkpoint`
- `torch.compile` call fixed for torch 2.11 (no `cache_dir` kwarg ->
  `TORCHINDUCTOR_CACHE_DIR`; default mode, not reduce-overhead)
- Anti-overfit recipe: fresh selfgen data each round +
  `--val-every 25 --early-stop-patience 3` (held-out 5% split); each
  val improvement snapshots the LoRA adapter to `<save>.bestval.
  safetensors` (~76MB) so the best — not last — step is recoverable
- training-gated embed bounds check in `llm.py`

**Evolve eval-harness hardening (2026-11-07)**: secret-env scrub is now
deny-wins at all three sites (`_candidate_eval`, `eval_pool`,
`persistent_executor`) — a secret-regex match survives only via the
exact-match `TOKENIZERS_PARALLELISM` exception; the old prefix
allowlist leaked `FORGE_API_KEY`/`NVIDIA_API_KEY`/`NODE_AUTH_TOKEN`/
`CARGO_REGISTRY_TOKEN`/`OS_PASSWORD`. The subprocess evaluator emits a
per-eval `_nonce` inside `__RESULT__` and exits via `os._exit` so
candidate `atexit` forgeries never run; `code_evolve._eval` validates
the nonce and fails closed. Promotion replication never uses the eval
pool (in-process results are forgeable) — the pool is a first-pass
filter only. Bench/test inputs in all 131 evolve targets are
fresh-seeded per eval (`SystemRandom`) — fixed seeds let candidates
specialize to known inputs.

**Status fan-out**: `write_status_json` → wandb (`FORGE_WANDB=1`) /
tensorboard (`FORGE_TB_DIR=`), env-gated, every runner (A9).

## Optimizers (`forge/training/optim/`)

Muon family — `muon_sf_plain` is the production V3 baseline new
optimizers must beat; `cpu_offload` V4 baseline for the 12 GB card.
`fp8_training.py` (Smooth-SwiGLU), `r21_cross_domain.py` (HashedNLRQ),
`hybrid_offload.py` (CPU/GPU split offload for training state).
bitsandbytes 8-bit/4-bit optimizers available on Windows+Blackwell
(falls back to `torch.optim.AdamW` if absent).

## LoRA variants

`forge_adapter.py`, `bitnet_lora.py`, `dlora.py`, `dora.py`,
`adapter_variants.py`. Separate registry roots per base model —
`forge/evolution/loras/` (qwen3b), `forge/evolution/loras_lfm3/` (LFM3;
the qwen3b adapter would shape-crash on LFM3). LoRA targets on LFM3:
`q_proj,k_proj,v_proj,out_proj,in_proj,w_gate,w_up,w_down` (`out_proj`
covers GQA+conv; `gate_proj` skipped by min_size). Multi-GB merged-model
saves live under `research/checkpoints/lora_merged/<registry>/`.

**Fused-QKV LoRA (2026-11-05 fix, `d003e24`)**: on models with fused
`qkv_proj` (Spark-X2.6 and any `_fused_qkv` build), targeting
`q_proj/k_proj/v_proj` attaches adapters to **dead modules** — the fused
forward never calls them, so `lora_B` stays zero and attention never
adapts. Target `qkv_proj` instead: the adapter is applied to the fused
GEMM output before the q/k/v/gate split, and `merge_lora_adapters`
mirrors the merged delta back into the separate projections so both
checkpoint representations agree. `convert_to_bitnet_everywhere` now
clears `_fused_qkv`/`_fused_gate_up` when it ternarizes the underlying
linears (previously the stale fused weights stayed live and the BitNet
modules + adapters were dead code).

**SFT gotchas (sft1 postmortem, `56e0437`)**: `--bitnet-everywhere`
(default ON) makes adapters learn *ternary-quantization compensation* —
merged onto fp inference weights that correction is destructive noise.
For SFT on a shipped-fp model use `--no-bitnet-everywhere` +
`--manual-lora`. `--pack-sequences` (default ON) concatenates examples
with no boundary attention mask (`emit_cu_seqlens` exists but is
unconsumed) — cross-doc prediction inflates loss; `--no-pack-sequences`
for clean supervision. A healthy 1.7B SFT loss is ~1; if the run sits at
~10 the setup is wrong — abort and check, don't finish it.

## SIFT — Structured Importance-ranked Fine-Tuning (R70, `forge/training/sift.py`)

Alternative to LoRA-SFT that trains **real weight slices** selected by
measured importance, not adapters. `sft_train --sift` (+14 `--sift-*`
knobs); incompatible with lora/bitnet/qlora/forge_quant (auto-disabled).
See [[Spark-SIFT-Research]] for the full probe-verdict research log.

Follow-on wins: `--sift-score-mode fro|smean|obs` (OBS-saliency selector);
`--sift-newton-passes N` guarded diagonal Gauss–Newton warm-start (start
loss 0.668→0.287, 10-step 1.125→0.305); `--sift-es-polish N` backward-free
per-slice scale evolution (holdout 0.945→0.848, zero backward passes);
`--loss-band LO HI` mid-loss-band culling (skips backward on out-of-band
batches, NaN-shield, `band-skip K/N` logged);
`--sift --mtp-weight W --mtp-n-heads 1` trains the MTP speculative-decode
head during SIFT (adapter heads ~8M params, tied main head frozen; MTP
params land in the final merged save, not the sift_only adapter).

Pipeline: one calibration fwd+bwd → true `||dL/dW||_F` per functional
unit (attn head/sub-head blocks, FFN neuron blocks; Gauss–Southwell
selection) → pick a backward *frontier* covering `--sift-frontier-mass`
of gradient mass (blocks below get zero trainable tensors → no autograd
graph at all) → attach zero-init slice deltas `y[...,sel] += x @ Δᵀ`
(lossless init, merged into W on save/reselect) → optional
`--sift-prefix-cache` reuses the frozen prefix's hidden per row across
repeat views (content-hash keyed, bit-exact inject).

Artifacts are tiny: `.sift.safetensors` adapter = sel+Δ+side only
(66MB vs 4.1GB merged); resume re-bases onto `base_checkpoint` — never
pass the adapter itself as `--checkpoint`. Spark bench
(`scripts/bench_sift.py`, spark_sft_v9): 33M touched ≈ LoRA-r32,
−12.7% step time (−19.4% w/ prefix hits), better loss trajectory,
4.06GB train VRAM at bs4×seq2048. Tests: `tests/unit/test_sift.py` (20).

## GRPO (`forge/self_play/grpo_trainer.py`)

Fully implemented: MC-GRPO (median baseline, small groups), turn-level
advantages for multi-turn tool use, KL penalty `KL(π||π_ref)`, PPO
clipping, ACR monitoring, extensions SC-GRPO/OM-GRPO/GVPO, continuous
0..1 tool-use rewards. `dpo_align.py` consumes `export_pairs` +
`export_validity_pairs`.

## Losses (`forge/training/losses/`)

`chunked_ce.py`, `adaln_zero.py` (DiT conditioning), focal loss
(γ=4.93 promoted), `LinearCrossEntropyLoss` via torch 2.13.

## Data

- `research/data/finetune/` — azr_epoch1, r30/r31 mixed rounds, bbh,
  gsm8k, metamath, orca_math, code_alpaca, magicoder, no_robots,
  openhermes, r31_single_tool/multi_turn, `tasks/`
- `data/hf_datasets/` — distillation sets (bbh, bigbench, codeforces,
  dolphin_r1, folio, gsm8k, hermes_fc, math_hard, no_robots…)
- `data/eval/` — external eval JSONL (`scripts/download_eval_data.py`)

## Crash recovery

`forge/training/crash_recovery.py` — RLock (signal-handler deadlock fix),
weights_only fallbacks warn loudly, optional zstd snapshots.

## R71: LoRA-ES � forward-only zeroth-order adapter training

`forge/training/lora_es.py` trains LoRA A/B (or any param subset) with
antithetic evolution strategies � loss evaluations only, never backward.
Memory � inference (weights + one batch of logits) instead of full SFT:
a 2B model fine-tunes in ~5 GB.

Modes (`perturb_mode`): `full` (MeZO-style), `block` (block-coordinate �
each direction perturbs a random subset of tensors), `fisher` (per-param
eps scale from `merge_models.fisher_diag` � steers budget away from
base-critical weights; B3xB4 cross-lane).

`attach_lora(model, rank, name_filter, init=)` wraps nn.Linear with
LowRankBypass (`y = Wx + s*xA^T B^T`). Driver: `scripts/lora_es_train.py`
(--measure-vram prints ES peak vs one backprop step).

Init modes matter more for ZO than for backprop:

- `zero` — standard LoRA init, but DEAD for ES: with A or B at zero the
  adapter output is identically 0 and finite differences on either
  matrix still read 0 (each multiplies through the zero partner).
- `randn_ab` — both matrices nonzero; works but damages the model at
  init (eval CE 1.89 -> 1.96) and never recovered past baseline.
- `pissa` — adapter = top-r SVD components of W (`B=U_r*S_r`, `A=V_r^T`),
  base weight shrunk to the residual (arXiv 2404.02948). Function-
  preserving AND ZO-perturbable: probed eval CE unchanged at attach
  (1.8892 -> 1.8777, same 8 texts).

Real spark_x26_1p7b, rank-8 ffn adapters (168 tensors, 5.85M params),
100 ES steps, ~3.9 GB peak:

| init | eval@0 | eval@100 |
|---|---|---|
| randn_ab | 1.963 | 1.682 |
| pissa | 1.888 | **1.422** — first ZO adapter to beat the unadapted model (-25%) |

Longer run (400 steps, block mode, lr-decay + best-eval snapshot):
eval CE 1.49 → **1.115** (-25%). BUT — honest negative: the adapter
*halved* runnable pass@1 (27.5% → 13.8%, pass|fn 30.6 → 15.1) — mean
CE gain came from surface fluency, not correctness. LoRA-ES is a
proven memory-efficient trainer (~3.9GB) but the objective needs to
be task-aligned (reward/pass signal, not CE).

Notes: PiSSA splits are seeded per-layer (`crc32(name)`) so adapter
load is bit-reproducible; constant-lr ZO diverges on long runs —
always decay lr and keep the best-eval snapshot.

Honest limit: ZO gradient cos ~ sqrt(n_dirs/dim) � measured 0.117 @ 32
dirs on d=2048. Needs many directions or small adapters; best for
adapter-scale updates, not full pretrain.
