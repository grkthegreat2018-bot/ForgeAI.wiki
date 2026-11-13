# Spark SIFT Research — Efficient Fine-Tuning Program

Goal: fine-tune **Spark-X2.6-1.7B** (`spark_x26_1p7b`) with minimal compute,
memory, optimizer state, and touched parameters. All numbers below are
measured on the RTX 5070 (12GB) with `spark_sft_v9`, batch 4, seq ≤2048,
unless noted. Probes: `scripts/bench_sift.py`, `scripts/bench_spark_research.py`.

## Shipped SIFT stack (chronological)

| Feature | Flag | Measured result |
|---|---|---|
| SIFT core (structured importance-ranked slices, frontier truncation, prefix cache, 66MB adapter) | `--sift` | 33.25M touched (1.54%); step 1125ms vs LoRA 1288ms (−12.7%); −19.4% with prefix cache; VRAM 5.71 vs 5.78GB |
| Scoring modes (Gauss–Southwell / smoothed mean / OBS saliency) | `--sift-score-mode fro\|smean\|obs` | Same endpoint on clean data; obs leanest (31.77M) + fastest (1070ms); sign-flip test proves noise rejection |
| SIFT-N: guarded diagonal Gauss–Newton warm-start | `--sift-newton-passes N` | Start loss 0.668→**0.287**; 10-step loss 1.125→**0.305**; step time unchanged; Armijo line search makes it never-worse than zero-init |
| Loss-band data culling | `--loss-band LO HI` | Skips backward+step on out-of-band batches; NaN batches always skipped (shields a real all-masked-label NaN bug); `band-skip K/N` in logs |
| SIFT-ES: backward-free per-slice scale evolution | `--sift-es-polish N` | Holdout 0.945→**0.848** in 16 iters (256 forward-only evals, zero backward, zero optimizer state) |

SIFT-N math: `Δ = −λ·E[g]/(E[x²]+damp)` — input-factor half of K-FAC,
exact minimizer of the diagonal-quadratic surrogate, guarded by a per-slice
trust region (`0.25‖W_sel‖`) + Armijo backtracking on calibration batches.
SIFT-ES: one non-negative scalar gain per slice, antithetic OpenAI-ES on 2
fixed batches, gains folded into deltas (artifact format unchanged),
rollback if polish does not improve.

## Research-topic viability verdicts (2026-11)

| Topic | Verdict | Evidence |
|---|---|---|
| **PRISM optimizer** (anisotropic spectral shaping, arXiv 2602.03096) | **Not a win on SIFT deltas** | PRISM-lite (innovation-augmented Newton–Schulz, RMS-matched lr) vs fused AdamW, identical SIFT setup: loss 1.141 vs 1.125 @10 steps, step 1180 vs 1114ms (+6%). Muon-family orthogonalization does not pay on small slice matrices at this lr/horizon. Not integrated. |
| **Evolution Strategies (SIFT-ES)** | **Viable as backward-free polish** | First config diverged (lr 0.5, σ 0.1, sign flips). Tuned (lr 0.05, σ 0.05, clamp ≥0): eval 0.861→0.551, holdout 0.945→0.848. Shipped as `--sift-es-polish`. Slow per unit compute vs gradients — a polish stage, not a replacement. |
| **Two-stage vocab decode / PipeOwl-style static embeddings** | **Post-hoc shortlist not viable** | kmeans (256 centroids) on the tied 131072×2048 head; recall@10 of true top-10 logits: 0.30 @ 3% of vocab, 0.69 @ 12.5%, 0.79 @ 25%. Exact decode needs trained-in adaptive softmax or proper MIPS bounds — centroid scoring is too lossy. |
| **Hyperdimensional computing (random codebooks)** | **Structurally viable, far from lossless** | Random near-orthogonal 256-entry 8-dim codebook vs kmeans on real `out_proj` weights: MSE ratio 1.154 (training-free codebook ≈ kmeans), but relative MSE 0.39 vs 0.34 at ~1 bit/weight — nowhere near fp16 quality. Confirms rate-distortion floor. |
| **Linear associative memory** | **Capacity confirmed ≈ d** | Delta-rule writes, d=64: retrieval accuracy 1.0 @ n=16/32, 0.984 @ n=64, 0.93 @ n=128, 0.676 @ n=256. Quantifies the linear-attention/SSM recall gap. SIFT slice deltas are mathematically fast-weight low-rank writes (same family as DeltaNet updates). |
| **State-space models** | Reference only | Already in-repo (mamba3/GLA/GDN2); hybrids are the proven sweet spot (Spark's own SWA+full layout). |
| **Hierarchical latent recurrence** | Architecture-level, not an SFT-step win | Weight-shared recurrence cuts unique params but requires pretraining changes (V14 RSI-loop lineage). No short-run SFT effect. |
| **Subquadratic sparse attention** | Marginal at seq 2048 | Spark's sliding window (512) already caps attention cost at our training lengths; full-attn layers are 1-in-4. Training-only selection (e.g. Lighthouse-style) only pays at long context. |
| **Forward-Forward** | Not viable at LM scale | Local-goodness training remains well behind backprop; SIFT-N already captures the practical benefit (local closed-form updates) without the quality gap. |
| **HAZE (RRPRAM)** | Not viable as a base | Experimental numpy post-transformer; positional-pattern attention ≈ learned ALiBi, which RoPE/ALiBi already cover. No evidence base. |
| **Neuro-symbolic** | Data-side, not step-side | Value is verified data curation (already used in RFT external tasks), not training-step efficiency. |

## Reproduce

```powershell
$env:PYTHONPATH="D:\windsurf\ForgeAI"
.\venv\Scripts\python.exe scripts/bench_sift.py --steps 10 --skip-lora --skip-pc `
  --attn-units 2 --attn-gran 128 --ffn-units 4 --ffn-gran 16 --newton-passes 4
.\venv\Scripts\python.exe scripts/bench_spark_research.py prism   # optimizer A/B
.\venv\Scripts\python.exe scripts/bench_spark_research.py es      # backward-free polish
.\venv\Scripts\python.exe scripts/bench_spark_research.py vocab   # shortlist recall
.\venv\Scripts\python.exe scripts/bench_spark_research.py hdc     # codebook MSE
.\venv\Scripts\python.exe scripts/bench_spark_research.py assoc   # memory capacity
```

Tests: `pytest tests/unit/test_sift.py` — 20 passing.

## Round 2 topics (2026-11-10)

| Topic | Verdict | Note |
|---|---|---|
| **MTP aux loss** | Viable — next candidate | Spark cfg already has MTP heads; SFT-time aux loss = free spec-decode head training + extra supervision per token. Needs wiring + bench. |
| Latent reasoning | Architecture lineage | COCONUT/recurrent-depth — V14 RSI-loop already is this family; capability choice, not step-cost cut. |
| Diffusion / flow matching / EBM | Not viable for AR SFT | Needs different pretraining+sampling; CD training unstable. |
| Non-transformer archs | Same as round 1 | Hybrids = equilibrium; full swap = V14-scale port cost. |
| Feedback alignment / DFA | Redundant | Cuts the deep backward chain SIFT's frontier already skips; deltas are ~1 hop from the loss. |
| Predictive coding | Redundant niche | Local-error inference ≈ SIFT-N closed-form solve + ES polish (which have measured gains). |
| QF2 (Quick Firing) | Concept overlap | Hebbian one-shot updates, no backprop — bio cousin of shipped SIFT-N; unvalidated externally, ours is bench-verified. |
| RAVANA | Not relevant | Cognitive AGI architecture (concept graph + governor), not a training method. |

## SIFT-RSI loop on Spark (R72, 2026-11)

The self-play loop now runs end-to-end on Spark. Two blockers found +
fixed: `render_messages_for_config` ignored `config_name`, so Spark
proposals rendered as Jamba ChatML (0/112 parse attempts); the
`forgelm_v2_tokenizer` pin is now forgelm-only, other presets use their
own tokenizer. First epoch (`spark_x26_1p7b.sft6_src`, 6 tasks/16
steps): propose 6/6, solve 4/6, eval TIE 0.63/0.63 — promoted on decode
speed (warmup artifact, not capability).

**SIFT-RSI overfit fix (v4→v6)**: naive 20-step SIFT on 14 self-play
rows → HELDOUT −0.071 / ADJACENT −0.257 (damaged everywhere). Adding
GSM8K-train replay (52 rows) + loss-band [0.4,6.0] (early-stops at the
learnable frontier) + L2-SP anchor (λ=0.01): HELDOUT −0.008, ADJACENT
+0.009 — generalization preserved, still demoted at strict gate.

**v7 verification** (240 heldout + 35 adjacent, ban-inversion fixed):
HELDOUT −0.012, ADJACENT +0.029, overall −0.01 → demoted at strict
gate. Generalization preserved (noise-level heldout), real in-domain
gain, margin below the promotion bar. Next levers: more tasks/epoch,
`--lenient-promote --eval-threshold 0.05`, wider loss-band LO.

Gotchas: `--ft-anchor` takes a safetensors **file**, not a dir;
loss-band [0.3,8.0] + SIFT-N on 14 rows → NaN first loss → total cull;
the 90% RAM-guard silently zeroes epochs when zombie `python.exe` procs
hold ~20 GB — check for orphans on repeats.
