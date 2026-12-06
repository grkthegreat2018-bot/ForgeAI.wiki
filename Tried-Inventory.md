# Tried Inventory — Experiments & Angles

Master index of every experiment, technique, and angle the project has
already explored. **Future agents: check this before proposing a
technique** — many entries are recorded dead ends with measured reasons.

**Legend**: ✅ shipped · 💤 dormant (built, not in live path) ·
❌ dead-end (measured, don't retry blindly) · ↩️ reverted ·
📦 shelved (worked or partial, parked with revisit conditions) ·
📋 queued/unbuilt

> **Source-gap caveat**: `docs/CHANGELOG.md` was rotated — rounds 1–31
> and 42–43 survive only as scattered AGENTS.md references
> (`docs/INDEX.md` still claims they're in CHANGELOG — stale).
> R49+ lives mostly in `.devin/scratchpad.md`.

## Sub-pages

| Page | Covers |
|---|---|
| Rounds-32-48 *(page pending)* | quant / KV / stability / adapters era |
| Rounds-49-70 *(page pending)* | frontier arch, FluxLM, static graphs |
| EXP-1-Architecture *(page pending)* | 11 controlled experiments on Qwen2.5-0.5B |
| FluxLM-Channels *(page pending)* | ~25 memory families: wins + dead ends |
| Quant-Attempts *(page pending)* | AWQFP4 champion → sub-2-bit dead ends |
| [[KV-Strategies]] | 31 registered, 4 live |
| Decode-Attempts *(page pending)* | spec paths, graph attempts, 58 `use_*` flags |
| Training-and-Adapters *(page pending)* | 7 adapter families, optimizers, RL, landed fixes |
| Model-Ports *(page pending)* | 5 shipped, 1 shelved, 1 on hold |
| Reverts-and-Postmortems *(page pending)* | bad promotions + lessons from external failures |
| Do-Not-Retry *(page pending — shortlist inline below)* | revisit conditions |

## Do-not-retry shortlist (the TL;DR)

1. Untrained recurrent-depth looping (NLL 2.99→5.82)
2. Diffusion drafts on frozen small models (accept 3–8%)
3. Python-level head gating / early exit (overhead > savings)
4. Fuzzy fast-weight memory (Titan/GDN2) for fact recall (~2.0n vs
   ngram ~4.3, GDN2-only 0.00)
5. Post-hoc ternarization; sub-2-bit PTQ without QAT
6. Attention-optimized PTQ on SSM blocks (PPL ~13M)
7. specbound on conv/attn hybrids (8× slower + diverges)
8. suffix_draft on Spark; flux spec decode (net loss)
9. Weight-space lossless compression beyond ~1.3× (entropy floor)
10. Mixed-corpus FluxLM without domain lanes (regression)
11. learn=True serving for flux (self-poisoning)
12. Empty-HF-snapshot tolerance (silent random weights — engine should
    refuse)

## Open / revisit conditions

- Rocinante parity → layerwise hidden-state bisect (`.devin/parity_1tok.py`)
- Flux spec decode → when decode >10ms/tok or device-side drafting exists
- NDP → retrieve-subset + NDP on selected pages only
- gv channel → semantic variant classes or self-limiting Hedge weight
- Consolidation on packed `_fq` ckpts → post_ce>pre_ce instability
  uninvestigated
- Double-engine OOM on low-VRAM hotswap → confirmed open bug
- Packing doesn't reset conv/SSM at doc boundaries → cross-doc leak
- Post-SFT long-context "attention amnesia" probe (predicts hybrid NIAH
  ~58% degradation; QK-Restore recipe)
- batched|snapkv 21.6 tok/s anomaly → unexplained
- Hedge mixture collapse at corpus scale → diagnosed, unresolved
- 📋 researched-not-built: EAGLE-3 draft head train, NVFP4 SM120 patched
  kernels, DuoAttention, R-CLA key, ROSA channel, REAP (needs trained
  MoE), WINA gating, LIFT sparse-FT, PLE

## R71 � Streamed Intelligence program (5 lanes shipped, all measured)

- **B1 StreamHead** (airllm_streamer rewrite): pinned+ring prefetch �
  3.3 -> 30-36 tok/s synthetic (~10x). bf16 beats int4 on PCIe 5.0.
- **B2 ECQ codec**: lossless bf16 10.73 b/p (~entropy bound); ECQ-16
  3.84 b/p; ECQ-32 +2.6 dB vs int4 rate-matched.
- **B3 LoRA-ES**: forward-only ZO adapter training; full/block/fisher
  modes. Trains at inference memory.
- **B4 FisherFold**: diagonal-Fisher-weighted merge (gate/interp) for
  sftN rescue without re-train. Verified both directions on real ckpts —
  bad donor (sft6) → damage fully reverted; good donor (sft9) → α dial
  keeps 36→74% of skill. **240-task runnable eval**: sft6_fq 0/240 →
  sft6_fisherfold **39/240 (16.2%) beats base 12.9%** — rescue merge
  extracted algorithmic skill (max_subarray, fibonacci, prime_factors)
  from a 0%-pass donor. Also surfaced: sft9_fq 5/240 — runnable-task
  collapse CE didn't show; fisherfold recovered it to 12.5%.
- **B5 LoopThink**: VerifierGate early-stop on recurrent middle blocks.
  Ungated loop diverges (1.64->6.58); 60-step LoopGates (12 params) =>
  **1.529 vs 1.644 = -6.9% loss at +25% latency** on frozen
  spark_x26_1p7b. Holdout-verified: -5.5..-8.1% on unseen texts,
  cross-domain -2.6%. Wired live via FORGE_LOOPTHINK=k,max,g[,thr],
  gates.pt. Depth-at-inference confirmed.
- **B6 Lookahead** (FORGE_LOOKAHEAD): n-gram draft + batched verify,
  exact std parity (rep-window gen-only-last-64, eos-append, degen
  guard). 2.2-2.4x code, ~0.85-1.0x text. Note: mechanism = the
  existing `ngram_speculative` strategy hardened to exact parity +
  adaptive cooldown — not a new capability, a correct one.
- **KV-ECQ probe**: real spark KV entropy lo 3.97 + hi 1.38 bits →
  ~3.0x lossless ceiling (57.3KB→19.2KB per token). Parked: needs a
  GPU-side entropy coder; kvtc-style lossy needed beyond 3x.

## 2026-11-21 Granite/probe round (Spark?Granite migration)

**Shipped / confirmed:**
- **INT4 KV cache** (Q6): packed nibbles, per-channel K + per-token V
  scales, dequant-on-read in `PreAllocatedKVCache`. Granite CE +0.028
  (~lossless), 3.9x cache memory, coherent greedy output. 2-bit KV is
  dead (+1.64 dNLL); sink-exemption unneeded at >=4-bit.
- **GRPO vocab-path chunking** (Q101): all logp/entropy/KL terms now
  computed chunked from hidden states (`_skip_head` forward) � no more
  materialized [B,T,100k+] logits. ~0.5�2.2 GB peak saved.
- **BridgeKV anchor** (T6): MLA layer-0 `kv_down_proj` latent decodes to
  token-id at 0.966 held-out via linear codebook; a single [512,512]
  ridge corrector -> **0.978**. Layers 1-35 are fully contextualized
  (~0 top1) � anchor on layer 0 ONLY.
- **FlashInfer 0.7.5 on Windows/SM120** (Q18): JIT pipeline DOES work
  after ~12 local patches (ninja paths, MSVC/CUDA13.1, link rule, header
  type fixes). Prefill verified in granite geometry. Caveats: patches
  live in site-packages; `single_decode` rejects granite group_size=5;
  nccl dep unavailable; perf vs SDPA unmeasured.

**Dead ends (both models):**
- ESP mask-token drafting � predicts nothing (worse than zero-control).
- Frozen-trunk LoopThink � fails equal-params AND equal-FLOPs audits;
  context spend wins 20-70x. States undifferentiated (CKA?1.0).
- Early-loop drafting � top1 agreement 0.08-0.33.

**Bounds established:**
- T17: granite GSM8K reasoning knee at ~256 gen tokens (EOSes 105-322,
  tail ~5%); bigger budgets buy nothing ? rollout cap ~256-320.
- T16: hybrid joint recall 100% at N<=128 pairs through ~8k ctx �
  SSM/hybrid ceiling irrelevant at deployed scale.
- T18: schema projection tax is large (69% of raw argmax steps
  schema-invalid) ? DCCD two-pass mandatory-tier for tool calls.
