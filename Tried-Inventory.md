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
| [[Rounds-32-48]] | quant / KV / stability / adapters era |
| [[Rounds-49-70]] | frontier arch, FluxLM, static graphs |
| [[EXP-1-Architecture]] | 11 controlled experiments on Qwen2.5-0.5B |
| [[FluxLM-Channels]] | ~25 memory families: wins + dead ends |
| [[Quant-Attempts]] | AWQFP4 champion → sub-2-bit dead ends |
| [[KV-Strategies]] | 31 registered, 4 live |
| [[Decode-Attempts]] | spec paths, graph attempts, 58 `use_*` flags |
| [[Training-and-Adapters]] | 7 adapter families, optimizers, RL, landed fixes |
| [[Model-Ports]] | 5 shipped, 1 shelved, 1 on hold |
| [[Reverts-and-Postmortems]] | bad promotions + lessons from external failures |
| [[Do-Not-Retry]] | shortlist + revisit conditions |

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
  sftN rescue without re-train. Formula unit-verified; real eval queued.
- **B5 LoopThink**: VerifierGate early-stop on recurrent middle blocks.
  Ungated loop diverges (1.64->6.58); 60-step LoopGates (12 params) =>
  **1.529 vs 1.644 = -6.9% loss at +25% latency** on frozen
  spark_x26_1p7b. Depth-at-inference confirmed.
