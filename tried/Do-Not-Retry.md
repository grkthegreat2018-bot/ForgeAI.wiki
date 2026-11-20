# Do-Not-Retry Shortlist + Open Items

The actionable page for future agents. Each item has a measured reason.
Back to [[Tried-Inventory]].

## Do not retry

| # | Technique | Measured reason |
|---|---|---|
| 1 | Untrained recurrent-depth looping | NLL 2.99→5.82 @8 iters (EXP-1 `exp_loop`) |
| 2 | Diffusion drafts on frozen small models | accept 3–8% (`exp_diffdraft`) |
| 3 | Python-level head gating / early exit | 57–72 vs 86 tok/s — overhead > savings (`exp_dynscale`) |
| 4 | Fuzzy fast-weight memory for fact recall | ~2.0n vs ngram ~4.3; GDN2-only 0.00 |
| 5 | Post-hoc ternarization; sub-2-bit PTQ without QAT | TernaryPTQ PPL 284K, BTC-LLM 8M–45M (R48) |
| 6 | Attention-optimized PTQ on SSM blocks | BitNet-PTQ on Mamba → PPL ~13M (R40) |
| 7 | specbound on conv/attn hybrids | 8× slower AND diverges on LFM3 (R60-5) |
| 8 | suffix_draft on Spark | +inf clamp, 21.8 vs 62–76 tok/s |
| 9 | Weight-space lossless compression >~1.3× | bf16 byte entropy 6.29/8; near-full-rank |
| 10 | Mixed-corpus FluxLM without domain lanes | measured regression (EXP-6) |
| 11 | learn=True serving for flux | self-poisoning |
| 12 | Empty-HF-snapshot tolerance | silent random weights — engine should refuse |

## Open / revisit conditions

- **Rocinante parity** → layerwise hidden-state bisect
  (`.devin/parity_1tok.py`)
- **Flux spec decode** → retry when decode >10ms/tok or device-side
  drafting exists
- **NDP attention** → retrieve-subset + NDP on selected pages only
- **gv channel** → needs semantic variant classes or self-limiting
  Hedge weight
- **Consolidation on packed `_fq` ckpts** → post_ce>pre_ce instability
  uninvestigated
- **Double-engine OOM** on low-VRAM hotswap → confirmed open bug
- **Packing doesn't reset conv/SSM at doc boundaries** → cross-doc leak
- **Post-SFT long-context "attention amnesia"** → probe predicts hybrid
  NIAH ~58% degradation; QK-Restore recipe on file
- **batched|snapkv 21.6 tok/s** anomaly → unexplained
- **Hedge mixture collapse at corpus scale** → diagnosed (h0 0.972/o3
  0.982 recitation), unresolved

## Researched but not built (📋)

EAGLE-3 draft-head training · NVFP4 SM120 patched kernels ·
DuoAttention per-head KV budget · R-CLA key · ROSA channel · REAP
(needs a trained MoE first) · WINA gating · LIFT sparse-FT · PLE ·
MoVA key · DSA indexer · zc-RMSNorm flags

**2026-11-20 queue** (full detail `.devin/scratchpad_research_lacuna_r2.md`,
55 items): mid-depth-scored SnapKV · ESP training-free MTP probing ·
MTP+GatedLoRA post-train (B≥32 spec decode) · LoopSpec loop-depth
drafting · aLoRA prefix-KV reuse · hedge capacity-law whitening ·
CCR task-packed GRPO · Lite-PPO 2-trick · QAD for `_fq` consolidation ·
SWARR locality analysis · SOPHIA state-conditioned loop-break ·
GemLite/NVFP4 batched-GEMM split · FlashInfer hd256 decode ·
TK2.0 megakernel · POD fused prefill+decode · CSV-Decode int8-shadow
LM head · TransMLA · AQUA-KV · ReadKV progressive codes · MiSTiQ
trellis-MX · DSA/MSA indexer · KDA V15 · LoLCATs linearize ·
retrofitted-recurrence curriculum · ZigzagAttention · RLKV head probe ·
MoR per-token depth · Net2Net depth growth · Scion/NorMuon/COAT ·
Tequila/BITCOS/ParetoQ/Sherry · TTRL · AR3PO/DEPO/CROPI ·
evolved-merge-coefficients.

Superseded 📋 framing: DuoAttention → ZigzagAttention (layer-exclusive)
or RLKV (GRPO-guided); DSA indexer → MSA per-GQA-group or DSV4.1
LatentIndex; EAGLE-3 → MTP+GatedLoRA/SpecFormer for batch regime.

**Round 2b** (same file, Q56–Q72 + T8–T12): STree packed tree-scan for
SSM/GDN layers · FastGRPO online draft learning on rollout hidden
states · MuToR register-token MTP via LoRA · SAM-Decoding dual suffix
automaton over rollout corpus · LoopMTP latent-MTP for LoopThink ·
Routing-Entropy self-verifier + RE-reg SFT · MoE verify-pass
bandwidth staircase · FwPKM sparse fast-weight memory (FluxLM retry
with anti-collapse addressing loss) · load-balance granularity audit ·
ToolSpec/parser-shaped tool-call drafts · TETRIS batch draft select ·
QD/MAP-Elites + moving-evaluator evolution.

**Round 2c** (Q73–Q80 + T13–T15): CLAM hypernetwork→LoRA
gradient-free consolidation (L1→L2 lane, bypasses CE-replay) ·
PAS/ISP massive-activation map on GDN hybrids (explains SSM PTQ
fragility; full-attn output gating + deeper placement levers) ·
RoCo routing-confidence process supervision + selective regen ·
Softpick sink-free softmax · KVSink fp16-sink check ·
expert-subset steering · LightRNN/CORAL/NITP vocab options ·
sleep-phase consolidation (SIESTA).

**Rounds 2d+2e** (Q81–Q105 + T16–T20): DCCD draft-then-project
structured decode (+24pts vs inline constraints) · Gram2Token
GPU-native grammar masks · compiler-error→decode-mask repair ·
HAX/CDSA joint-recall ceiling on SSMs + LSH+anchor fix · token-tax
budget frontier + intent-aware anti-gaming · Sparse Delta Memory ·
budget-aligned MCTS for self-play · MInference sparse prefill ·
length-aware reward shaping · FoX forget gate · MoH head-experts ·
cross-vocab drafting (OmniDraft/GRIFFIN — pending tokenizer check) ·
pivot-aware relaxed verify · step-level speculation · head-mask task
control · softmax-routing collapse/recovery (hedge anchor) · MossNet
SSM-MoE · LD-MoLE LoRA routing · MoD-via-attention · CCE/Liger fused
CE · RadixAttention audit · fused rejection sampling · min-p ·
GammaTune/AdaEDL draft controllers.
