# Tried Inventory — Experiments & Angles

Every experiment, technique, and angle the project has already explored,
with verdicts. **Check this page before proposing a technique** — many
are recorded dead ends with measured reasons.

**Legend**: ✅ shipped · 💤 dormant (built, not in live path) ·
❌ dead-end (measured, don't retry blindly) · ↩️ reverted ·
📦 shelved (worked or partial, parked with revisit conditions) ·
📋 queued/unbuilt

> **Source-gap caveat**: `docs/CHANGELOG.md` was rotated — rounds 1–31
> and 42–43 survive only as scattered AGENTS.md references
> (`docs/INDEX.md` still claims they're in CHANGELOG — stale).
> R49+ lives mostly in `.devin/scratchpad.md`.

---

## 1. R&D rounds map (R32–R70)

| Round | Theme | Result |
|---|---|---|
| R32 | Quant: NF4+QLoRA, GRINQH (2.5-bit), MixLLM, HyQuant, ForgeQuant v1, ACBQ | ✅ all shipped as options; GRINQH marginal (~75% err @2-bit); ForgeQuant later demoted "RTN-class" |
| R33 | KV: EvoSparse, Capture, vToken, Vegas, HiSparse, AutoContext, SnapKV/S4R/CPU-offload | ✅ shipped (most dormant in live decode) |
| R34 | Stability: PoP hallucination probe (75.5% AUROC), SyncThink (+8.1 GPQA), TriLens, SPOC/MIRROR, SIREN | ✅ shipped |
| R35 | I/O: VirtualTensor pool, AVMP pools, ProgressiveLoader GGUF | ✅ shipped |
| R36 | GUI ease-of-use round | ✅ shipped |
| R37 | V12 keys: Mamba-3, Kronecker embed, PIT, OutRo, ForgeHybrid (novel) | ✅ all keys shipped lossless |
| R38 | Adapters: DLoRA, DoRA, PiSSA, AdaLoRA, rsLoRA, **ForgeAdapter** (entropy-routed, novel) | ✅ 69 tests shipped |
| R39 | Compat: Qwen3/Gemma3/Llama4 adapters, SparseSpec, XGrammar, FFS/beam/MCTS, LASER+METRO routing, cascade | ✅ 96 tests |
| R40 | Research sweep — picked GDN2→R60, Quamba2, ReplaySSM | verdicts: ❌ KAN-FFN (1.36–100× slower), ❌ BitNet-PTQ-on-Mamba (PPL ~13M — **never apply attention-optimized PTQ to SSM blocks**), 📦 Soft MoE / ToMe |
| R41 | Latent-prediction plan; from-scratch reality check | verdict: ❌ 0.5B from-scratch deprioritized → warm-start instead |
| R44 | Novel quant I: **AB-FP4** (PPL 9.19 beat NVFP4 10.25), **SR-INT4** (best recon 0.080) | ✅ wins; ❌ HadamardLift (STE won't converge, 0.54–0.72), ❌ TernaryLift (0.44) |
| R45 | Novel quant II: **SchurAB-FP4** (PPL 43.75 @203.8MB — R44 quality at 2.27× less mem), LloydMaxRotatedKV (4.9×@2-bit) | ✅; ❌ WaveletLift/SVDLiftBinary (PPL 251K–778K, needs QAT), ❌ ReQuant |
| R46 | FP4 variants: **AWQFP4** (PPL 35.25, 70% gap cut) | ✅; ↩️ HR+AWQ hurts (rotation helps GPTQ, hurts AWQ), ❌ GPTQFP4 calib-starved, 📦 OptimalGridFP4 (weight-MSE≠output quality) |
| R47 | AWQFP4→engine: `_CachedDequantMixin` 10→47 tok/s (1.64× vs FP16); **PPL 31.625 = FP16 parity**, 79.5% mem saved | ✅ **production-recommended PTQ path** |
| R48 | Sub-2-bit: NanoQuant (r128 99% save, KL-calib→PPL 5845 best-but-150×-off), BTC-LLM (8M–45M), TernaryPTQ (284K) | ❌ **sub-2-bit PTQ dead end without QAT**; AWQFP4 stays champion |
| R49 | Frontier arch: sigmoid MoE gate, Dion2 rank_fraction, QK-Clip, CISPO+ETR, **Uno decode**, **KDA key** | ✅ shipped; 📋 MoVA key, DSA indexer, zc-RMSNorm flags |
| R50 | DRY n-gram penalty, DoLa self-contrastive, ProcessRewardHead | ✅ shipped |
| R52 | FluxLM knn bank + Triton kernels (~692 tok/s), snapshots, `--training-mode flux` | ✅ shipped |
| R53 | flux_goals source-grounded goal layer | ✅ |
| R60 a–f | **GDN2 side-paths** (V13 preset), `compact_past_kv` live bridge (R60-4), specbound early-exit (R60-5), bulk-ingest speedups, R60e fuzzy-channel hedge arbitration (seen_qa 0.28→0.84, held_qa still ~0) | ✅ |
| R61 | `scrape_feed` continuous ingest | ✅ |
| R64 | basin-proposer campaign: min_k_filter +84.6%, sample_pipeline +71.5%, dequantize_4bit ~+29%, prefix_hash +6.1% | ✅ verified promos; timing-luck false wins flagged |
| R65 | Rocinante-X-12B GGUF port | 📦 **shelved** — parity fail corr −0.16/−0.77 vs llama.cpp; infra reusable (GGUFTekkenTokenizer, converter, SuffixMemory, FluxKVCache) |
| R66 | **Static-KV decode graphs — flagship win**: bucketed BCG **1258 tok/s** (2.1× vs compiled, bit-identical); batched B=4 3.9×; MAX_PATH root-caused | ✅ |
| R66q | ForgeQuant rotation (rel-err 2.3×↓) + fused batched GEMM (3.96× @M=8) | ✅ |
| R68 | `gen_live` incremental consolidate_gen | ✅ 158 tests green |
| R69 | knn extractive recall lift (two-stage + votes + merged decode) | ✅ seen_qa 0.86–0.96; held_qa ~5% (corpus-bound) |
| R70 | knn fingerprint fix: seen 0.15→0.80; held still 0 (retrieval/extraction failure identified) | partial |

---

## 2. EXP-1 surfaces (Qwen2.5-0.5B test bed, `forge/exp/`)

| Experiment | Mechanism | Result | Verdict |
|---|---|---|---|
| Quant matrix (`exp_matrix`) | all decode×KV×quant modes @0.5B | nvfp4 62.4 → w8a8 22.6 tok/s vs bf16 68–81; kernel-launch bound | ❌ for speed at 0.5B — quant only for memory |
| `exp_trainless` | Titan+NGram fast-weights on frozen model | verbatim +0.40–0.49 NLL gain; held-out +0.014–0.018 | ✅ verbatim real; held-out marginal |
| `exp_loop` | recurrent-depth LoopGates | untrained: 2.99→5.82 NLL @8it; gate-trained 3.035 vs 3.118 | ❌ untrained looping — needs training |
| `exp_ncm` | CfC neural-circuit side-paths | trains to 0.004, eval +4.39 NLL catastrophic overfit | ❌ at 6-doc scale |
| `exp_diffdraft` | diffusion vs Medusa draft heads | diffusion accept 3–8%, medusa 15–28%; both <1 tok/fwd | ❌ net-negative on frozen small model |
| `exp_dynscale` | HeadGate EMA + EarlyExit + DiagTemp | ~15% head slack exists; Python gating 57–72 vs 86 tok/s | ❌ Python-level gating overhead > savings; DiagTemp rescues +0.139 NLL (shipped as knob) |
| `exp_abshead` | LatentThoughtHead predicts h_{t+4} | cos 0.668 vs 0.616 persistence (real signal); inject −0.0004 wash | ❌ frozen lm_head can't exploit |
| `exp_ndp` | split online-softmax attention (host far-KV partials) | exact to bf16; wins only T_far=4k, loses at 16k | 📦 revisit: retrieve-subset + NDP only |
| `exp_decision` | CONTINUE/THINK/STOP/VERIFY head | acc 0.54, ~14% overhead | ❌/💤 marginal |
| `exp_prevtok` | tied-embed PrevTokenHead + rerank decoder | prev_top1 0.531; **rerank dNLL −3.26 @~1.016 fwd/tok** — near-free self-correction; **prev-token info lives in EARLY layers** | ✅ best EXP-1 finding |
| `exp_cxl` | tiered KV (GPU hot + pinned CPU) | flat 12.6MB @8K (8× saving), bit-exact, −52% speed | ✅ capacity feature, not speed |
| `batched+snapkv` | combo anomaly | 21.6 tok/s vs ~80 | ❓ unresolved anomaly |

Cross-cutting EXP-1 lessons: zero-init-gate grafts verified lossless
everywhere; fp32-aux dtype traps on bf16 models; ~6-doc aux training
overfits; NGramMemory dense rows OOM at 151936 vocab.

## 3. FluxLM channels (`forge/model/flux/` — ~25 families)

✅ **Live/wins**: order cells (3..64, sweep-proven, −69% NLL vs old set;
orders 1–2 = noise), deep/episodic + cert_orders archives, knn bank
(R69/R70 iterations), topic/sem/csem Hebbian, gcell/gsyn/gsyn_deep
(TTT-MLP), **dnet** (iterated delta-rule, provably >linear ceiling),
r_live rows, domain lanes (EXP-6 fix: pool_dom 6.79 < docs-only 6.82),
FluxBank cold tier, teacher channel (`teacher_w0=0.6` floor fixes 15M
collapse; hybrid 4.55 vs Qwen 4.30), gen_live/gen_recall, distill head,
AdaHedge + hedge_share/discount/cond_hedge/sleeping_experts/calib,
bloom_admit, write_gate/surprise_gate, cuda_primary tables.

| Channel | Result | Verdict |
|---|---|---|
| **rev** (EXP-2 reverse bigram) | rev alone 2.70 vs plain o1 2.50; fights generative direction → cliché decode; sidecar rerank hurts (0.456→0.429) | ❌-leaning, default-off; revisit: prev-k-gram reverse ctx |
| **gv** (EXP-3 1-edit class generalizer) | synth +0.0015, text **+0.015 worse**, ~20× slower eval | ❌-leaning, default-off; revisit: semantic variant classes |
| FluxLM-as-LM (EXP-4 BPE) | 6.692 vs Qwen 4.298 — every aux channel dilutes at 190K tokens | ❌ honest loss → repositioned as memory layer (A6) |
| flux-vs-RAG QA | flux 0.0 vs TF-IDF 1.0 @500 docs; entity-binding broken | ❌ for QA; retrieval/extraction is the gap |
| flux spec decode | bit-exact verified; spec=4 98 vs spec=0 **398 tok/s** — host draft costs > saved passes | 📦 shelved; revisit if decode >10ms/tok or device-side draft |
| Hedge mixture collapse @corpus | h0 0.972/o3 0.982 → recitation of most-recent doc | ❓ open problem, diagnosed |
| knn-QA entity confusion | fact-TYPE-correct, wrong entity (BPE pieces) | partially fixed R70 |

## 4. Quantization attempts

| Method | Result | Verdict |
|---|---|---|
| AWQFP4 (+`_CachedDequantMixin`, 20-text calib) | PPL 31.625 = FP16 parity; 47 tok/s > FP16; 79.5% saved | ✅ **champion PTQ** |
| SchurAB-FP4 | R44-quality at 2.27× less memory | ✅ |
| AB-FP4 / SR-INT4 | beat NVFP4; best recon | ✅ |
| ForgeQuant (+rotation +fused GEMM +ForgeQ-R) | shipped; fused 3.96× @M=8; rotation 2.3× err↓; ForgeQ-R r16 = ~1% (int4 error near-white) | ✅ but demoted RTN-class (~4.9 bpw not 3.6); not SOTA-publishable |
| LloydMaxRotatedKV / RotorQuant | 4.9× @2-bit calibration-free | ✅ KV path |
| NanoQuant r128 | 99% saved, PPL 5845 after KL-calib | ❌ still 150–270× off FP16 |
| BTC-LLM / TernaryPTQ | PPL 8M–45M / 284K | ❌ sub-2-bit PTQ dead end |
| HadamardLift / TernaryLift / WaveletLift / SVDLiftBinary | STE no-converge / needs QAT | ❌ |
| Post-hoc ternarization | fails; ternary must be train-aware (BitCPM/QAT) | ❌ hard rule |
| BitNet PTQ on Mamba | PPL ~13M catastrophic | ❌ **hard rule: never attention-PTQ on SSM** |
| "Lossless codec at int4 size" | int4 already ~1.04–1.08× entropy bound | ❌ dropped |
| Weight compression generally | byte-entropy 6.29/8 → ~1.3× lossless is ALL that exists; weights near-full-rank (SVD/INR/VQ/Fourier all fail) | ❌ established floor |
| int4-fused Triton GEMM (hand) | 42.1ms vs cached-bf16 cuBLAS 12.7ms | ❌ dead end → `_cache_w` + ForgeQuant kernel instead |
| Sub-BitNet (R26: TernPack/BinarySalient/TernLC) | TernPack 1.6 bits/w packing win | ✅ archived |

## 5. KV cache strategies — 31 registered, 4 live

**Live** (`compact_past_kv` seam): `beacon`, `anchor`, `metakv`, `flux` +
`standard` (the production cache).

**Bookkeeping/dormant** (`decode_live: False`): `paged`, `rotorquant`
(quarot-ckpt only), `hadamard_int4`, `compressed`, `streaming`, `snapkv`,
`snapkv_4bit`, `2bit`, `kvzip`, `filler`, `paged_eviction`, `xquant`,
`cpu_offload`, `disk_offload`, `s4r` (fallback baseline), `hqe_kv`,
`spectral`, `residual_stream`, `hyquant`, `hisparse`, `evo_sparse`,
`vegas`, `capture`, `vtoken`, `auto_context`, `matryoshka`.

## 6. Decoding / speculative attempts

| Path | Result | Verdict |
|---|---|---|
| Bucketed static-KV graphs (R66) | 1258 tok/s, bit-identical | ✅ flagship |
| suffix_draft (SuffixMemory-as-drafter) | 1.86× repetitive code, bit-identical; tau=0.3 required | ✅ LFM3; ❌ on Spark (+inf clamp, 21.8 vs 62–76 tok/s) |
| specbound early-exit self-spec | **8× slower AND diverged on conv/attn hybrid (LFM3)** | ❌ rejected — do not enable on LFM3 |
| E2 early-exit probe (MLA-MoE) | top-1 per layer crystallizes only in last ~3 layers | ❌ dead end |
| E3 ngram-lookahead | 1.38 tok/fwd | 💤 marginal |
| E5 routed-MoE on dense_bypass | router entropy 0.000; mean-of-4 IS intended semantics | ❌ confirmed; only exit = distill ensemble→1 expert |
| `CudaGraphRunner` (`acceleration="cuda_graph"`) | captured decode passed no past_kv — non-functional | ❌ dead path removed → BCG |
| BCG original `capture_decode` | TypeError inside graph poisons stream; context-free capture = silently wrong | fixed: decode_step required |
| torch.compile reduce-overhead + functional past_kv | cudagraph tree "overwritten" corruption | fixed: `triton.cudagraphs:False` |
| Post-capture flag flips | graphs bake kernels at capture | ❌ |
| `expandable_segments` | warns + no-ops on this Windows torch | ❌ env dead end |
| eval workers=16 | python311.dll 0xc0000005 (paging exhaustion) | capped at 4 |
| Zero-shot Dory loops on LFM3 | PPL 5.21→8.46@K2→45.7@K4 | ❌ without loop-aware FT |
| Medusa/dspark/eagle3/mtp_selfspec/uno/dola/batched/ngram_spec/self_spec_sparse | wired strategies; mtp_selfspec dormant on V2 (no MTP heads in keystack) | ✅/💤 |

## 7. Engine `use_*` feature flags (45 registry + 13 inline)

All built and wired at activation; production-consume varies
(audit: attach ≠ in token path for `_adaptive_spec`, `_suffix_spec`,
`_faser`, `_lookahead_gate`, `_hotprefix`, `_pod_attention` — real spec
speed must come via `decoding=`). Sunset policy: beat incumbent ≤3
rounds or the flag dies.

Attention: `use_wavelength_pruning` `use_pod_attention` `use_cosa`
`use_seq_split` `use_compact_attn` `use_fa4` `use_aoh` `use_mosa`
`use_faser` · KV: `use_kara_kv` `use_moment_kv` `use_kvpop` `use_conf_kv`
`use_matryoshka_kv` `use_replay_ssm` `use_progressive_kv` `use_avmp` ·
Prefix: `use_prefix_cache` `use_chunked_prefix_cache` `use_cache_blend`
`use_learned_prefix_cache` `use_hotprefix` `use_unified_radix` ·
Compile/graphs: `use_compile` `use_triton_conv` `use_block_fusion`
`use_compile_autotune` `use_breakable_cuda_graph` `use_foundry` ·
Spec: `use_adaptive_spec` `use_suffix_spec` `use_peagle`
`use_lookahead_gate` · Sched: `use_triroute` `use_corun` `use_fastserve`
`use_libra` `use_kairos` · Position: `use_jet_long` `use_rope_id`
`use_lerope` `use_lampe` · MoE: `use_elbow_moe` `use_alloc_moe`
`use_lda_moe` · Quant: `use_adamx` `use_sharq` `use_mosaic_quant`
`use_quamba2` · Misc: `use_v0_warm` `use_virtual_tensor`
`use_progressive_load` `use_chunked_prefill` `use_hybrid_prefill` ·
Non-`use_*`: `mrl_keep_ratio`, `kv_bits`/`kv_v_bits`,
`enable_suffix_memory`, `warmup`.

Deleted: `use_spec_attn` (A2), `use_flex_decoding` flag no-op (real one
is `acceleration="flex_decoding"`), `airllm_streamer.py` old path.

## 8. Training / adapters / optimizers

- **Adapters**: LoRA + BitNet-LoRA + DLoRA + DoRA + PiSSA + AdaLoRA +
  rsLoRA + **ForgeAdapter** (novel entropy-routed fusion) — all shipped;
  **LoRA r=32 for proposer capability = dead end** (3 adapters ~4% valid
  — capability needs full-FT or distill).
- **Optimizers**: muon_sf family (V3 baseline), CPUAdamW/hybrid_offload
  (V4), bitsandbytes 8/4-bit, fp8_training, R20 nvme_muon_4bit,
  TernaryOptimizer, grad_compression=int4 (promoted).
- **RL**: GRPO (+MC/SC/OM variants, ACR monitoring), DPO, KTO,
  RLVR, CISPO+ETR; recommendations on file: DAPO deltas,
  ORPO/KTO fit 12 GB better than DPO (frozen ref ~6 GB).
- **Fixes worth not regressing**: RSI fake chat-format (nonexistent
  tokens trained), reasoning-comments-in-data lesson, 51%-poisoned v1
  teacher rows (`qwen_distill` deleted), inert-adapter placebo
  (`blocks.N.attn.*` key convention), distill corpus plateau broken only
  by **LLM-goal diversity** (26→137 targets → 34.3% valid).

## 9. Model ports

| Port | Parity | Verdict |
|---|---|---|
| Jamba-Reasoning-3B → V2 | lossless | ✅ production base |
| Qwen2.5-Coder-3B → MLA+MoE | argmax-100% | ✅ (+`_fq`, `_honed` variants) |
| LFM3-1.7B → lfm3_1p7b_cc | max\|Δlogit\|=3.6e-5 | ✅ proposer; d1 grafts bit-exact +73.9M |
| Spark-X2.6-1.7B | 2.1e-5 (needed slice-RoPE+GeGLU+keymap) | ✅ |
| Rocinante-X-12B GGUF | corr −0.16/−0.77 vs llama.cpp | 📦 shelved; resume = layerwise hidden bisect |
| Gemma-4-12B distill | transformers 4.57 can't load gemma4 (needs 5.20) | 📋 on hold |

## 10. Evolution promotions — kept vs reverted

**Kept** (validated): MTP n_heads=4/w=0.495 · PEAGLE n_draft=7 ·
BatchQueue 52ms/15 · SFT accum=5+int4 grads · AirMoE lfu+4096 ·
CREATIVE_SAMPLING (1.98/0.989/69) · W8A8 α=0.999 · PagedEvictKV 64/LRU ·
aux_loss=1e-8 · CheckpointRecompute block=512 · FocalLoss γ=4.93.

**Reverted** (synthetic-metric artifacts — scoring patched after each):
MoE top_k=1 (trivial) · RoPE θ=10M (angle diversity ≠ quality) ·
warmup=0 (AUC ≠ stability) · label-smoothing 0.29 · timing-luck wins
(quantize_4bit −55%, top_p_probs −11% — median-not-mean fix).

## 11. External-technique postmortems (failure catalog)

Learned-from-others dead ends, and what was salvaged:

- **Unverified online writes** (Tay, BlenderBot 3) → admission-gated
  writes = our L1 surprise-gate.
- **TTT layers**: deep-MLP inner loop IO-bound; linear TTT ≈ GDN2
  already; ParaTTT 32× noted for future.
- **RWKV bounded recall** → justifies exact-store backup (NGramMemory).
- **Imitation learning** (ICLR'24 paper, Alpaca-clones): mimics style not
  factuality → argument for verified teacher_logp pipeline.
- **Sky-T1 warning**: small models loop on long-CoT → never-loops
  `loop_detect` prerequisite.
- **ROME/MEMIT + RippleEdits**: edits break related facts; in-context
  baseline beat every editing method → facts live in context/state,
  editing only for defect repair.
- **Hyena→pure-SSM lesson**: hybrids (conv/SSM + real attention) win —
  already our stack.
- **KAN**: dead. **MoE upcycling**: strictly worse at single-GPU scale —
  MoE must be native. **Prefix/prompt-tuning, hypernetworks**: lost to
  LoRA family. **PETALS**: latency killed it. **Galactica/OPT-175B/
  Falcon/BLOOM/BabyLM**: grounding, instability, curation>scale,
  cramming teaches grammar not knowledge → bootstrap via distill/port
  never from-scratch.
- **Diffusion LMs**: declared dead, revived (Mercury ~1000tps, LLaDA) —
  watch as speed wildcard.

## 12. "Do not retry" shortlist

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

## 13. Open / revisit conditions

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
