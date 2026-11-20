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
| 13 | ESP mean-embed mask-token drafting (spark + granite) | top1 agree 0.028/0.056 vs zero-embed 0.167, == randn control — predicts nothing (2026-11 T7/Q2) |
| 14 | LoopThink retrofit on frozen trunk (equal-FLOPs) | spark gated best -0.5% CE vs extctx -19..-36% at same FLOPs; granite gated ±0.4% noise — context spend wins 20-70x (2026-11 T21/Q106) |
| 15 | Draft-from-early-loop iterations | iter-0→final top1 agree 0.33 (spark) / 0.08-0.17 (granite); states undifferentiated CKA→1.0 (2026-11 T8/Q5) |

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

**Round 3 mega-pass** (Q106-Q260, ~155 items + T21-T27 � six-lane subagent
sweep; full detail in .devin/scratchpad_research_lacuna_r2.md):

*Loop/routing/anchors* (Q106-Q109): two-test loop audit (equal-params +
equal-FLOPs � the LoopThink go/no-go gate; budget-forcing as free baseline)
� softmax-routing collapse/recovery log-odds diagnostics (hedge T22) �
hybrid-position mechanics: SWA window-growth curriculum + SWLA + NoPE
allocation for spark_next � short-window-memorization tension.

*Agent/tool/context/gov* (Q110-Q134): GiGPO step-advantage � ARPO entropy
branching � OTC tool-productivity reward � tool-necessity probe � HiTEC-KTO
error negatives � Memory-R1 CRUD ops � surgical tool_result clearing �
TRACE truncation audit � canary tasks � task-pool hackability audit �
selector-over-review � error-gated review � agent distillation � HardGen
failure-API graphs � failure-injection repair � ACM offload tools � MEM1
constant-memory � SYNAPSE graph memory � Nemori surprise-trigger �
ToolExpander demo-rescue � AgentPRM step scorer � ACE playbook �
deception-probe monitor � Turn-PPO fallback.

*Data/curriculum/eval* (Q135-Q159): real-data anchor + ~30% synthetic cap
� ADO online domain reweight � anneal-phase upsampling + annealing-ablation
assay � BFD doc packing � paraphrase injection for hybrid recall � FreshPER
� SuRe surprise replay + fast/slow LoRA � Min-K% circularity probe �
eval-coupling audit (private slice MANDATORY) � salient-span quotas �
retrieval-seeded synthesis � Vendi telemetry � quality-as-logits �
SFT-memorizes/RL-generalizes split � excess-loss selection � DataInf/SIFT
� mid-band ppl prune � mixture surrogate � length curriculum + ProLong �
repo-level packing � BTX lanes � overtraining budget � curriculum warmup
(+hybrid anti-curriculum caveat) � SuperBPE.

*V15 arch zoo* (Q160-Q182): SDPA sigmoid out-gate � Peri-LN �
depth-for-width swap (28L off-Pareto check) � partial-RoPE/NoPE/theta
policy � zc-RMSNorm+QK-norm-pre-RoPE � token healing � DIFF attention �
SSMax � sigmoid+bias MoE router � ultra-fine experts+shared � Mamba-3 �
EDA-GDN � SambaY/YOCO topology � PostNAS placement search � Falcon-H1
parallel heads � twin embedding � post-GQA watch � second-string mixers
� Titans/MIRAS watch � SwiMGLU � byte-latent (negative-lean) � CopySpan
placement anchor.

*Self-play/verify/eval* (Q183-Q210): PVG sneaky-prover rounds �
monitor-not-penalize � stego-collusion audit � inoculation prompting �
isomorphic re-grading (randomized inputs) � tamper-guard � mutation-score
test-strength � RLCR calibrated confidence � coverage-constrained
abstention � SWE-smith bug-injection task supply � CodeI/O inverse tasks �
spurious-reward null arm � GenRM mutant-critic � judge-health battery �
R-Zero challenger coevolution � fictitious snapshot pool � PAIRED regret �
Rainbow-Teaming exploit archive � behavior-cluster vote � debate channel �
IRT psychometrics � gold-vs-proxy gap instrumentation � canary-GUID +
permutation leak test � hidden mirror eval � InsTag coverage � RLPR �
self-proving certificates � setter-solver baseline.

*Kernels/serving SM120+WDDM* (Q211-Q235): multi-step decode graphs �
L2 eviction hints (11MB SWA-KV fits 48MB L2) � deterministic split-K fixup
� fused in-graph sampler (counter-seeded RNG) � fused micro-op bundle �
zero-copy token handoff � offload duplex scheduling =16MB chunks �
E-core pinning � WDDM/TDR checklist � conditional-WHILE resident decode
(the end-state � NVIDIA 2.5x e2e prior art) � PDL edges � lop3 int4
dequant � fp8 lm_head+rescore � SageAttention2-int8 � breakable-cudagraph �
router-lookahead expert prefetch � ShadowKV-lite � FlexDecoding fallback �
green-context carve � TMA unicast � hd256 design pack � compile matrix �
per-M dispatch table � grouped MoE GEMV.

*Long-ctx/retrieval/positional* (Q236-Q260): amnesia disentangle probe
(RoPE-OOD>2048 vs dilution vs state-saturation) � SWA-edge/pack-boundary
recall map � MQAR+MAD � Repeat-After-Me � NoLiMa � GraphWalks � LongPPL
metric � OOLONG aggregation � cross-doc contamination measure � YaRN sweep
on 7 full layers (Qwen3-Next recipe at identical dims) � Ms-PoE+channel
scale � U-curve calibration � state-collapse telemetry � PackMamba
boundary fix (pos-reset does NOT clear conv/SSM state) � delta/decay
calibration � retrieval-over-offloaded-KV � InfLLM on SWA lanes �
non-prefix KV stitching � kNN-LM on verified rollouts � ProLong recipe �
SelfExtend/DCA fallback � GatedDeltaProduct (fla-org ships it) � MemAgent
RL chunked-reader � Beacon/Landmark compressed-KV � OlmPool audit.

### New dead-ends (round 3 confirmations)

- **Logit softcap**: sdpa/flash kernels silently ignore it; Gemma3
  dropped it for QK-norm. Dead mechanism; goal met by zc-QK-norm.
- **DyT (dynamic tanh)**: harmful in data-rich regimes at all tested
  scales (two 2026 studies); fails outlier-driven rescaling.
- **Expert-choice routing (text MoE)**: causal leakage needs
  inference-time aux router; OLMoE no gain. Sigmoid+bias instead.
- **TMA multicast on sm120**: PTX-accepted, SW-emulated 2000-8000x
  slower. Unicast only.
- **cudaMallocManaged on WDDM**: concurrentManagedAccess=0 ? bulk
  migration ~10GB/s, no demand paging. Explicit pinned only.
- **Write-combined pinned memory**: zero benefit Blackwell (measured).
- **Native stochastic rounding**: cvt.rs is sm100a-only � absent on 5070.
- **bf16 CUDA-core accumulation**: no rate advantage � fp32 acc everywhere.
- **Deception/quality probes as REWARD term**: induces obfuscated
  policies (Obfuscation Atlas). Monitor-only or joint KL+penalty.
- **Homogeneous multi-agent debate at =8B**: loses to isolated
  self-correction at 2-3x tokens.
- **Second-model output REVIEW**: anchors to generator, loses to
  stronger-model-alone ~90% of pairs; selector/JEV only.
- **LLMLingua-2/ICAE hard compression for agent contexts**: drops tool
  details. Use surgical tool_result clearing + offload + playbook.
- **Naive prioritized replay (PER)**: actively hurts LLMs (staleness);
  FreshPER age-decay or none.
- **Concat+truncate packing**: teaches undefined-name hallucination;
  BFD whole-doc bin-packing is the published fix (position-reset alone
  does NOT clear conv1d/SSM state � PackMamba boundary rules required).
- **Retrofit fixed-depth loops at =4B**: unlooped twins win (No-Free-Loop);
  gated/adaptive loops exempt but must pass the two-test audit.
- **>25% global-attention fraction in hybrids**: hurts loss (Falcon-H1);
  MiniMax-M2: ALL hybrid variants failed agentic multi-hop at 200B �
  V15 evals MUST include multi-hop, benchmark parity hides it.
