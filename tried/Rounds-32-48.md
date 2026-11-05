# R&D Rounds R32–R48

Round-by-round map for the quantization / KV / stability / adapters era.
Back to [Tried Inventory](../Tried-Inventory).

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
| R45 | Novel quant II: **SchurAB-FP4** (PPL 43.75 @203.8MB — R44 quality at 2.27× less mem), LloydMaxRotatedKV (4.9× @2-bit) | ✅; ❌ WaveletLift/SVDLiftBinary (PPL 251K–778K, needs QAT), ❌ ReQuant |
| R46 | FP4 variants: **AWQFP4** (PPL 35.25, 70% gap cut) | ✅; ↩️ HR+AWQ hurts (rotation helps GPTQ, hurts AWQ), ❌ GPTQFP4 calib-starved, 📦 OptimalGridFP4 (weight-MSE ≠ output quality) |
| R47 | AWQFP4→engine: `_CachedDequantMixin` 10→47 tok/s (1.64× vs FP16); **PPL 31.625 = FP16 parity**, 79.5% mem saved | ✅ **production-recommended PTQ path** |
| R48 | Sub-2-bit: NanoQuant (r128 99% save, KL-calib→PPL 5845 best-but-150×-off), BTC-LLM (8M–45M), TernaryPTQ (284K) | ❌ **sub-2-bit PTQ dead end without QAT**; AWQFP4 stays champion |

Round source files live in `docs/rd_round_32.md` … `docs/rd_round_49_plan.md`.
Earlier rounds (1–31) and 42–43 were lost to CHANGELOG rotation — see
the [index caveat](../Tried-Inventory).
