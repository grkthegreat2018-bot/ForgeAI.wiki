# Quantization Attempts — History & Verdicts

Full attempt history. For the *current* feature surface see
[[Quantization]]. Back to [Tried Inventory](../Tried-Inventory).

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
| HR+AWQ | rotation helps GPTQ, **hurts** AWQ | ↩️ |
| GPTQFP4 | calib-starved | ❌ |
| OptimalGridFP4 | weight-MSE ≠ output quality | 📦 |
| NF4+QLoRA, GRINQH 2.5-bit, MixLLM, HyQuant, ACBQ (R32) | shipped as options; GRINQH ~75% err @2-bit | ✅/💤 |

## Hard rules established

1. **Ternary and below need QAT** — post-hoc always collapses.
2. **Never apply attention-optimized PTQ to SSM blocks** — BitNet-PTQ on
   Mamba produced PPL ~13M.
3. **Weight-space compression floor ~1.3×** — bf16 byte entropy 6.29/8,
   near-full-rank weights defeat SVD/INR/VQ/Fourier approaches.
4. **Rotation helps GPTQ-family, hurts AWQ** — don't blindly compose.
5. **Calibration-set size matters** — GPTQFP4 died from too few calib
   texts; AWQFP4 uses 20.
