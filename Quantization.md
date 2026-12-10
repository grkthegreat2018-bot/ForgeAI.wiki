# Quantization

Two homes: `forge/quant/` (adaptive + ForgeQuant) and
`forge/keys/quantization/` (checkpoint-conversion keys). Quantization is
a first-class citizen on the 12 GB card — not a fallback.

## Weight quantization (`activate(quantize=…)`)

| Mode | Type | Compression | Status |
|---|---|---|---|
| `int4` | per-group symmetric weight-only | ~3.8× | working (torchao; packed tensors can't BCG-capture) |
| `int8` | per-channel weight-only | ~2× | working |
| `fp8` | `torch._scaled_mm` native (Blackwell) | ~2× | working |
| `w8a8` | fp8 + α=0.999 | ~2× | working |
| `nvfp4` | NVFP4 | — | working |
| BitNet b1.58 | 1.58-bit ternary | ~8× | working (`keys/quantization/bitnet_b158_key.py`; `convert_model_to_int8`, `_Int8TrainableFn` GPU↔CPU master) |
| IRI-FP4 | packed FP4 + iterative residual | ~4.4× (9 bits/w effective) | `IRIFP4Key`, `IRIFP4Linear`, lossless×2 |
| ForgeQuant | int4 packed dir `_fq` + fused Triton GEMM | ~3.8× + fast decode | `prequant_forge_quant.py` bakes dir CPU-only |
| SpinQuant | Hadamard rotation | — | key only |
| WANDA | pruning | — | not implemented |

## NVFP4 on sm_120 — measured caveat (2026-12 research digest F)

RTX 5090 measurements: even on the native cutlass FP4 path, NVFP4 is
**slower than AWQ int4 at every batch size** (100 vs 150 tok/s b1,
801 vs 1188 b8, 3321 vs 3937 b32) and slightly worse quality (GSM8K
86.6 vs 88.4). FP8 sits between. W4A16/AWQ remains the de-facto
consumer-Blackwell standard until FP4 kernels mature. Additional trap:
on vLLM 0.24 ModelOpt NVFP4 can silently fall back to Marlin
weight-only — same format name, different machine; always log kernel
selection before trusting NVFP4 numbers. CHALICE (arXiv:2612.04850)
hardware-legal FP4 PTQ is the quality-side candidate to revisit.
## ForgeQuant (`forge/quant/forge_quant.py`, `scripts/prequant_forge_quant.py`)

- Packed `*_fq` dirs: `dense_packed`/`sparse_packed` → `ForgeQuantLinear`
  shells swapped in at load (`_forgequant_prequant` marker keeps BCG on).
- **Fused batched Triton GEMM** (`_fq_int4_gemm_kernel`, M≤32 dispatch,
  `tl.dot` ieee): measured vs dequant+cuBLAS on RTX 5070 —
  M=8 **3.96×**, M=32 2.86×, M=1 GEMV 1.70×.
- `--rotate` / `use_rotation` — QuaRot-style Hadamard per-group outlier
  spreading (~2.3× lower fwd error on outlier-heavy weights, neutral on
  Gaussian; `forge_convert.json {"fq_rotation": true}`).
- **ForgeQ-R residual** (`--residual-rank N`): fp16 low-rank correction
  `res_a[O,r] @ res_b[r,I]` on each packed matrix (LoftQ-style
  alternation), applied AFTER quant output + LoRA in
  `ForgeQuantLinear.forward`; `merge_lora()` refits. Loss-REDUCED not
  lossless (r16 ≈ 4–6% size). Verdict: int4 error near-white, r16 ≈ 1%
  Frobenius gain — skip bigger ranks.
- NF4 merged saves need offline `weight_packed`→`.weight` dequant
  (one-liner in scratchpad 2026-10-27).

## KV-cache quantization

| Scheme | Bits | Status |
|---|---|---|
| RotorQuant KV (`kv_cache="rotorquant"`) | 3–4 | working — Givens rot + Lloyd-Max; **only auto-assigned when `quarot` keystack exists** (A19 honesty) |
| `hadamard_int4` | 4 | registered |
| `kv_bits=4/8` | 4/8 | generic KV quant |
| `compressed` | var | H2O + KVQuant |
| QuaRot KV (`use_quarot`-family) | — | Hadamard rotation for KV quant (innovation slot) |

## Adaptive / activation quant (`forge/quant/adaptive_quant.py`)

`use_adamx` — AdaMX adaptive microscaling (removes 83% MXFP4 loss);
`use_sharq` — sparse-dense FP4 activation quant (2.2–2.4×);
`use_mosaic_quant` — MosaicQuant inlier/outlier disaggregation 4-bit.

## Pre-quantized loading

- BitNet int8 path (`_bitnet_prequant` metadata) — direct int8 load,
  ~6 GB vs ~17 GB peak RAM.
- Pipelined loader 0-dim fix: scalar `qscale` tensors crash
  `view(uint8)` — `reshape(-1)` first (load fell back 4.9 s → now 0.8 s).
- `fastsafetensors` broken on this Windows box (missing cudart/DirectStorage
  DLLs) — `load_safetensors_pipelined` is the fast path.
- INT8 sparse rows stay original-basis under `--rotate` so `in_f`
  recovery is unchanged.

## sft_train gotchas

- `--no-bitnet-everywhere` required for ported models (ternary default is
  lossy on foreign weights).
- `--tokenize-workers 0` on Windows.
- LoftQ/QA-LoRA init is queued: adapters absorbing quant error so
  int4+LoRA ≈ fp16+LoRA.

## R71: ECQ — entropy-constrained learned-codebook quantization

`forge/quant/ecq_codec.py` — a real codec (exact roundtrip decode), not an
estimate. Two modes:

- **Lossless bf16**: byte-plane split + order-0 range coder. Measured
  **10.73 bits/param** on spark weights vs the 10.67 entropy bound —
  ~99% efficient, ~1.49x guaranteed-lossless on any bf16 checkpoint.
- **ECQ (lossy)**: Lloyd-Max non-uniform codebook -> non-uniform index
  histogram -> entropy coding actually pays. **ECQ-16 = 3.84 b/param**
  vs grouped-int4 ~4.9 (22% smaller). Rate-matched: ECQ-32 24.7 dB SQNR
  @4.93 b/p > g32-int4 22.1 dB @4.9. Lambda dial reaches 2.57 b/p.

Why plain int4 can't be entropy-coded: min-max grouped codes are ~uniform
by construction (H=3.86/4 measured) — nothing to compress. The learned
codebook is the enabler.

Bench: `scripts/bench_ecq_codec.py` (real safetensors tensors).
Caveat: pure-Python range coder ~1-3M sym/s — offline packing only until
an ANS/rANS path lands.

## ForgeQuant int4 batched decode kernel (2026-12-08)

The batched (M>=2) int4 GEMM in `forge/engine/quant/forge_quant.py` was
rewritten for tensor-core execution:

- **Before**: dequantized to fp32, `tl.dot(input_precision="ieee")` — no
  tensor cores, ~253us/call GPU time at batch 4, and batching cost MORE
  per step instead of amortizing weight reads (flat ~40ms/step at all
  batch widths on LFM3).
- **After**: int4 weights dequantized to bf16 in registers, activations
  cast to bf16, tensor-core `tl.dot` with fp32 accumulation — bit-exact
  vs the fp32-ieee kernel for the production contract (int4 values are
  small integers exactly representable in bf16; activations are
  bf16-native). ~17us/call. Sparse INT8 outlier correction now applies
  in fp32 (was bf16 — numerically backwards) and its index tensors are
  cached instead of rebuilt per call.

End-to-end production `ForgeEngine.generate_batch` on LFM3-1.7B,
16-token lookahead decode (aggregate tok/s):

| batch | int4 before | int4 fixed | bf16 (quantize=None) |
|---|---|---|---|
| 4 | 97 | 784 | 565 |
| 8 | 194 | 1518 | 1114 |
| 16 | 382 | **2696** | 2088 |

int4 weight-only is the right design for batched decode (weight bytes
dominate memory traffic; int4 reads ~4x fewer bytes than bf16) — it
just needed a tensor-core kernel. bf16 batch-16 is already at its
memory roofline (~4GB weights/step / 550GB/s); int4's roofline is ~4x
higher.

Accuracy: kernel vs fp32 reference rel err ~1.6e-3 at M=2/M=16 —
strictly better than the pre-fix kernel (~1.9e-3), residual is
pre-existing and below the int4 noise floor.

Gotchas:
- `activate(quantize=None)` does NOT truly restore bf16 execution
  (module objects stay quantized); pass `quantize=None` at load time.
- Batch-width CUDA-graph capture costs ~76-98s per width (torch.compile
  warmup) — production batch serving should pre-capture widths.
