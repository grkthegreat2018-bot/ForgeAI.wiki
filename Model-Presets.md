# Model Presets

All presets live in `forge/config.py` (`ModelConfig` + preset functions).
Lineage is enforced: `validate_preset_lineage` runs at import and every
preset must declare its parent + document any `dropped_keys`.

## The ForgeLM chain (canonical lineage)

**Active models (2026-12-08):** granite (`parable_granite41_3b`), spark (`spark_x26_1p7b`), lfm3 (`lfm3_1p7b`, checkpoint `lfm3_1p7b_cc`), and Qwen2.5-0.5B (`qwen25_05b`) as the minimal working model for tests. ForgeLM V2 Jamba-3B is archived.

| Preset | Parent | What it adds | Lossless? |
|---|---|---|---|
| `forgelm_v2` | — | **ARCHIVED (2026-12-08)** — former default/sole base. Lossless port of AI21 Jamba-Reasoning-3B: 28 layers (26 Mamba-2 + 2 GQA), d_model=2560, 20Q/1KV heads, head_dim 128, vocab 65536 untied, SwiGLU 8192, RMSNorm, no RoPE, 256K ctx, ~3.2B params (~6.1 GB bf16) | ✔ (port verified) |
| `forgelm_v12_jamba` | v2 | R37 keys — Mamba-3, Kronecker embed, PIT, OutRo, ForgeHybrid — all zero/identity-init | ✔ |
| `forgelm_v13_gdn2` | v12 | R60: `use_gdn2` — Gated DeltaNet-2 side-paths on every block, gate=0 warm start; KDA-superset, mutually exclusive with KDA | ✔ |
| `forgelm_v14_rsi` | v13 | V14 RSI-loop coder — **intentionally non-lossless** new topology (see below) | ✘ (documented) |
| `forgelm_tiny` | — | 4-layer conv+attention test model, config-only | n/a |
| `gen_model_tiny` | — | tiny generator for evolution experiments | n/a |

**V14-RSI** (`docs/design/V14_RSI_DESIGN.md`): ~2.465B params (int4 ≈ 1.23 GB),
~1.26B active/step. 24 layers = 16 `DoubleGatedConv` + 4 `Mamba3` + 4 `GLA`
(d_c=256); MoE FFN (8 experts top-2 + shared, d_ff=768); GDN2 side-paths
(n_heads=4/head_dim=128) on all blocks; TitanMemory rank=128 on stride-6
subset [5,11,17,23]; MTP-4 adapter_heads (shared tied vocab head); CopySpan
edit head + Verifier head (`forge/model/edit_head.py`, driver
`forge/decoding/edit_decode.py`). New subset fields `gdn2_layers` /
`titan_layers` (None = all). Bench `scripts/bench_v14.py`, tests
`tests/unit/test_v14_rsi.py`.
> Code note: config.py has **16 conv + 4 mamba + 4 GLA** — the design doc's
> "15 conv + 5 mamba" is stale; code wins.

## HF-compatible ported models

| Preset | Source family | Highlights |
|---|---|---|
| `qwen25_coder_3b_mla_moe` | Qwen2.5-Coder-3B | GLA(d_c=512) + MoE-8x1376 dense_bypass, 36L d2048, vocab 151936, tied. Argmax-100% port. Variants: bf16 dir, `_fq` ForgeQuant-packed, `_honed` QLoRA-NF4 hone. `int4` = 59.7 tok/s (no BCG); `_fq` = ~41 tok/s graph-captured |
| `qwen25_05b` | Qwen2.5-0.5B | detection preset for experiment surface |
| `qwen3_4b` | Qwen3-4B-Instruct-2507 | first preset with explicit `head_dim` field; GQA 32Q/8KV, QK-norm, RoPE 5M, 256K ctx, tied embed |
| `llama31_8b` | Llama-3.1-8B (Hermes-3 tunes) | GQA 32Q/8KV, SwiGLU 14336, RoPE 500K + llama3 ×8 scaling, untied, ctx capped 32768; server renders plain ChatML for `llama*` |
| `llama32_3b` | Llama-3.2-3B (Hermes-3) | GQA 24Q/8KV hd128, SwiGLU 8192, RoPE ×32 scaling, **tied** embed/head, ~3× faster decode than 8B — ForgeChat fast card |
| `lfm3_1p7b` | LiquidAI LFM3-1.7B | tri-hybrid 24L (13 gated conv K=7 + 5 SWA W=256 θ=10K + 6 GQA θ=1M partial-RoPE-0.5); 16Q/4KV hd128, out-gate, QK-norm, pre-residual sandwich norms, tied, 128K vocab, ctx capped 16384. fp32 max\|Δlogit\| = 3.6e-5 vs HF. Default evolve-loop proposer (`lfm3_1p7b_cc` ckpt + `_fq` pack) |
| `lfm3_1p7b_d1` | lfm3_1p7b | zero-init grafts: GDN2 on conv layers {1,5,9,13,17,21}, ValueResidual, LearnedSink, AttnRes, CopySpan + Verifier heads — all dormant. Parity gate: max\|Δlogit\| = 0.0, +73.9M dormant params |
| `spark_x26_1p7b` | Spark-X2.6-1.7B | pure-attention hybrid 28L (SWA512 θ=10K ×3 : full ×1), GQA 8Q/2KV hd256, fused q_k_v split, out-gate, **GeGLU**, slice-mode partial RoPE 0.25/θ=5M, vocab 131072 tied. `_fq` pack: 1.42 GB, 62–76 tok/s w/ BCG. max\|Δlogit\| = 2.1e-5 |
| `parable_granite41_3b` | AnkitAI/Parable-Granite-4.1-3B-Claude-Fable-5 (granite-4.1-3b ft on Fable-5 agent traces) | 40L pure attention, GQA 40Q/8KV hd64, SwiGLU 8192, RoPE θ10M full rotary, tied embeds, vocab 100352. Granite multipliers (embeds×12, block×0.22, attn logits×1/64, head÷10) via `attn_scale`/`embedding_multiplier`/`residual_multiplier`/`logits_scaling`. Raw HF dir + `forge_convert.json`, no structural transform. Parity `scripts/test_parable_port.py`: fp16 argmax-100% |

### LFM3 d2 flags (strict-lossless, config-level, not a preset)

`share_rope` (dedup RoPE tables), `conv_kernel_size=11` + `_warm_start_conv`
(K7→11 zero-pad, bit-exact), `zero_centered_norm` (w→w−1 reparam),
`use_fused_gemm` (fused QKV+gate / gate-up GEMMs, wired end-to-end),
`swa_ring_kv` (SWA KV buffer ring, unbounded decode, still graph-capturable
via `pos_t % W`). Verified by `test_swa_ring_kv.py`, `test_share_rope.py`,
`test_fused_qkv_gate.py`, `test_conv_widen`, `test_zero_centered_norm`.

## Checkpoint locations

| Asset | Path |
|---|---|
| Production V2 | `research/checkpoints/ForgeLM_V2.safetensors` |
| V2 tokenizer | `research/checkpoints/forgelm_v2_tokenizer/` |
| LFM3 proposer | `research/checkpoints/lfm3_1p7b_cc` (+ `_fq`, `.distill60.safetensors`) |
| Qwen MLA-MoE | `research/checkpoints/qwen25_coder_3b_mla_moe{,_fq,_honed}` |
| Spark | `research/checkpoints/spark_x26_1p7b{,_fq}` |
| Parable-Granite | `research/checkpoints/parable_granite41_3b` |
| Spark SFT lineage | `.sft2.safetensors` (+`_fq`) — corrected recipe, unseen-eval 10/10 vs base 4/10; `.sft3.safetensors` (+`_fq` 1.59GB) — RFT round on verified self-samples, unseen-eval 10/10; `.sft4.safetensors` (+`_fq` 1.59GB, `.bestval.safetensors` 76MB adapter) — selfgen external tasks + ReflectEvo repair pairs + val-monitored best-adapter capture, unseen-eval 16/16, held-out pass@4 0-1/117 ≈ sft3 (within noise, unfiltered slice is above 1.7B ceiling); `.sft5.safetensors` (+`_fq`, `.lora`, `.bestval`) — reflection-heavy corpus round, solves noise-equal but runnable-extraction rate dropped to ~53/240 rollouts (vs 102 sft3) — extraction decline is the metric to watch; `.sft6.safetensors` (+`_fq`, `.lora`, `.bestval`, `.bestval_merged_fq`) — code-heavier round, early-stop @101, pass@4 up to 5/60 but extraction down to 25/240 (24% precision); root cause = empty-fence abstention learned from stub-heavy corpus rows (v5 median code body 228ch vs v2 770ch); `.sft7.safetensors` (+`_fq`, `.bestval_merged_fq`) — pure-code corpus round, chained-collapse negative result (32/240); `.soup36.safetensors` (+`_fq`) — 0.5·sft3+0.5·sft6 weight-soup repair (53/240); `.sft8.safetensors` (+`_fq`, `.lora`, `.bestval`) — **canonical re-base round**: trained from base on union of all verified data, extraction restored to 101/240 (sft3 peak) — new lineage root, future rounds re-train from base. sft1 artifacts are destructive noise (dead-qkv + BitNet-QAT postmortem) |
| LoRA merged saves | `research/checkpoints/lora_merged/<registry>/` |

## Porting recipe (AGENTS.md directive A)

1. Write the `XxxKey` class (zero/identity warm start) + `_remap_hf_keys`
   entries + `forge_convert.json` in the checkpoint dir.
2. Bit-exact forward-pass test vs the HF reference on the real checkpoint.
3. Only then train. See `docs/ADAPTER_AUTHORING.md` for the full recipe.

**Deleted presets** (don't resurrect): `forgelm_v2_light`, `forgelm_v2_pro`,
`forgelm_v12`, `forgelm_v10_1.2b`, `forgelm_v11_3b_vl`, `lfm25_*`, V3–V9.
