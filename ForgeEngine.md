# ForgeEngine

`forge/engine/forge_engine.py` — unified inference engine: a core class
plus 8 mixins (`engine_checkpoints`, `engine_activation`,
`engine_generation`, `engine_diagnostics`, `engine_merging`,
`engine_lora`, `engine_lifecycle`, `engine_sessions`; shared helpers in
`engine_common.py`) over a declarative `ActivationConfig` +
`feature_registry`.

## Quick start

```python
from forge.engine.forge_engine import ForgeEngine

engine = ForgeEngine.from_checkpoint(
    checkpoint="research/checkpoints/ForgeLM_V2.safetensors",
    config_name="forgelm_v2",
    tokenizer_path="research/checkpoints/forgelm_v2_tokenizer",
)
engine.activate_optimal()  # best defaults for RTX 5070
out = engine.generate("def fibonacci(n):", max_new_tokens=50)
```

## Public API

| Method | Purpose |
|---|---|
| `from_checkpoint(ckpt, config_name, tokenizer_path, device)` | builds engine; auto-detects BitNet pre-quant, VRAM capacity, KeyStack features |
| `activate_optimal(**overrides)` / `activate(...)` | strategy combo / full control (params below) |
| `generate(prompt, ...)` | high-level gen: prefix cache + finish-to-stop |
| `generate_raw(prompt, ..., logits_processor=)` | low-level gen for agentic loops; constrained decoding |
| `generate_stream(prompt, ...)` | SSE-ready token stream |
| `benchmark`, `stats()`, `diagnose()`, `bottleneck()`, `read_log()`, `read_output()` | observability |
| `sleep(level=1/2)`, `wake()`, `is_awake`, `vram_usage()` | lifecycle: L1 offload→CPU (~2–3 s wake), L2 discard (~5–10 s) |
| `consolidate_pairs()` | L2 sleep-cycle LoRA consolidation (L1-gated) |
| `config`, `dtype` | convenience properties |

## `activate()` — core parameters

| Param | Values |
|---|---|
| `kv_cache` | `standard`, `paged`, `rotorquant`, `hadamard_int4`, `compressed`, `streaming`, `snapkv`, `snapkv_4bit`, `paged_eviction`, `xquant`, `cpu_offload`, `s4r`, `hqe_kv` (default `paged`) |
| `decoding` | `standard`, `speculative`, `medusa`, `dspark`, `eagle3`, `mtp_selfspec`, `suffix_draft`, … (default `standard`) |
| `quantize` | `None`, `int8`, `int4`, `fp8`, `w8a8`, `nvfp4` |
| `acceleration` | `None`, `cuda_graph`, `airllm_streaming`, `megakernel`, `flex_decoding` |
| `kv_bits`, `kv_cache_tokens`, `mrl_keep_ratio`, `warmup` | 4/8, cap, MRL fraction, True |

Strategy order inside `activate()`: quantize → MRL → QuaRot-KV → V0-warm →
ProgressiveKV → KV cache → decoding → acceleration → compile → Triton
conv → prefix cache → opt-ins → spec-attn → warmup.

## Opt-in `use_*` features (all modules fully implemented, default off)

**Kernels/compile**: `use_compile` (1.3–2×), `use_triton_conv` (89% conv
cut), `use_fused_qk_norm_rope_cache` (5–10%), `use_block_fusion`
(1.3–1.5×), `use_compile_autotune`, `use_breakable_cuda_graph`
(1.7–1.93×), `use_foundry` (10× startup).

**Attention**: `use_wavelength_pruning` (ATFlash 37–48%), `use_pod_attention`
(28%), `use_cosa` (4.93× @128K), `use_seq_split` (21–24% SM),
`use_compact_attn` (2.72× @128K), `use_fa4` (FA4 Blackwell 1.3× prefill),
`use_aoh` (66% decode cut), `use_spec_attn` (L1 spec-attn, deleted A2 —
removed from plumbing).

**KV**: `use_kara_kv`, `use_moment_kv`, `use_kvpop`, `use_conf_kv`,
`use_mosa` (27% ppl).

**Prefix/scheduling**: `use_prefix_cache`, `use_cost_aware_prefix_cache`
(OpenSet checkpoint-pool eviction), `use_disk_prefix_cache` (sealed atomic
resume, `FORGE_RESUME_DIR`), `use_chunked_prefill`,
`use_hybrid_prefill`, `use_learned_prefix_cache` (18–47%), `use_hotprefix`,
`use_unified_radix`, `use_triroute`, `use_corun`, `use_fastserve` (6.1×),
`use_libra` (1.91×), `use_kairos`.

**Speculative/resource ext**: `use_adaptive_spec` (up to 4.9× code),
`use_suffix_spec`, `use_peagle` (1.69× over EAGLE-3),
`use_lookahead_gate` (2.6–7.9×), `use_faser`, `use_resource_policy`
(OpenSet low-memory/context speculation guard; `FORGE_SPEC_FORCE=1`
overrides, `engine.resource_policy_report()` exposes the decision).

**Position**: `use_jet_long` (128K zero-shot), `use_rope_id`, `use_lerope`
(3.4% compute), `use_lampe`.

**MoE**: `use_elbow_moe`, `use_alloc_moe` (1.34×), `use_lda_moe`.

**Quant ext**: `use_adamx` (83% MXFP4 loss removed), `use_sharq` (2.2–2.4×),
`use_mosaic_quant`.

## KeyStack auto-detection

`_detect_keystack_features()` reads safetensors metadata/keys:
`value_residual_v0`→value_residual, `rotorquant_rotations`→rotorquant,
`mtp_head.heads.0.weight`→mtp, `_airllm_streamable`→airllm,
`_bitnet_prequant=="1"`→bitnet_prequant; quarot+mrl always appended.

## Generation pipeline

- Centralized sampling (`engine_common._sample_next_token`): rep-penalty →
  temperature → DRY → min-p → min-k → top-k → top-p → multinomial **or
  deterministic SplitMix64 hash draw** (`SamplingParams.seed`).
- `SamplingParams` extras: `stop`, `mem_bias`, `suffix_gate`, `loop_detect`
  (verbatim-cycle stop: ≥3 copies ≥48 tokens period ≤128 — the only
  mechanism that ENDS an attractor loop).
- `_maybe_compact_past_kv` bridges the registered kv strategy to per-request
  `past_kv` — compacts `(k,v)` tuples only (SSM/conv dict state passes
  through), throttled to `compact_over` crossings + every 32 steps + once
  post-prefill.
- Invariant: any T>1 forward mid-sequence (chunked prefill, spec verify)
  must see committed conv/SSM left context — `DoubleGatedConvLayer`/
  `MambaLayer`/`Mamba3Block` read live state as the continuation prefix.

## Engine invariants (do-not-break list)

Report effective not requested state · no asyncio primitives across event
loops (use `threading.Lock` + `_task_lock_pool`) · unknown strategy names
raise (never substitute `standard`) · spec-KV rollback = snapshot+repair
via `_spec_snapshot`/`_spec_truncate`/`_spec_repair` (new spec strategies
reuse them) · no half-dead `use_*` flags — wire it or refuse it.

## R71 StreamHead: AirLLM streaming overhaul (measured ~10x)

`forge/engine/airllm_streamer.py` was rewritten around the measured root
cause: the old path copied EVERY layer CPU->GPU per generated token through
pageable memory (13.3 GB/s on this box) plus a full GPU->CPU writeback and
`empty_cache` per token — ~3.3 tok/s on a spark-scale profile.

New design: pinned-CPU shard cache + 3-deep ring of suffix-keyed GPU
weight slots + dedicated CUDA stream prefetching layer i+3 during compute
of layer i. Measured **30-36 tok/s vs 3.3 legacy (~10x)** on a 28x50MB
synthetic under GPU contention; VRAM bound unit-tested (GPU holds ~3
slots, not the model).

- `FORGE_AIRLLM_INT4=1`: optional g32-int4 staged shards + fused GPU
  dequant. On this PCIe 5.0 box bf16 still wins (dequant 1.7 ms/layer >
  0.7 ms saved) — int4 is for slower buses or RAM-bound fits.
- `FORGE_AIRLLM_LEGACY=1`: old synchronous path for A/B.

## R71 follow-ups on StreamHead (real-checkpoint verification)

End-to-end on `spark_x26_1p7b` (4.3GB bf16): streamed logits are
**bit-exact** vs the resident path over all 28 layers and all decode
steps; `scripts/smoke_streamhead.py` reports `match: True`. Three real
bugs found + fixed: lexicographic shard sort (`shard_10` < `shard_2`
scrambled layers — now numeric), standard-path leakage
(prefix-cache/CacheBlend/`_finish_to_stop` decoding on stale ring-slot
aliases — streaming now dispatches first), and sampling parity
(streamer hardcoded top_k=0/rep=1.0 and missed the prompt in the rep
window — params now pass through). Codec/cache primitives split to
`forge/engine/airllm_ring.py`.

Honest caveat: on this 12GB box streamed is ~2x SLOWER than resident on
a 4.3GB model — streaming pays only when the model does not fit in
VRAM. `scripts/make_xp_shards.py` splits any forge checkpoint into
resident + per-layer `xp_shards/`.
