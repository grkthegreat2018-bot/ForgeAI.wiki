# KV Cache & Attention

## The honest picture (audit A2, `forge/engine/kv_backend.py`)

Decode runs on per-layer `past_kv` tensors **directly**. ~30 registered
`KVCacheStrategy` classes are bookkeeping objects — the only live seam is
`compact_past_kv`, called by `_maybe_compact_past_kv` in
`engine_generation.py`. `info()` reports `decode_live` per strategy.

| Strategy | Mechanism | Status |
|---|---|---|
| `beacon` | importance-scored prefix eviction | decode-live |
| `anchor` | anchor-token retention + eviction | decode-live |
| `metakv` | learned/meta eviction policy | decode-live |
| `flux` | flux-scored compaction | decode-live |
| `kvsquared` | KV² selective-reconstruction compression: shared-position multi-layer eviction; zero-forward-pass stage-2 replay from captured prefill activations | decode-live |
| `snapkv` | observation-window prefill compaction using exact activation-replay attention when available | decode-live |
| `standard` `paged` `rotorquant` `hadamard_int4` `compressed` `streaming` `snapkv_4bit` `paged_eviction` `xquant` `cpu_offload` `s4r` `hqe_kv` + ~15 more | selectable caches / bookkeeping | mostly `decode_live: False` |

Dormant exact-memory paths also registered but never called by decode:
`ResidualStreamCache`, `CaptureKVCache`, `XQuantKVCache` (rematerialize),
`HiSparseKVCache`.

Compaction semantics: compacts `(k, v)` tuple entries only — dict SSM/conv
state passes through untouched. Throttle: `compact_over` watermark
crossings + every 32 steps + once forced after prefill.

`kvsquared` activation replay: normal and chunked prefill install one-shot
hooks only when the prompt will compact. The hooks capture attention-layer
inputs, rebuild stage-2 queries exactly through q projection, qk-norm, RoPE
and scaling (no second model forward), apply one survivor set across all
attention layers, then free the capture. Storage is pinned CPU by default:
`FORGE_KV2_ACT_CAPTURE=cpu|gpu|off`, `FORGE_KV2_ACT_MAX_MB=2048`.
Production `StandardDecoding` prefill is wired as well as engine `_prefill`
and chunked prefill. By default the hooks also keep the first 16
single-token decode inputs and the first compaction waits for them
(`FORGE_KV_LOOKAHEAD=16`, 0 = compact at prefill), so survivors are scored
by the generated tokens' real queries too; `generate`/`generate_raw`/
`generate_stream` release an unfinished lookahead capture when the request
ends. A `DecodeQueryTap` additionally keeps the newest decode query per
full-attention layer so compaction can protect the copy pointer's forward
run (`FORGE_KV_POINTER`, default 32 — see KV-Strategies), and evicted slots
spill to a full-fidelity pinned-host cold tier (`FORGE_KV_COLD`, default 1)
that recall splices back iso-budget when the pointer's run crosses a
hot-cache gap.

Compressed-cache position correctness: eviction no longer rewinds RoPE time.
Surviving K tensors carry `_forge_logical_len` and `_forge_positions`
metadata; decode concatenation extends both, and sliding-window layers mask
survivors by logical distance. Needle bench on LFM3 1.7B (2 seeds, ctx
1024+2048, depths 0.1/0.5/0.9, budgets 2/5/10%, short passkey, before
lookahead): standard 36/36, snapkv 29/36, kvsquared 25/36. See
KV-Strategies for long-passkey and fidelity numbers.

## `PreAllocatedKVCache` — the production cache

`forge/model/kv_cache.py`. O(1) append, `quantize` ∈ `none`/`int8`/
`int4`/`kv4`/`kv5`/`kv6`, and **R66
tensor-position mode** (`pos_t`): `enable_tensor_pos`/`sync_tensor_pos`/
`append_t` — `index_copy_` device-indexed writes, no python-int slicing.
This is what makes decode capturable by CUDA graphs.

**INT4 mode** (`quantize="int4"`, or `generate_text(kv_quantize="int4")`):
packed nibbles, per-channel K scales (running absmax, requantizes on
growth), per-token V scales, dequantized on read via `kv_slice()`.
Granite-verified: CE 2.343→2.371 (+0.028, ~lossless), **3.9× cache
memory cut** (168→43.5 MB at 2k ctx), greedy generation coherent.
Caveat: quantized caches are rejected on the `pos_t`/CUDA-graph path
(graphs need raw buffers). Note: the older `int8` option silently read
raw ints as floats until the `kv_slice()` fix — use `int4` (commit
`0a5c85e`).

**KVQ4/5/6** (`forge/quant/kvq.py`, openset-llm port): Hadamard-rotated
Gaussian Lloyd-Max rows, true bit-packed storage (8 values in exactly
`bits` bytes), fp32 least-squares row gains, dequantized by `kv_slice()`.
Rows are prefill-centered by default (fixed per-channel K/V mean removal,
inspired by SealKV; `FORGE_KVQ_CENTER=0` disables it). Use through
`generate_text(kv_quantize="kv5")` etc. The preallocated path
no longer emits duplicate dense functional `past_kv` presents for attention
layers. Eager single-token decode can also opt into a bounded-chunk
online-softmax reader with `FORGE_KVQ_DIRECT_ATTN=1` (unmasked /
non-sliding-window / no-sink attention only). CUDA uses an experimental Triton packed-row reader by default (FORGE_KVQ_TRITON=0 selects the torch fallback). Uncompiled batch-1
`StandardDecoding` can also allocate a request-scoped eager KVQ cache with
`FORGE_KVQ_CACHE=kv4|kv5|kv6`; this bypasses static-KV graphs and
prefix-cache KV export. These torch-native paths avoid persistent dense K/V,
but they are memory-oriented fallbacks — do not claim kernel-level KVQ speed
until a fused Triton/CUDA kernel exists.

Under `pos_t`, GLA + GQA attention read the **full buffer** with future
slots masked by `attention_bias`; `mask_buf` doubles as the `position_ids`
source (cumsum) and the future-slot mask.

## Static-KV decode graphs (R66)

`BreakableCudaGraph.capture_decode(decode_step=)` requires a static-KV step
callable (refuses context-free captures — they were silently wrong) and
validates warmup OUTSIDE `torch.cuda.graph` (capture-time exceptions
poison the stream).

`feature_registry._h_breakable_cuda_graph` builds the shared cache+mask at
activation and captures **one graph per KV-length bucket** (512..8192):
each capture sets `cache.view_len=b` and passes `mask_buf[:, :b]`, so
recorded attention reads only [:b] of shared storage — a bucket switch
costs zero data movement and bounds wasted attention to ~4×.
Compiled-model step tried ×2 per bucket, eager fallback per bucket;
`_decode_state['compiled_step']` = all-buckets-fused.
`StandardDecoding._generate_static` replays per token
(`mask_buf[pos]=1 → pos_t=pos → input copy → smallest bucket ≥ pos+1 →
replay`).

Measured on `proposer_mla_moe` (int4+rotorquant, 256-token decode,
bit-identical): eager-KV ~39 → compiled-functional 598 →
**bucketed static-graph 1258 tok/s (2.1×)**.

## CPU / disk tiers

- `forge/engine/kv/cpu_kv_offload.py`: `CPUKVCache` hot GPU window (≤8192)
  + cold CPU RAM; `DiskKVCache` adds mmap disk tier + LRU cascade.
  128K ctx ≈ 1.07 GB GPU + 3.22 GB CPU at 32K hot window.
- `forge/engine/airllm_streamer.py`: per-layer shard streaming for models
  exceeding VRAM (auto-enabled when checkpoint doesn't fit).
- `forge/model/loader.py` `hybrid_offload`: per-layer GPU/CPU split.

## Prefix caching

`forge/engine/prefix_cache.py`:

- `LRUPrefixCache` — bounded dict (default 64 entries).
- `ChunkedPrefixCache` — LMCache port: 256-token chunks, rolling hash,
  longest-prefix match incl. partial hits, token-equality verified. Optional
  OpenSet-style cost-aware eviction via `use_cost_aware_prefix_cache=True`.
- `DiskResumeChunkedPrefixCache` — opt-in OpenSet-style agent-loop resume:
  atomic tmp+rename state files, `RSMSEAL1` trailer, payload token reverify,
  model/env fingerprinting, and chunk-boundary aliases. Enable with
  `use_prefix_cache=True, use_disk_prefix_cache=True`; `FORGE_RESUME_DIR`
  overrides `.devin/prefix_resume`.
- `LearnedPrefixCache` — ML-guided eviction (`use_learned_prefix_cache`).
- `use_hotprefix` — hotness-aware GPU/CPU promotion; `use_unified_radix` —
  HiCache-style L1/L2/L3 radix tree.

## Attention kernels (`forge/engine/attention/`)

| Module | Technique | Claimed gain |
|---|---|---|
| `fused_qk_norm_rope_cache.py` | fused QK-norm+RoPE+KV-write(+quant) | 5–10% decode |
| `fa4_attention.py` | FlashAttention-4 (Blackwell) | 1.3× prefill |
| `atflash.py` | per-RoPE-wavelength pruning | 37–48% attn |
| `cosa.py` | CoSA sparse attention | 4.93× @128K |
| `compact_attention.py` | block-union select for chunked prefill | 2.72× @128K |
| `pod_attention.py` | prefill-decode overlap | 28% hybrid batches |
| `seq_aware_split.py` | seq-aware FA split for low-head models | 21–24% SM |
| `faser.py` | fine-grained spec-decode phase mgmt | — |
| `flex_decoding.py` | PyTorch FlexAttention backend | — |
| `aoh_retmask.py` (`kv/`) | Autonomy-of-Heads sparse decode | 66% decode cut |

## Position / long-context (`forge/engine/position/`, `scheduler/`)

`use_jet_long` (dynamic bifocal RoPE, zero-shot 128K), `use_rope_id`
(in-distribution high-freq), `use_lerope` (learnable freqs, −3.4%),
`use_lampe` (length-aware multi-grained), `use_seq_split`.

## MoE routing (`scheduler/moe_optim.py`)

`use_elbow_moe` (dynamic top-k, −5.3% latency), `use_alloc_moe`
(budget-aware, 1.34×), `use_lda_moe` (distribution-consistent).
