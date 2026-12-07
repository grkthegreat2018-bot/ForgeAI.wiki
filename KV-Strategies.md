# KV Strategies — Inventory

Every registered `kv_cache` strategy in `forge/engine/kv_backend.py`, with
honest live/dormant status (AUDIT A2). **Decode-live** means the decode loop
actually invokes the cache's append/get/compaction; **dormant** means the
strategy builds a bookkeeping object the decode loop never calls — kept for
R&D, `info()` reports `decode_live: False`.

## Decode-live (6)

| Strategy | Mechanism |
|---|---|
| `standard` | honest dense default (`PreAllocatedKVCache` is the production cache behind it) |
| `beacon` | importance-scored prefix eviction via `compact_past_kv` |
| `anchor` | anchor-token retention + eviction |
| `metakv` | learned/meta eviction policy |
| `flux` | flux-scored compaction |
| `kvsquared` | KV² selective reconstruction with shared-position multi-layer eviction and zero-forward-pass activation replay |

Live seam: `compact_past_kv(past_kv)` — compacts `(k, v)` tuple entries only;
dict SSM/conv state passes through untouched.

## Dormant — compression/eviction scorers

| Strategy | Mechanism |
|---|---|
| `snapkv` / `snapkv_4bit` | observation-window attention eviction |
| `kvzip` | KVzip reconstruction scoring |
| `xquant` | cross-layer quantized cache |
| `2bit` | 2-bit KV quantization |
| `rotorquant` | rotated int4/int5/int6 K+V (Triton reader == torch within ~4e-6) |
| `hadamard_int4` | Hadamard-rotated int4 |
| `compressed` | generic compressed cache |
| `hqe_kv` | head-quality eviction |
| `spectral` | spectral-importance eviction |
| `hyquant` | hybrid bit-width |
| `hisparse` | high-sparsity eviction |
| `evo_sparse` | evolved sparse pattern |
| `vegas` | variance-gated scoring |
| `vtoken` | value-token compression |
| `matryoshka` | nested-budget cache |
| `filler` | filler-token-first eviction (semantic, R50-4) |
| `s4r` | state-for-recall hybrid |
| `streaming` | attention-sink streaming |

## Dormant — memory-layout / offload

| Strategy | Mechanism |
|---|---|
| `paged` | vLLM-style paged blocks |
| `paged_eviction` | paged + eviction policy |
| `cpu_offload` | pinned-CPU KV tier |
| `disk_offload` | disk-tier KV |
| `capture` | activation cache — store layer inputs, regenerate K/V via projection on demand (~50% memory in MHA). Composes with `kvsquared`'s `activation_replay_fn` |
| `residual_stream` | exact-memory residual cache |
| `auto_context` | auto-sizing context cache |

## Count honesty

"32 strategies" in older docs oversells: only the 6 live entries affect
decoding. The rest are registered, constructible, info-honest bookkeeping
objects awaiting either engine wiring or a measured reason to promote them.

`kvsquared` promotion detail: normal and chunked prefill install one-shot
activation capture only for prompts that will compact. Stage-2 queries are
regenerated exactly from captured layer inputs (projection + qk-norm + RoPE
+ scale; no second model forward), shared survivor positions are applied to
all attention layers, and non-attention conv/SSM state passes through.
Capture is pinned-CPU by default (`FORGE_KV2_ACT_CAPTURE=cpu|gpu|off`,
`FORGE_KV2_ACT_MAX_MB`, default 2048MB) and is consumed/freed on first
compaction; later compactions use KeyDiff-only scoring. Remaining promotion
gate: measured needle/RULER comparison vs `snapkv` at 2–10% budgets.