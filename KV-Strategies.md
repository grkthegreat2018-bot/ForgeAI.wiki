# KV Strategies — Inventory

Every registered `kv_cache` strategy in `forge/engine/kv_backend.py`, with
honest live/dormant status (AUDIT A2). **Decode-live** means the decode loop
actually invokes the cache's append/get/compaction; **dormant** means the
strategy builds a bookkeeping object the decode loop never calls — kept for
R&D, `info()` reports `decode_live: False`.

## Decode-live (5)

| Strategy | Mechanism |
|---|---|
| `standard` | honest dense default (`PreAllocatedKVCache` is the production cache behind it) |
| `beacon` | importance-scored prefix eviction via `compact_past_kv` |
| `anchor` | anchor-token retention + eviction |
| `metakv` | learned/meta eviction policy |
| `flux` | flux-scored compaction |

Live seam: `compact_past_kv(past_kv)` — compacts `(k, v)` tuple entries only;
dict SSM/conv state passes through untouched.

## Dormant — compression/eviction scorers

| Strategy | Mechanism |
|---|---|
| `kvsquared` | KV² selective reconstruction (arXiv:2610.03198 port, 2026-12-06): KeyDiff proxy picks per-chunk reconstruction queries, replay attention scores eviction; `adaptive=True` entropy-reallocates query budget; `activation_replay_fn` regenerates queries exactly from captured prefill activations — zero-forward-pass stage 2. Pending engine prefill wiring. |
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

"32 strategies" in older docs oversells: only the 5 live entries affect
decoding. The rest are registered, constructible, info-honest bookkeeping
objects awaiting either engine wiring or a measured reason to promote them.
Promotion path: needle/RULER-style benchmark vs `snapkv` baseline at 2–10%
budgets, then wire into the `compact_past_kv` seam.