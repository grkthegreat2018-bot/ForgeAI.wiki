# KV Cache Strategies — 31 Registered, 4 Live

Back to [Tried Inventory](../Tried-Inventory). Current-state reference:
[[KV-Cache-and-Attention]].

## Live (`compact_past_kv` seam, R60-4)

`beacon`, `anchor`, `metakv`, `flux` + `standard` (the production cache).
R60-4 wired the registered `kv_cache` strategy to the per-request
`past_kv`: compacts only `(k, v)` tuple entries (dict SSM/conv state
passes through), throttled to `compact_over` watermark crossings + every
32 steps + once forced after prefill.

## Dormant / bookkeeping-only (`decode_live: False`)

`paged` · `rotorquant` (quarot-ckpt only) · `hadamard_int4` ·
`compressed` · `streaming` · `snapkv` · `snapkv_4bit` · `2bit` ·
`kvzip` · `filler` · `paged_eviction` · `xquant` · `cpu_offload` ·
`disk_offload` · `s4r` (fallback baseline) · `hqe_kv` · `spectral` ·
`residual_stream` · `hyquant` · `hisparse` · `evo_sparse` · `vegas` ·
`capture` · `vtoken` · `auto_context` · `matryoshka`

## Verdict notes

- **s4r** stays registered as the correctness baseline/fallback.
- **LloydMaxRotatedKV/RotorQuant** = the shipped 2-bit KV path
  (4.9× calibration-free) — see [tried/Quantization](Quantization).
- **exp_cxl tiered KV** (GPU hot + pinned CPU): flat 12.6MB @8K,
  bit-exact, −52% speed — capacity feature, not speed.
- **batched+snapkv combo**: 21.6 tok/s anomaly vs ~80 — unexplained,
  avoid pairing until diagnosed.
- A dormant strategy is not dead — it means it was never wired into the
  live compaction seam. Wiring one requires the `compact_past_kv`
  contract: `(k, v)` tuples only, dict state passthrough.
