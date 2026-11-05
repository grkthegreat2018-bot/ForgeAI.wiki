# R&D Rounds R49–R70

Frontier-architecture, FluxLM, and static-graph era. Primary source for
R49+ is `.devin/scratchpad.md` plus round notes in `docs/`.
Back to [Tried Inventory](../Tried-Inventory).

| Round | Theme | Result |
|---|---|---|
| R49 | Frontier arch: sigmoid MoE gate, Dion2 rank_fraction, QK-Clip, CISPO+ETR, **Uno decode**, **KDA key** | ✅ shipped; 📋 MoVA key, DSA indexer, zc-RMSNorm flags |
| R50 | DRY n-gram penalty, DoLa self-contrastive, ProcessRewardHead | ✅ shipped |
| R52 | FluxLM knn bank + Triton kernels (~692 tok/s), snapshots, `--training-mode flux` | ✅ shipped |
| R53 | flux_goals source-grounded goal layer | ✅ |
| R60 a–f | **GDN2 side-paths** (V13 preset), `compact_past_kv` live bridge (R60-4), specbound early-exit (R60-5), bulk-ingest speedups, R60e fuzzy-channel hedge arbitration (seen_qa 0.28→0.84, held_qa still ~0) | ✅ |
| R61 | `scrape_feed` continuous ingest | ✅ |
| R64 | basin-proposer campaign: min_k_filter +84.6%, sample_pipeline +71.5%, dequantize_4bit ~+29%, prefix_hash +6.1% | ✅ verified promos; timing-luck false wins flagged |
| R65 | Rocinante-X-12B GGUF port | 📦 **shelved** — parity fail corr −0.16/−0.77 vs llama.cpp; infra reusable (GGUFTekkenTokenizer, converter, SuffixMemory, FluxKVCache); resume = layerwise hidden bisect |
| R66 | **Static-KV decode graphs — flagship win**: bucketed BCG **1258 tok/s** (2.1× vs compiled, bit-identical); batched B=4 3.9×; MAX_PATH root-caused | ✅ |
| R66q | ForgeQuant rotation (rel-err 2.3×↓) + fused batched GEMM (3.96× @M=8) | ✅ |
| R68 | `gen_live` incremental consolidate_gen | ✅ 158 tests green |
| R69 | knn extractive recall lift (two-stage + votes + merged decode) | ✅ seen_qa 0.86–0.96; held_qa ~5% (corpus-bound) |
| R70 | knn fingerprint fix: seen 0.15→0.80; held still 0 (retrieval/extraction failure identified) | partial |

## Key findings from this era

- **Bucketed static-KV CUDA graphs (R66)** — the flagship win:
  `PreAllocatedKVCache` pos_t mode + per-bucket `BreakableCudaGraph`
  captures. 1258 tok/s on proposer_mla_moe vs 598 compiled-functional,
  bit-identical. The "Triton cache race" was Windows MAX_PATH.
- **specbound self-speculation (R60-5)**: built, measured, rejected —
  8× slower *and* diverges on conv/attn hybrids (LFM3). Do not enable.
- **Flux spec decode**: bit-exact verified but net loss — spec=4 gives
  98 tok/s vs spec=0 398 tok/s. Host-side drafting costs more than the
  forwards it saves. Shelved pending device-side drafting.
- **R64 basin-proposer promos were re-measured**: min_k_filter +84.6%
  and sample_pipeline +71.5% real; dequantize_4bit +29% real; prefix_hash
  +6.1% real; several earlier "wins" were timing luck (median-not-mean
  scoring fix followed).
- **R69/R70 knn**: extractive recall to 0.80–0.96 on seen docs; held-out
  stays ~0–5% — retrieval/extraction failure identified, not write-side.
