# Decoding & Engine Flags — History & Verdicts

Back to [Tried Inventory](../Tried-Inventory). Current-state reference:
[[Decoding]], [[ForgeEngine]].

## Decode / speculative attempts

| Path | Result | Verdict |
|---|---|---|
| Bucketed static-KV graphs (R66) | 1258 tok/s, bit-identical | ✅ flagship |
| suffix_draft (SuffixMemory-as-drafter) | 1.86× repetitive code, bit-identical; tau=0.3 required | ✅ LFM3; ❌ on Spark (+inf clamp, 21.8 vs 62–76 tok/s) |
| specbound early-exit self-spec | **8× slower AND diverged on conv/attn hybrid (LFM3)** | ❌ rejected — do not enable on LFM3 |
| E2 early-exit probe (MLA-MoE) | top-1 per layer crystallizes only in last ~3 layers | ❌ dead end |
| E3 ngram-lookahead | 1.38 tok/fwd | 💤 marginal |
| E5 routed-MoE on dense_bypass | router entropy 0.000; mean-of-4 IS intended semantics | ❌ confirmed; only exit = distill ensemble→1 expert |
| `CudaGraphRunner` (`acceleration="cuda_graph"`) | captured decode passed no past_kv — non-functional | ❌ dead path removed → BCG |
| BCG original `capture_decode` | TypeError inside graph poisons stream; context-free capture = silently wrong | fixed: `decode_step=` required |
| torch.compile reduce-overhead + functional past_kv | cudagraph tree "overwritten" corruption | fixed: `triton.cudagraphs:False` |
| Post-capture flag flips | graphs bake kernels at capture | ❌ don't do it |
| `expandable_segments` | warns + no-ops on this Windows torch | ❌ env dead end |
| eval workers=16 | python311.dll 0xc0000005 (paging exhaustion) | capped at 4 |
| Zero-shot Dory loops on LFM3 | PPL 5.21→8.46@K2→45.7@K4 | ❌ without loop-aware FT |
| Medusa / dspark / eagle3 / mtp_selfspec / uno / dola / batched / ngram_spec / self_spec_sparse | wired strategies; mtp_selfspec dormant on V2 (no MTP heads in keystack) | ✅/💤 |
| flux spec decode | bit-exact; spec=4 98 vs spec=0 398 tok/s | 📦 shelved |
| diffusion + medusa drafts on frozen 0.5B | accept 3–8% / 15–28%, both <1 tok/fwd | ❌ |

## Engine `use_*` feature flags (45 registry + 13 inline)

All built and wired at activation; production-consume varies — audit
found attach ≠ in token path for `_adaptive_spec`, `_suffix_spec`,
`_faser`, `_lookahead_gate`, `_hotprefix`, `_pod_attention` (real spec
speed must come via `decoding=`). Sunset policy: beat incumbent ≤3
rounds or the flag dies.

- **Attention**: `use_wavelength_pruning` `use_pod_attention` `use_cosa`
  `use_seq_split` `use_compact_attn` `use_fa4` `use_aoh` `use_mosa`
  `use_faser`
- **KV**: `use_kara_kv` `use_moment_kv` `use_kvpop` `use_conf_kv`
  `use_matryoshka_kv` `use_replay_ssm` `use_progressive_kv` `use_avmp`
- **Prefix**: `use_prefix_cache` `use_chunked_prefix_cache`
  `use_cache_blend` `use_learned_prefix_cache` `use_hotprefix`
  `use_unified_radix`
- **Compile/graphs**: `use_compile` `use_triton_conv` `use_block_fusion`
  `use_compile_autotune` `use_breakable_cuda_graph` `use_foundry`
- **Spec**: `use_adaptive_spec` `use_suffix_spec` `use_peagle`
  `use_lookahead_gate`
- **Scheduling**: `use_triroute` `use_corun` `use_fastserve` `use_libra`
  `use_kairos`
- **Position**: `use_jet_long` `use_rope_id` `use_lerope` `use_lampe`
- **MoE**: `use_elbow_moe` `use_alloc_moe` `use_lda_moe`
- **Quant**: `use_adamx` `use_sharq` `use_mosaic_quant` `use_quamba2`
- **Misc**: `use_v0_warm` `use_virtual_tensor` `use_progressive_load`
  `use_chunked_prefill` `use_hybrid_prefill`
- **Non-`use_*`**: `mrl_keep_ratio`, `kv_bits`/`kv_v_bits`,
  `enable_suffix_memory`, `warmup`

**Deleted**: `use_spec_attn` (A2 verified gone from `forge/`),
`use_flex_decoding` flag no-op (real one is `acceleration="flex_decoding"`),
`airllm_streamer.py` old path.
