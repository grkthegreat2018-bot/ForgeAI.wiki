# Model Ports — History & Verdicts

Port-first, train-second is policy (AGENTS.md §A). Back to
[Tried Inventory](../Tried-Inventory). Preset details: [[Model-Presets]].

| Port | Parity | Verdict |
|---|---|---|
| Jamba-Reasoning-3B → `forgelm_v2` | lossless | ✅ production base |
| Qwen2.5-Coder-3B → `proposer_mla_moe` | argmax-100% | ✅ (+`_fq`, `_honed` variants) |
| LFM3-1.7B → `lfm3_1p7b_cc` | max\|Δlogit\| = 3.6e-5 | ✅ proposer; d1 grafts bit-exact +73.9M |
| Spark-X2.6-1.7B | 2.1e-5 (needed slice-RoPE + GeGLU + keymap) | ✅ |
| Rocinante-X-12B GGUF | corr −0.16/−0.77 vs llama.cpp | 📦 shelved — resume via layerwise hidden bisect (`.devin/parity_1tok.py`); infra reusable: GGUFTekkenTokenizer, converter, SuffixMemory, FluxKVCache |
| Gemma-4-12B distill | transformers 4.57 can't load gemma4 (needs 5.20) | 📋 on hold |

## Port lessons

- Bit-exact load test is non-negotiable — Spark needed slice-RoPE +
  GeGLU + a keymap before 2.1e-5.
- GGUF path works mechanically (tokenizer, converter, caches all built);
  Rocinante's parity failure is in forward numerics, not plumbing.
- Preset lineage: every custom version derives from the immediately
  preceding one (V2 → V12 → V13 → V14_rsi); V14 is intentionally
  non-lossless with all divergences in `dropped_keys`.
