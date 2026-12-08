# Architecture Overview

## System at a glance

```
┌─────────────────────────────────────────────────────────────┐
│                    ForgeEngine (Inference)                    │
│  ┌──────────┐  ┌───────────┐  ┌──────────┐  ┌───────────┐  │
│  │ KV Cache │  │ Decoding  │  │ Quantize │  │ Opt-in    │  │
│  │ strategies│  │ strategies│  │ int4/8/  │  │ features  │  │
│  │           │  │           │  │ fp8      │  │ (40+)     │  │
│  └──────────┘  └───────────┘  └──────────┘  └───────────┘  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  ConfigurableResearchLLM (granite/spark/lfm3)        │   │
│  │  1.7B-3B | attn/SWA/conv hybrids | bf16 + int4 fq    │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
         ↕                    ↕                    ↕
┌─────────────────┐  ┌──────────────┐  ┌───────────────────┐
│  Self-Play Loop │  │  SFT Training│  │   Evaluation      │
│  curriculum →   │  │  JSONL →     │  │  external evals   │
│  tools → reward │  │  tokenize →  │  │  + goal scorer +  │
│  → DB → SFT/GRPO│  │  CE loss     │  │  ckpt tester      │
└─────────────────┘  └──────────────┘  └───────────────────┘
```

## Package map (production code lives in `forge/`)

| Path | Contents |
|---|---|
| `forge/config.py` | `ModelConfig` dataclass + all presets (~74 KB) |
| `forge/model/` | `llm.py` (`ConfigurableResearchLLM`), `layers.py`, `builders.py`, `kv_cache.py`, `attention_ops.py`, `loader.py` (`ModelLoader`), `edit_head.py`, `live.py` (LiveT), `ngram_mem.py`, `flux/`, `strata/` |
| `forge/model_loader.py` | façade re-exporting `forge/model/` (`load_default_model`) |
| `forge/checkpoint_io.py` | `save/load_checkpoint`, `load_safetensors_pipelined`, training-state sidecars |
| `forge/keys/` | KeyStack conversion keys grouped by domain: `activation/ architecture/ attention/ cache/ compression/ knowledge/ misc/ moe/ normalization/ position/ quantization/ training/` |
| `forge/engine/` | `forge_engine.py` + 8 mixins (`engine_*`), `feature_registry.py`, `kv_backend.py`, `decoding.py`, `forge_server.py`, `forge_loader.py`, `model_registry.py`, `tool_security.py`, `library.py`, `engine_tools.py`, subdirs `attention/ compat/ graphs/ kv/ memory/ position/ prefill/ quant/ reasoning/ scheduler/ structured/` |
| `forge/decoding/` | Medusa, DSpark, EAGLE-3/P-EAGLE, MTP, UNO, suffix decode, edit decode, Triton conv kernels |
| `forge/moe/` | `MoELayer` + router variants |
| `forge/quant/` | adaptive quant (AdaMX/SharQ/MosaicQuant), ForgeQuant |
| `forge/training/` | `runners/` (sft_train etc.), `losses/` (chunked CE, AdaLN), `optim/` (Muon family), LoRA variants (`bitnet_lora`, `dlora`, `dora`, `forge_adapter`, `adapter_variants`), `training_utils.py` |
| `forge/self_play/` | `infinite_loop.py` (unified loop), `infinite_curriculum.py`, `grpo_trainer.py`, `self_play_sandbox.py`, `discovery/` |
| `forge/evolution/` | `engine.py`, `code_evolve.py`, `eval_pool.py`, `mutator.py`, `database.py`, `scout.py`, `domains/`, `targets/`, `auto_targets.py`, `research.py`, `loras*/` registries |
| `forge/evaluation/` | `external_eval.py` (ARC/HellaSwag/MMLU/GSM8K), `goal_scorer.py`, `ckpt_tester.py`, `goal_tasks.py` |
| `forge/distillation/` | `distill_client.py` 28-model `MODEL_POOL` across 11 free-tier providers (Groq, NVIDIA NIM, Cloudflare, HuggingFace, OpenRouter, SiliconFlow, z.ai, Mistral, DeepSeek, Cerebras, SambaNova; NVIDIA-own models license-banned) + `agentic_distill.py` |
| `forge/runtime/` | `cuda_graph.py`, `vram_manager.py`, `forward_cache.py`, `self_model.py`, `task_logger.py` |
| `forge/aux_models.py` | manifest-driven small task nets (MLP / confined module import) |
| `research/` | legacy root still holding live modules: `paths.py`, tokenizer cache, `persistent_executor.py` (THE sandbox), `merge_models.py`, `vision/`, port scripts, checkpoints |
| `forge_gui/` `forge_gui_server/` `forge_ui/` | three GUI surfaces (see [[GUI-and-Tools]]) |
| `scripts/` | 187 drivers: benches (`bench_*`), debug (`dbg_*`), experiments (`exp_*`), downloads, converters, evolve campaigns (`fn_evolve.py`, `rsi_evolve.py`, `evolve_all.py`) |
| `tests/` | `unit/` (CPU-runnable, 193 test files total) + `integration/` (GPU) |
| `data/ checkpoints/ results/ logs/` | local artifacts (gitignored) |

## Model families

| Family | Class | Role |
|---|---|---|
| ForgeLM | `ConfigurableResearchLLM` (`forge/model/llm.py`) | transformer/SSM hybrid LM — the production base |
| FluxLM | `forge/model/flux/` | sparse online associative-memory research vehicle |
| StrataLM | `forge/model/strata/` | packed-cell deployment artifact format |
| LiveT | `forge/model/live.py` | journaled live-learning session wrapper |
| Aux models | `forge/aux_models.py` | small task nets (MLP / module manifest) |

## Design invariants

- **Lossless porting**: every Key graft is zero/identity-init; preset lineage
  is validated at import (`validate_preset_lineage`); a new preset must
  bit-match its parent's logits unless documented non-lossless.
- **Honest state reporting**: after any fallback, diagnostics reflect what is
  actually applied — never the requested mode.
- **Unknown names fail loudly**: `build_kv_cache`/`build_decoding` raise on
  unknown strategies.
- **`compact_past_kv` is the only live KV seam**: decode owns `past_kv`
  directly; only beacon/anchor/metakv/flux strategies compact it. All other
  registered KV strategies are bookkeeping objects (`decode_live: False`).
- **Sandboxing**: all model-generated code routes through
  `research/persistent_executor.py` (PEP 578 audit hook + Job Object).

See [[Development]] for the full AGENTS.md directive set (A–H).
