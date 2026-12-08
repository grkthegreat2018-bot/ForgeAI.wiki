# ForgeAI

**Local-first LLM research stack for a single RTX 5070 / 12 GB box** — weight
porting, a 44+ key KeyStack conversion system (MLA, MoE, BitNet, KV
compression, speculative decoding, knowledge packs), a full
training/distillation pipeline, an inference engine, and an evolutionary
self-improvement (RSI) loop.

| Property | Value |
|---|---|
| Package | `forgeai` (pip install `-e .`) |
| Python | â‰¥ 3.11 (CI tests 3.13, CPU-only) |
| Torch | 2.13.0+cu130 (Blackwell sm_120) |
| Hardware target | RTX 5070 12 GB VRAM + 32 GB RAM, Windows 11 |
| License | MIT |
| Tests | 178 unit + 15 integration/evolution test files, `pytest tests/` (GPU tests marked) |

## What lives here

- **ForgeEngine** — unified inference engine: KV-cache strategies, decoding
  strategies, quantization, CUDA-graph decode, continuous batching, an
  OpenAI-compatible server, and 40+ opt-in inference optimizations.
- **Active models** — granite (`parable_granite41_3b`), spark (`spark_x26_1p7b`), lfm3 (`lfm3_1p7b`), Qwen2.5-0.5B (`qwen25_05b`, minimal test model)
- **ForgeLM presets** — `forgelm_v2` (Jamba-3B port, archived 2026-12-08) through
  `forgelm_v14_rsi`, plus HF-compat presets for Qwen / Llama-3.x / LFM3 /
  Spark-X2.6 families.
- **KeyStack** — lossless checkpoint-conversion keys: every architecture
  graft is zero/identity-init and bit-exact loadable (port-first,
  train-second).
- **Training** — `sft_train` (completion-only loss, chunked CE, LoRA,
  distill), GRPO/DPO runners, evolution-driven proposer hone loop.
- **ForgeEvolve / CodeEvolve** — MAP-Elites + bandit program evolution with
  an LFM3 proposer that trains on its own verified wins (RSI loop).
- **Self-play** — infinite tool-use curriculum with sandboxed execution,
  trajectory DB, and epoch promotion.
- **FluxLM / STRATA** — non-transformer associative-memory families
  (revertible journaled memory layer + packed-cell deployment format).

## Quickstart

```powershell
# pre-flight: verify local checkpoints/tokenizer exist
.\venv\Scripts\python.exe scripts\check_assets.py   # add --all for optional assets

# run tests (CPU)
$env:PYTHONPATH="D:\windsurf\ForgeAI"
.\venv\Scripts\python.exe -m pytest tests/ --tb=short -q

# engine smoke
.\venv\Scripts\python.exe -c "from forge.model_loader import ConfigurableResearchLLM; print('OK')"

# evolve a single engine hot-path with the LFM3 proposer
.\venv\Scripts\python.exe scripts\fn_evolve.py --target prefix_hash --evals 60 --status-file .devin\run.json --eval-log --log-gens

# RSI campaign: all targets -> SFT export -> LoRA hone -> next round
.\venv\Scripts\python.exe scripts\rsi_evolve.py --rounds 1 --minutes 30
```

## Wiki map

- [[Architecture-Overview]] — package map + system diagram
- [[Model-Presets]] — the `forgelm_v2 → v14_rsi` lineage and ported models
- [[Model-Components]] — mixers, FFNs, heads, positional encodings inventory
- [[Checkpoint-and-Conversion]] — formats, Key classes, lossless ports
- [[ForgeEngine]] — engine API, `activate()` parameters, invariants
- [[KV-Cache-and-Attention]] — cache strategies, compaction, offload tiers
- [[Decoding]] — speculative/Medusa/EAGLE/UNO, static decode graphs, perf
- [[Quantization]] — int4/int8/fp8, BitNet b1.58, ForgeQuant, IRIFP4
- [[Server-API]] — OpenAI-compatible endpoints, env vars, sessions
- [[Training]] — SFT/GRPO/DPO runners, LoRA, data formats
- [[Evolution-RSI]] — ForgeEvolve/CodeEvolve, proposer flywheel, durability
- [[Self-Play]] — infinite loop, tool registry, discovery DB
- [[FluxLM-and-STRATA]] — non-transformer memory models
- [[XTAL-Rule-Crystallization]] — synthetic-grammar testbed: when transformers memorize vs. learn rules
- [[GUI-and-Tools]] — forge_gui / forge_gui_server / agent tools
- [[Security]] — sandbox, hardening posture, honest residuals
- [[Evaluation-and-Benchmarks]] — eval harnesses + measured numbers
- [[Development]] — tests, CI, lint, commit/agent directives
- [[Scripts-Index]] — the 187 `scripts/` drivers by category
- [[Docs-Index]] — annotated map of `docs/`
- [[Tried-Inventory]] — **every experiment/angle already tried + verdicts**
- [[Known-Issues-and-Roadmap]] — documented gaps + queued work

## Latest: R72 SIFT-RSI loop on Spark (2026-11)

The self-improvement loop now runs end-to-end on `spark_x26_1p7b`:

- **SIFT wired into the loop** — `--ft-sift*` + `--ft-loss-band` pass
  through LoopConfig → sft_train in place of LoRA
- **Held-out eval suite** — `--eval-online` real DBs (GSM8K/MMLU/ARC/
  BoolQ) + `--eval-scale`/`--eval-seed`; 299 tests vs old ~35
- **Overfit fix verified** — replay + loss-band + L2-SP anchor turned
  HELDOUT âˆ’0.071/ADJ âˆ’0.257 into HELDOUT âˆ’0.012/ADJ +0.029 (v7, 275
  tests) — generalization preserved, demoted at the strict gate
- **Prompt cap** — curriculum prompts truncated at 12k tokens (RoPE
  overflow crash fix); per-config chat format (`spark*`/`llama*`/
  forgelm) routes all prompts

Details: [[Spark-SIFT-Research]] R72 section + [[Self-Play]].

Previous: R71 Streamed Intelligence — StreamHead (~10x tok/s), ECQ
codec (3.84 b/param), FisherFold, LoRA-ES, LoopThink (âˆ’6.9% loss);
`docs/design/R71_STREAMED_INTELLIGENCE_DESIGN.md`.

