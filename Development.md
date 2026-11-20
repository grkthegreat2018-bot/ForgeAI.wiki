# Development

## Build & test

```powershell
# tests (CPU) — GPU tests are marked, run locally on the RTX 5070
$env:PYTHONPATH="D:\windsurf\ForgeAI"
.\venv\Scripts\python.exe -m pytest tests/ --tb=short -q
.\venv\Scripts\python.exe -m pytest tests/ -m "not gpu"   # CPU-only subset

# model load smoke
.\venv\Scripts\python.exe -c "from forge.model_loader import ConfigurableResearchLLM; print('OK')"

# engine load-phase bench (weight I/O + activation)
.\venv\Scripts\python.exe scripts\bench_load_time.py
```

`pyproject.toml`: pytest `testpaths=["tests"]`, markers `slow`/`gpu`/
`integration`. Coverage source: `forge forge_gui forge_gui_server
research`.

## CI (`.github/workflows/ci.yml`)

- **lint**: `ruff check tests/` + `ruff check forge/ scripts/
  --select F821,F823` (undefined-name ratchet — select list expands as
  the lint zoo is cleaned)
- **test-cpu**: ubuntu + py3.13 + CPU torch, `pytest -m "not gpu"`
- No GPU runner — GPU tests stay local.

## Lint / format

Ruff (one tool): line-length 120, py311 target, isort first-party =
`forge`, `forge_gui`, `forge_gui_server`, `research`. Pre-commit config
present (`.pre-commit-config.yaml`).

## Agent operating directives (AGENTS.md, A–H)

| § | Rule |
|---|---|
| A | **Model versioning**: every new preset derives from the immediately preceding one; port-first (lossless key + bit-exact load test) before train-second; no silent regressions; lineage check = max logit diff 0.0 unless documented |
| B | **Confirm-then-fix**: reproduce a found bug, fix it same session, add a test in `tests/unit/` (CPU where possible) |
| C | **R&D is default**: no area is "solved"; baseline + ≥1 novel variation per round; cross-domain combos are highest-value; pivot-don't-quit at 2 failed iterations — shelf in `.devin/scratchpad.md`; record failures like successes |
| D | **VRAM discipline**: always state the budget; past 12 GB → mixed CPU/GPU fallback mandatory (CPUAdamW / CPU KV offload / BitNet int8); quantization is first-class; profile with `torch.cuda.memory_allocated()` — never guess |
| E | **No redundant files**: grep before creating; upgrade existing over `*_v2.py`; canonical path = the one wired into `forge_engine`/`forge_server`/`sft_train` |
| F | **Math + scripts**: every optimization claim needs a number from a script on THIS hardware; smallest test script first; hand-verify small cases; sweep hyperparameters; compare against the right incumbent |
| G | **General**: run suite before done; keep AGENTS.md current in the same session; `.devin/scratchpad.md` for working notes; debate worse premises; batch QA/training-data edits ≤20 lines (IDE crash trigger) |
| H | **Commits**: one logical change per commit; imperative mood, why not what; no amending pushed commits; every commit builds + passes tests |

## Repo conventions

- New code goes in `forge/` — `research/` is legacy-but-live (paths,
  tokenizer cache, persistent_executor sandbox, merge_models, vision,
  port scripts, checkpoints).
- `import ratchet`: `tests/unit/test_research_import_ratchet.py` pins
  forge/`research.*` imports at 61 — shrink-only.
- `use_*` flag sunset policy (`docs/RD_SUNSET_POLICY.md`): beat the
  incumbent within 3 R&D rounds or the flag is deleted.
- Sandbox ACL (`sandbox.json`): `forge/evolution` read_only for
  model-facing tools.
- `.devin/scratchpad.md` — running R&D notes + shelved approaches.

### Navigation layer (2026-11-20)

- `docs/CODEBASE_MAP.md` — task→file routing + package map.
- `.devin/rules/<area>.md` — scoped edit rules per subsystem; check the
  matching file before editing (engine, model_keys, quant_decoding,
  training_selfplay, flux_exp, gui_server, workspace).
- `scripts/README.md` — categorized index of all scripts; regenerate
  with `scripts/build_script_index.py`.
- `.devin/config.json` — machine-readable env/test/hardware facts.

## Benchmarks worth knowing

| Script | Measures |
|---|---|
| `scripts/bench_load_time.py` | full engine load phases (~2.4 s V2) |
| `scripts/bench_weight_io.py` | weight I/O only |
| `scripts/bench_v14.py` | V14-RSI preset |
| `scripts/bench_flux_vs_rag.py` | FluxLM vs TF-IDF RAG QA |
| `scripts/bench_proposer.py` / `bench_lfm3_evolve.py` | proposer paths |
| `scripts/bench_serving.py` | server throughput |
| `scripts/run_external_eval.py` | ARC/HellaSwag/MMLU/GSM8K regression gate (`--compare`) |

## Quick internal numbers (RTX 5070, see [[Decoding]] for details)

Pipelined safetensors 0.49 s vs 3.30 s · engine load ~2.4 s · bucketed
static-graph decode **1258 tok/s** (proposer_mla_moe int4+rotorquant) ·
ForgeQuant fused GEMM 3.96× @M=8 · BreakableCudaGraph 1.7–1.93× ·
sleep/wake L1 ~2–3 s / L2 ~5–10 s.

## Storage topology (measured 2026-11)

| Drive | Device | Transport | Character |
|---|---|---|---|
| C: | AGI 1TB NVMe SSD | NVMe | fast random I/O; ~12 GB free — keep hot small-file caches here |
| D: | WD Elements 2620, 4TB (WDBU6Y0040BBK, VID 1058 PID 2620) | **USB BOT (`USBSTOR`, not UASP)** | **device-managed SMR HDD** (WD40NDZW/WD40EDAZ inside; `fsutil sectorinfo` reports TRIM = WD's SMR tell) |

Measured on D:: sequential ≈ 230 MB/s, per-small-file reads ≈
**38 files/s (0.1 MB/s)** — ~2000× under-utilization on the 596k-file
token cache. Causes: BOT serializes every command (no queue) + SMR
band RMW collapses random writes to <10 MB/s with multi-second stalls
once the CMR cache fills (the observed "10 MB/s" phases).

**Rules for D::** large sequential I/O only — packed single-file
caches (implemented: `DiskTokenCache` packs to one append-only file),
checkpoint writes, datasets. Keep hot random I/O (small-file caches,
pip/HF caches) off it. SMART works through the bridge via SAT
(CrystalDiskInfo / `smartctl -d sat`); WD Drive Utilities is the only
official tool (diagnostics + sleep timer; WD Dashboard does not
support Elements externals). UASP is not user-switchable — the bridge
enumerates as BOT.
