# Docs Index

Annotated map of `docs/` + key root files.

## Root

| File | Contents |
|---|---|
| `AGENTS.md` | agent directives A–H, canonical layout, per-subsystem notes, preset details, security posture — **read first** |
| `README.md` | layout, quickstart, server env vars, secondary venvs |
| `pyproject.toml` | package `forgeai`, ruff+pytest+coverage config, extras `[gpu] [dev] [serving] [data]` |
| `requirements*.txt` | pinned deps (`_ov` = OpenVINO NPU venv, `_train` = training venv) |
| `sandbox.json` | fs ACL for model-facing tools |
| `ForgeAI_Icon.png` | icon |
| `forge_evolve*.db` | per-domain evolution SQLite DBs (+ `.gens.jsonl`) |

## `docs/` — active

| Doc | Contents |
|---|---|
| `INDEX.md` | doc index (start here) |
| `CHANGELOG.md` | R&D rounds 1–42/43 + FLUX round notes (R68/R69/dnet/gsyn_deep), refactor retrospectives |
| `project_overview.md` | high-level project tour |
| `forge_engine_guide.md` | ForgeEngine source of truth — API, activate() params, invariants, adding techniques |
| `ENGINE_CRITIQUE_DB.md` | living catalogue of engine weaknesses/dead code (127 KB) |
| `ENGINE_IMPROVEMENT_PLAN.md` | improvement plan (research-complete) |
| `COMPETITIVE_AUDIT_2026-10-31.md` | ranked audit: dormant-zoo honesty, external evals, serving gaps |
| `EVOLVE_ROADMAP.md` | shipped/queued evolve work + theory + runbook + durability |
| `evolve_research.md` | web-research digest injected into proposer prompts |
| `ADAPTER_AUTHORING.md` | recipe: preset + key map + forge_convert.json + bit-exact port test |
| `RD_SUNSET_POLICY.md` | `use_*` flags must beat incumbent in ≤3 rounds or die |
| `BUG_LOG.md` | resolved bug log (workflow: `log-bug` skill) |
| `FAILURE_CATALOG.md` | cataloged failure modes (Spark starvation, packed-int4 93 tok/s note…) |
| `WebScrappers.md` | scraping tools reference |

## `docs/` — design documents

| Doc | Subject |
|---|---|
| `V14_RSI_DESIGN.md` | ForgeLM V14-RSI ~2.5B RSI-loop coder |
| `FLUXLM_V2_DESIGN.md` | FluxLM v2: `live.py` L0/L1/L2 tiering |
| `STRATA_M1_DESIGN.md` | STRATA packed-cell container M1 |
| `STRATA_VS_FLUXLM.md` | division of labor + consolidation trigger |
| `LIVET_DESIGN.md` | LiveT journaled live surfaces (GDN2/Titan/NGram) |
| `DIFFUSIONBLOCKS_RESEARCH.md` | DiffusionBlocks research |
| `FFN_RESEARCH.md` | FFN architecture research |
| `GROQ_DISTILLATION_RESEARCH.md` | Groq distillation |
| `RND_PLAN_V8_AND_NOVEL_ARCH.md` | V8 + novel arch plan (57 KB) |
| `Gemini deep research.md` | Gemini research notes |

## `docs/` — critiques

`CODEBASE_CRITIQUE_2026-09-09.md` (25-issue audit → the big refactor) ·
`..._09-10_followup.md` · `..._09-16.md` (second pass).

## `docs/` — R&D round files

`rd_round_32` … `rd_round_49_plan` (gaps: 1–31 in CHANGELOG, 42–43 in
CHANGELOG) · `rd_quant_master_list.md` (quant algorithm master list) ·
`rd_quant_plug_and_play.md` · `rd_round_44_quant` / `rd_round_45_research`
/ `rd_round_45_results` / `rd_round_46_results` / `rd_round_47_results` /
`rd_round_48_results` (quant rounds 44–48) · `rd_round_40`/`41`/`49`
larger plans.

## `docs/research/`

Long-form research notes: component atlas, technique survey,
key-mapping/novelty audits, ideation docs.
