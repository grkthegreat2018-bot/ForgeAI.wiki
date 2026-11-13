# Evaluation & Benchmarks

## Evaluation harnesses (`forge/evaluation/`)

| Harness | What it runs | Status |
|---|---|---|
| `external_eval.py` | ARC-E/C, HellaSwag, MMLU (loglikelihood MC) + GSM8K (greedy) over `data/eval/*.jsonl`; vendored, no lm_eval dep | working (A1) |
| `run_external_eval.py` | script wrapper; `--compare` = regression gate vs `results/external_eval_v2.json` baseline | working |
| `goal_scorer.py` | multi-dim: minimalism, efficiency, diversity, consistency, confidence | working |
| `ckpt_tester.py` / `goal_tasks.py` | checkpoint eval harness + task set | working |
| `scripts/eval_runnable_tasks.py` | 240-task runnable eval: `opc_sft2_tasks.json` — generate fn per task, exec arg/expected tests in a separate process; `--samples N --temp T` for unbiased pass@k | working |
| `forge/self_play/discovery/fast_eval.py` | base-vs-candidate weight-swap eval inside the self-play loop: static + randomized procedural categories + optional online held-out DBs; reports `heldout_q`/`adjacent_q` | working (loop-integrated) |

### Runnable-eval methodology notes

- **Unbiased pass@k** (Chen et al., HumanEval): `pass@k = 1 - C(n-c,k)/C(n,k)`
  over n samples with c passes. The naive `1-(1-p̂)^k` is biased at small n.
  Sample 0 is greedy (deterministic anchor); samples 1..n-1 draw at
  `--temp` (default 0.8, top_p 0.95).
- **Format-vs-solve decomposition**: the judge reports `fn_emitted`
  (did the output contain a callable def) separately from `pass|fn`
  (correctness given emission). On base spark, 139/240 failures were
  `no_fn` — a format/prompt-following failure class, not an algorithmic
  one. Conflating them understates capability.
- **Prompt format is a first-class confounder** (`--prompt-format`):
  base spark, 80 tasks greedy — the minimal `# comment` prompt emitted
  a callable fn on 27.5% of tasks vs **90.0%** for `humaneval`
  (def+docstring completion) — pass@1 8.8% → **27.5%** with pass|fn
  unchanged (~31%). The model could already solve; it just wasn't
  emitting functions. Any checkpoint comparison must fix the format.
- Verdicts: `pass`, `wrong_answer`, `runtime_error`, `compile_error`,
  `name_missing`, `no_fn`, `timeout`, `GENFAIL`.
- Judging runs each task row in a worker subprocess (generated code is
  untrusted, can hang) with a 30s timeout; `--judge-inline` for debug.
- `humaneval`-format completions that cut mid-line at max_new are
  salvaged by dropping trailing lines until the function compiles
  (`eval_runnable_tasks.py`) — 3x pass@1 on truncated outputs.
- fast_eval frees internally-created eval engines post-eval (was leaking
  ~8.7 GB/epoch → OOM), and fresh loads use `auto_activate=False`
  because stacked quant+graphs left 0 MB free → 64-token KV cap.
- 240-task single-sample results: base 12.9%, sft9_fq 2.1%, sft9_ff
  12.5%, sft6_fq 0%, **sft6_ff 16.2%** (FisherFold functional proof).
| `test_model_compare.py`, `reasoning_benchmarks.py`, `livecodebench_eval.py`, `prompt_tests*.py` | old compare/ARC-AGI-2/LCB suites | removed — coverage moved to goal tasks |

Baseline external eval (ForgeLM V2 bf16, audit 2026-10-31):
`arc_easy .51 · arc_challenge .29 · hellaswag .45 · mmlu .33 · gsm8k .02`.

## Measured performance (all internal, RTX 5070 — not externally validated)

| Claim | Value | Source |
|---|---|---|
| Pipelined safetensors load | 0.49 s vs 3.30 s (6.4 GB V2 ckpt; 12.9 vs 1.9 GB/s) | `checkpoint_io.py` |
| Full engine load | ~2.4 s | `bench_load_time.py` |
| Decode (1.2B-class) | eager ~39 / static-graph ~76 / compiled ~107 tok/s | `decoding.py` |
| Decode (proposer_mla_moe int4+rotorquant, bit-identical) | eager ~39 / compiled 598 / **bucketed static-graph 1258 tok/s** | AGENTS.md R66 |
| ForgeQuant fused Triton GEMM | 3.96× @M=8, 2.86× @M=32, 1.70× @M=1 vs dequant+cuBLAS | `forge_quant.py` |
| Qwen MLA-MoE decode | torchao int4 59.7 tok/s (no BCG) / _fq ~41 tok/s (BCG on) | AGENTS.md |
| Spark `_fq` BCG | 62–76 tok/s, ~1.87 GB loaded | AGENTS.md / FAILURE_CATALOG |
| BreakableCudaGraph | 1.70× prefill, 1.93× full capture, 3.8–5.2× faster build vs compile | `graphs/breakable_cuda_graph.py` |
| torch.compile | 1.3–2× decode | `forge_engine_guide.md` |
| PagedEviction | 3020 tok/s LLaMA-1B, +37% vs full | `kv/paged_eviction.py` |
| MTP selfspec | 5.37× vs standard | `decoding.py` |
| suffix_draft | 1.86× repetitive code, bit-identical | AGENTS.md |
| Sleep/wake | L1 ~2–3 s, L2 ~5–10 s | `engine_lifecycle.py` |
| FluxLM ingest | 4.5–7.5K tok/s bulk; 1501 tok/s corpus | audit/CHANGELOG |
| STRATA M1 | ~1700 tok/s predict / ~86 tok/s learn (CPU-eager) | `STRATA_M1_DESIGN.md` |
| V14-RSI | ~108 tok/s bf16 compiled vs 19 eager; path to ~1k | `V14_RSI_DESIGN.md` |

## Memory-floor probe results (2026-11-03)

- Fractional-KV + recompute decode: KV→0 at ~2.3× decode cost
  (bit-exact fp64, argmax-identical ~98–99% fp16).
- Trained weights ~incompressible: byte-entropy 6.29/8 (floor 1.27×).
- Real KV on proposer_mla_moe: entropy ~6.3/8, rank99(K)~64–90/128;
  int8 past-KV argmax-identical E2E.
- Chinchilla coupling: halving loss-excess ≈ ×7.68 params.

## Testing conventions

`tests/unit/` (178 files, CPU) · `tests/integration/` (GPU: cross-thread
engine, e2e generate, quant parity) · `tests/evolution/` (domain +
migration + persistence suites, `run_evolve.py` driver) ·
`tests/fixtures/` · root `conftest.py`. Markers: `slow`, `gpu`,
`integration`. Regression anchors worth knowing:
`test_research_import_ratchet.py` (61-import ratchet),
`test_v14_rsi.py`, `test_lfm3_d1_parity.py`, `test_swa_ring_kv.py`,
`test_share_rope.py`, `test_fused_qkv_gate.py`, `test_conv_widen`,
`test_zero_centered_norm`, `test_sft_tokenizer_namespace.py`,
`test_distill_quant_patch.py`, `test_eval_pool_integrity.py`.
