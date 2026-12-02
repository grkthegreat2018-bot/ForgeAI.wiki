# Scripts Index

187 drivers in `scripts/` (+ `scripts/sft/`, `scripts/distill/`,
`scripts/_archive/`). Run them with `.\venv\Scripts\python.exe` from the
repo root; `PYTHONPATH=D:\windsurf\ForgeAI`.

## Evolve / RSI campaigns

| Script | Purpose |
|---|---|
| `fn_evolve.py` | evolve ONE target (`--target prefix_hash`/`decode_step`…, `--evals`, `--status-file`, `--eval-log`, `--log-gens`, `--proposer mut|mix|llm|basin|none`, `--proposer-think`, `--proposer-compile`, `--lora-root/--lora-tag`, `--no-eval-pool --workers 1`) |
| `rsi_evolve.py` | full campaign: all targets → SFT export → LoRA hone → next round |
| `evolve_all.py` | evolve-only campaign |
| `evolve_api_sweep.py` / `evolve_math_prog.py` | API / math-prog domains |
| `evolve_watch.py` | live status tail (`--status .devin\run.json`) |
| `scout_loop.py` | scout discovery loop |
| `finetune_proposer.py` | LoRA hone on exported wins (`--mode lora --lora-root --lora-steps --lora-r --lora-alpha`) |
| `show_winners.py` | human review of promoted code |
| `ledger_audit.py` | promotion-ledger audit (`forge_evolve.db`) |
| `auto_targets` | `python -m forge.evolution.auto_targets` regenerates `targets/auto_*.py` |

## Benchmarks (`bench_*`)

`bench_load_time.py` (engine load phases) · `bench_weight_io.py` (I/O
only) · `bench_v14.py` · `bench_flux.py` / `bench_fluxspec.py` /
`bench_flux_vs_rag.py` · `bench_proposer.py` / `bench_lfm3_evolve.py` /
`bench_rocinante.py` · `bench_serving.py` · `bench_port_ab.py` /
`bench_spark_port.py` · `bench_r50_features.py` / `bench_xparam_r50.py` ·
`bench_gate_route.py` · `bench_math_prog.py` · `bench_ov_cpu.py`
(OpenVINO) · `bench_sift.py` (SIFT slice FT probes) ·
`bench_spark_research.py` (prism/es/vocab/hdc/assoc probes) ·
`eval_runnable_tasks.py` (240-task pass@k runnable eval) ·
`run_external_eval.py` (`--compare` regression gate).

## Probes (`probe_*` — information-floor math)

`probe_llm_memory_math.py` (decomp + Chinchilla + softmax rank) ·
`probe_exact_decode_tradeoff.py` (fractional-KV + recompute, bit-exact) ·
`probe_weight_entropy.py` (weights ~incompressible: 6.29/8 byte-entropy) ·
`probe_kv_manifold.py` (real KV entropy/rank) · `probe_apis.py` /
`probe_keyless.py` / `probe_or_free.py` (free API chains) ·
`probe_chat.py` · `probe_lfm3_loops.py` · `overclock_probe.py`.

## Debug (`dbg_*`)

`dbg_batch_vs_single` · `dbg_boot_rows` · `dbg_ckpt_lfm3` /
`dbg_ckpt_lfm3b` · `dbg_evolve_db` · `dbg_fq_vs_fp16` ·
`dbg_func_selfcheck` · `dbg_graph_equality` · `dbg_lfm3_static` ·
`dbg_ov_bridge` · `dbg_pos_t_repro` · `dbg_primewrap` ·
`dbg_proposer_babble` / `dbg_proposer_batch` · `dbg_static_batch_bench` ·
`dbg_static_selfcheck` · `dbg_step_profile` · `dbg_weight_path`.

## Experiments (`exp_*`)

`exp_l1_real.py` (L1 suffix-memory validation) · `exp_l2_consolidate.py`
(L2 sleep-cycle LoRA) · `exp_live_v2.py` · `exp_loop.py` · FluxLM:
`exp_fluxgv` `exp_fluxrev` `exp_fluxscale` `exp_fluxscale_wt` `exp_fluxtok`
· `exp_abshead` `exp_baseline_qwen` `exp_cxl` `exp_decision`
`exp_diffdraft` `exp_dynscale` `exp_matrix` `exp_ncm` `exp_ndp`
`exp_prevtok` `exp_trainless`.

## Ports & checkpoint tools

`port_qwen_mla_moe.py` (GQA→GLA joint-SVD + dense→expert partition) ·
`convert_gguf_forge.py` · `convert_glaive_to_sft.py` ·
`prequant_forge_quant.py` (`--rotate`, `--residual-rank`) ·
`assemble_evolve_ckpt.py` (tokenizer + forge_convert.json onto trained
safetensors) · `truncate_meta_blobs.py` · `dl_qwen7b.py`.

## Port parity / smoke gates

`test_lfm3_port.py` (fp32 max|Δlogit|=3.6e-5) · `test_spark_port.py`
(2.1e-5) · `test_lfm3_d1_parity.py` (0.0 dormant-graft gate) ·
`test_lfm3_engine.py` / `test_lfm3_goals.py` · `check_assets.py`
(pre-flight ckpt/tokenizer) · `check_forgelm_v2_generate.py` /
`check_hermes_w4_generate.py` · `smoke_suffix_draft.py` ·
`smoke_consolidate{,_cegate}.py` · `smoke_r50_features.py` /
`smoke_r50_gpu.py` · `verify_fix_e2e.py`.

## Data generation / distillation

`generate_synthetic_data.py` · `gen_distill_data.py` /
`gen_qwen_distill.py` / `distill_flux.py` / `merge_distill.py` /
`compare_distill250.py` / `filter_distill_semantics.py` ·
`score_teacher_logprobs.py` (teacher→student token map) ·
`gen_edit_sft.py` · `gen_llm_targets.py` · `gen_nontool_sft.py` ·
`gen_spark_sft.py` · `filter_wikipedia.py`.

## Dataset downloads

`download_datasets.py` `download_eval_data.py` `download_fineweb_edu.py`
`download_gaps.py` `download_github_code.py` `download_hf_datasets.py`
`download_long_horizon_datasets.py` `download_openwebmath.py`
`download_stack_v2.py` `download_wikipedia.py`.

## Misc

`ov_proposer_server.py` (OpenVINO proposer endpoint) ·
`pipeline_ctl.py` · `scrape_feed.py` · `train_expert.py` /
`train_flux.py` / `train_v14_heads.py`.

## Research probes (spark RSI)

`bench_spark_genmatrix.py` � decode-mode matrix (plain/BCG/batch/spec; B=32 ~919 tok/s) � `probe_spark_supervision.py` � 25-arm supervision probe (losses, ordering, distill, LR/rank/replay sweeps) � `probe_spark_proposer.py` � proposer-prompt variant probe (solvable-valid rate).

## RSI self-play additions (2026-12-01)

- `scripts/selfplay_bonsai.py` - managed Bonsai/llama-server AZR teacher pipeline: propose-only task-bank building, resumable solve-only batches, external-pool export, `<run>.STOP`, rich attempt logs, and automatic server cleanup. Recommended control settings: `--solver-effort medium --solver-max-tokens 3072`.
- Student consumption: `python -m forge.self_play.infinite_loop --task-source external --external-task-pool <train-pool.json> --training-mode grpo --coding-eval-pool <frozen-eval-pool.json>`; train/eval pools must stay disjoint.