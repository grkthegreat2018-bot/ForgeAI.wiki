# EXP-1 Surfaces — Architecture Experiments

Controlled experiments on the Qwen2.5-0.5B test bed
(`forge/exp/`, probe scripts `scripts/exp_*.py`). EXP-1 established the
methodology: zero-init-gate grafts verified lossless, tiny aux-training
runs, frozen-model measurements. Back to [Tried Inventory](../Tried-Inventory).

| Experiment | Mechanism | Result | Verdict |
|---|---|---|---|
| Quant matrix (`exp_matrix`) | all decode×KV×quant modes @0.5B | nvfp4 62.4 → w8a8 22.6 tok/s vs bf16 68–81; kernel-launch bound | ❌ for speed at 0.5B — quant only for memory |
| `exp_trainless` | Titan+NGram fast-weights on frozen model | verbatim +0.40–0.49 NLL gain; held-out +0.014–0.018 | ✅ verbatim real; held-out marginal |
| `exp_loop` | recurrent-depth LoopGates | untrained: 2.99→5.82 NLL @8it; gate-trained 3.035 vs 3.118 | ❌ untrained looping — needs training |
| `exp_ncm` | CfC neural-circuit side-paths | trains to 0.004, eval +4.39 NLL catastrophic overfit | ❌ at 6-doc scale |
| `exp_diffdraft` | diffusion vs Medusa draft heads | diffusion accept 3–8%, medusa 15–28%; both <1 tok/fwd | ❌ net-negative on frozen small model |
| `exp_dynscale` | HeadGate EMA + EarlyExit + DiagTemp | ~15% head slack exists; Python gating 57–72 vs 86 tok/s | ❌ Python-level gating overhead > savings; DiagTemp rescues +0.139 NLL (shipped as knob) |
| `exp_abshead` | LatentThoughtHead predicts h_{t+4} | cos 0.668 vs 0.616 persistence (real signal); inject −0.0004 wash | ❌ frozen lm_head can't exploit |
| `exp_ndp` | split online-softmax attention (host far-KV partials) | exact to bf16; wins only T_far=4k, loses at 16k | 📦 revisit: retrieve-subset + NDP only |
| `exp_decision` | CONTINUE/THINK/STOP/VERIFY head | acc 0.54, ~14% overhead | ❌/💤 marginal |
| `exp_prevtok` | tied-embed PrevTokenHead + rerank decoder | prev_top1 0.531; **rerank dNLL −3.26 @~1.016 fwd/tok** — near-free self-correction; **prev-token info lives in EARLY layers** | ✅ best EXP-1 finding |
| `exp_cxl` | tiered KV (GPU hot + pinned CPU) | flat 12.6MB @8K (8× saving), bit-exact, −52% speed | ✅ capacity feature, not speed |
| `batched+snapkv` | combo anomaly | 21.6 tok/s vs ~80 | ❓ unresolved anomaly |

## Cross-cutting EXP-1 lessons

- Zero-init-gate grafts verified lossless everywhere — the pattern works.
- fp32-aux dtype traps on bf16 models — aux heads must match dtype.
- ~6-doc aux training overfits catastrophically (ncm: train 0.004,
  eval +4.39).
- NGramMemory dense rows OOM at 151936 vocab — sparse/hash required.
- Any Python-per-token hook costs ~20–30% decode throughput at this
  scale — a mechanism must beat that to pay for itself.
