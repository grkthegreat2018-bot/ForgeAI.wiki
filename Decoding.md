# Decoding

`forge/engine/decoding.py` `build_decoding()` — unknown names raise
`ActivationError` (never silently `standard`). No beam strategy
registered (beam exists only in `test_time_scaling.py`).

## Strategy registry

| Strategy | Mechanism | Status / claim |
|---|---|---|
| `standard` | autoregressive w/ KV; static-graph replay path; EOS/stop/degen checks; suffix-mem + compaction hooks | live; comment: eager ~39 / static-graph ~76 / compiled ~107 tok/s |
| `speculative` / `external_draft_speculative` | draft proposes, target verifies in one pass; `confidence_tau` truncation; KV rollback + recurrent repair | live |
| `ngram_speculative` | n-gram lookup draft, no second model | live |
| `suffix_draft` | SuffixMemory sidecar IS the draft (`SuffixDraftModel` shim, `ngram_mem.py`); zero-VRAM | 1.86× repetitive code, bit-identical greedy; `confidence_tau=0.3` REQUIRED |
| `medusa` | parallel heads predict t+1…t+4 (`decoding/medusa.py`, `MedusaTrainer`) | doc: 2–3× |
| `dspark` | semi-AR: parallel heads + GRU bias + confidence head + hw-aware verify len (`decoding/dspark.py`, arXiv 2607.05147) | wired, ~3× |
| `eagle3` | feature-level draft on low/mid/high hiddens, fused 3d→d, dynamic draft tree (`decoding/eagle.py`) | doc: 3–5× |
| `mtp_selfspec` | checkpoint MTP heads; OpenSet-style measured adaptive depth (`forge/decoding/spec_adapt.py`) chooses 0..k per round; verification still decides output | adaptive controller live; prior fixed-depth comment: 5.37× on RTX 5070 + LFM2.5-1.2B |
| `self_speculative_sparse` | same model drafts w/ sparse attn, full-verify | live |
| `specbound` | early-exit draft + full-model verify; greedy bit-identity | wired |
| `dola` | early-vs-final layer logit contrast | live |
| `batched` (`batched_decoding.py`) | GEMV→GEMM multi-prompt, per-seq sampling | comment: 3–5× @1.2B |
| `uno` (`decoding/uno.py`) | Psi-Spec block decoding, pluggable proposer (default Ngram), entropy-bounded stop, greedy bit-exact | wired |

Supporting modules: `adaptive_speculative.py` (n-gram+EAGLE-3, up to 4.9×
code), `suffix_decoding.py` (incremental bounded suffix trie with exact
frequency voting and recency tie-breaks, 1.5–2× repetitive),
`peagle.py` (1.05–1.69× over EAGLE-3), `megakernel.py` (whole-step graph +
max-autotune, 1.5–3× launch-bound), `lookahead_gate.py` (2.6–7.9× block
acceptance), `mtp.py` (`MTPHead`/`MTPTrainer`, MTP-D distill),
`acceptance_losses.py` (EAL/WTV), `edit_decode.py` (CopySpan driver).

## OpenSet adaptive depth + draft-vocabulary policy

`spec_adapt.py` ports openset-llm patch 0005: sliding-window chain
acceptance with a Beta prior, per-depth wall-clock EMA, linear cost
extrapolation for unseen depths, hysteresis, and neighbour exploration.
Depth 0 is a valid one-token target step. Knobs: `FORGE_SPEC_ADAPT` (0
disables), `_MIN`, `_KAPPA`, `_W`, `_HYST`, `_EXPLORE`, `_ANCHOR`.

The measured controller is enabled by default only for zero-draft-cost
`mtp_selfspec`. `self_speculative_sparse` and `specbound` can use it with
`FORGE_SPEC_ADAPT=1` or constructor `adaptive_depth=True`; otherwise they
keep their historical fixed/bound adaptation.

`mtp_selfspec` also supports X1-style restricted draft vocabularies:
pass `draft_vocab` to `MTPSelfSpecDecoding` or point
`FORGE_SPEC_DRAFT_VOCAB` at a JSON list / `{"token_ids": [...]}` file.
When more than 20% of the most recent 64 committed tokens are outside
that list, the restriction falls back for the round. Verification is
always unrestricted, so output remains verification-decided.

## OpenSet X2 serial prefill (partial)

`FORGE_X2_SERIAL_PREFILL=1` (or `LLAMA_X2_SERIAL_PREFILL=1`) makes
`BatchedDecoding` prefill each stream as an isolated batch-1 forward and
then left-pack the resulting attention K/V into the shared decode batch.
This preserves isolated-prefill semantics when prompts share a decode
window. It currently supports pure `GroupedQueryAttention` models only;
conv/SSM/KDA/GDN2 recurrent-state models fail loudly in this mode.
Static-KV CUDA graph prefill is bypassed, and decode still uses normal
batched PyTorch kernels — this is a semantic isolation port, not a claim of
OpenSet's exact AVX multistream byte equivalence or a throughput win.


## Spec-KV rollback invariant

All spec strategies roll back via shared `_spec_snapshot` /
`_spec_truncate` / `_spec_repair`: verify failures replay the committed
recurrent context against the pre-verify cache. New spec strategies must
reuse these helpers.

## The flagship perf path (R66)

`PreAllocatedKVCache` `pos_t` mode + per-bucket `BreakableCudaGraph`
replay — see [[KV-Cache-and-Attention]].

| Path | tok/s (proposer_mla_moe, int4+rotorquant, 256-tok decode, bit-identical) |
|---|---|
| eager KV | ~39 |
| compiled functional | 598 |
| **bucketed static graph** | **1258 (2.1× vs compiled)** |

## Suffix-draft contract

`enable_suffix_memory()` FIRST → `activate(decoding="suffix_draft")` →
builds `ExternalDraftSpeculativeDecoding` on the shim. The spec loop feeds
`suffix_mem` (prompt at prefill, `feed_one` per committed token) so
`mem._tail` is the committed-context source of truth. Check
`spec_report()['accept_rate']` before crediting speedups — at
accept_rate≈0 the gain is amortized Python overhead (2 commits/round),
not acceptance.

## Sampling

One pipeline everywhere (`_sample_next_token`): rep-penalty → temp → DRY
→ min-p → min-k → top-k → top-p → multinomial or seeded SplitMix64 draw.
`SamplingParams`: `max_new_tokens, temperature, top_p, top_k,
repetition_penalty, min_p, min_k, dry_*, stop, mem_bias, suffix_gate,
seed, loop_detect`.

## CUDA-graph acceleration modes

`acceleration=`: `cuda_graph`, `airllm_streaming`, `megakernel`,
`flex_decoding`. Plus graph family in `forge/engine/graphs/`:
`breakable_cuda_graph.py` (1.70× prefill / 1.93× full, 3.8–5.2× faster
build vs compile), `block_fusion.py`, `compile_autotune.py`, `foundry.py`
(template graph, 10× startup). Legacy `acceleration="cuda_graph"` was
silently wrong → retired to BreakableCudaGraph.

## Lookahead decode (FORGE_LOOKAHEAD) — R71/B6

`forge/engine/lookahead_decode.py`: training-free parallel decode —
find the most recent w-gram in the context, draft its continuation, and
verify all draft positions in ONE batched forward (memory-bound cost ~
one token). Longest verified prefix is kept; the correction token falls
out of the verify logits for free. Lossless by construction: acceptance
is penalized-argmax equality, so output equals standard greedy token for
token (rep-penalty window is generated-only last-64, eos-append-then-
stop, degenerate guard x8/<40%-unique-in-20 — all mirror decoding.py).

Enable: `FORGE_LOOKAHEAD=k[,w]` (default k=8 draft tokens, w=3-gram).
Greedy only (temperature==0, no stop strings); `airllm_streaming` takes
precedence when both could apply. Adaptive cooldown/backoff caps the
loss on non-repetitive text.

Measured on spark_x26_1p7b (RTX 5070, bf16, 96-token gen vs
StandardDecoding):

| prompt type | speedup | match |
|---|---|---|
| code (reverse_words, quicksort) | 2.2-2.4x | exact |
| technical explanation (hash map, TCP/UDP) | 0.85-1.0x | exact |
| short answers hitting degenerate guard | ~1.0x | exact |

Caveat: batched verify can flip a bf16 near-tie vs single-token
forwards (same caveat as any speculative scheme) — only observed at
degenerate-output tails where both paths are already garbage.
