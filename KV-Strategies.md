# KV Strategies — Inventory

Every registered `kv_cache` strategy in `forge/engine/kv_backend.py`, with
honest live/dormant status (AUDIT A2). **Decode-live** means the decode loop
actually invokes the cache's append/get/compaction; **dormant** means the
strategy builds a bookkeeping object the decode loop never calls — kept for
R&D, `info()` reports `decode_live: False`.

## Decode-live (7)

| Strategy | Mechanism |
|---|---|
| `standard` | honest dense default (`PreAllocatedKVCache` is the production cache behind it) |
| `beacon` | importance-scored prefix eviction via `compact_past_kv` |
| `anchor` | anchor-token retention + eviction |
| `metakv` | learned/meta eviction policy |
| `flux` | flux-scored compaction |
| `kvsquared` | KV² selective reconstruction with shared-position multi-layer eviction and zero-forward-pass activation replay |
| `snapkv` | observation-window prefill compaction through `compact_past_kv`, using exact activation-replay attention when available |

Live seam: `compact_past_kv(past_kv)` — compacts `(k, v)` tuple entries only;
dict SSM/conv state passes through untouched.

## Dormant — compression/eviction scorers

| Strategy | Mechanism |
|---|---|
| `snapkv_4bit` | observation-window attention eviction + quantization bookkeeping |
| `kvzip` | KVzip reconstruction scoring |
| `xquant` | cross-layer quantized cache |
| `2bit` | 2-bit KV quantization |
| `rotorquant` | rotated int4/int5/int6 K+V (Triton reader == torch within ~4e-6) |
| `hadamard_int4` | Hadamard-rotated int4 |
| `compressed` | generic compressed cache |
| `hqe_kv` | head-quality eviction |
| `spectral` | spectral-importance eviction |
| `hyquant` | hybrid bit-width |
| `hisparse` | high-sparsity eviction |
| `evo_sparse` | evolved sparse pattern |
| `vegas` | variance-gated scoring |
| `vtoken` | value-token compression |
| `matryoshka` | nested-budget cache |
| `filler` | filler-token-first eviction (semantic, R50-4) |
| `s4r` | state-for-recall hybrid |
| `streaming` | attention-sink streaming |

## Dormant — memory-layout / offload

| Strategy | Mechanism |
|---|---|
| `paged` | vLLM-style paged blocks |
| `paged_eviction` | paged + eviction policy |
| `cpu_offload` | pinned-CPU KV tier |
| `disk_offload` | disk-tier KV |
| `capture` | activation cache — store layer inputs, regenerate K/V via projection on demand (~50% memory in MHA). Composes with `kvsquared`'s `activation_replay_fn` |
| `residual_stream` | exact-memory residual cache |
| `auto_context` | auto-sizing context cache |

## Count honesty

"32 strategies" in older docs oversells: only the 7 live entries affect
decoding. The rest are registered, constructible, info-honest bookkeeping
objects awaiting either engine wiring or a measured reason to promote them.

`kvsquared` promotion detail: normal and chunked prefill install one-shot
activation capture only for prompts that will compact; production
`StandardDecoding` prefill is wired too. Stage-2 queries are
regenerated exactly from captured layer inputs (projection + qk-norm + RoPE
+ scale; no second model forward), shared survivor positions are applied to
all attention layers, and non-attention conv/SSM state passes through.
Capture is pinned-CPU by default (`FORGE_KV2_ACT_CAPTURE=cpu|gpu|off`,
`FORGE_KV2_ACT_MAX_MB`, default 2048MB) and is consumed/freed on first
compaction; later compactions use KeyDiff-only scoring.

Compressed-cache position correctness: physical eviction no longer rewinds
RoPE time. Surviving K tensors carry _forge_logical_len and
_forge_positions; decode increments logical time and repeated compaction
maps physical slots back to original stream positions. Copy retrieval uses
a contiguous-span survivor prior by default (FORGE_KV_SPAN_RADIUS=1,
FORGE_KV_SPAN_ALPHA=1.0). KV2 blends broad reconstruction with terminal
query attention (FORGE_KV2_QUERY_TAIL=1, weight default 0.65).

Sliding-window layers (LFM3: 5 of 11 attention layers, W=256): the decode
SWA mask measures distance in logical stream time through `_forge_positions`
(FORGE_KV_SWA_LOGICAL_MASK=1), and survivor importance is scored by
full-attention layers only (FORGE_KV_SWA_SCORE=exclude; `causal` and
`window` remain as ablations). Faithfully windowed SWA replay looked
"correct" but cost 10-12 needle hits: SWA layers' in-window attention pulls
the shared budget toward tokens the protected tail already covers.

Scoring: replay importance keeps each key's strongest head
(FORGE_KV_HEAD_AGG=max — a shared-survivor analogue of HeadKV/Ada-KV
head-level budgets), and generated-token KeyDiff scores are quantile-mapped
onto the exact attention-mass scale before ranking (FORGE_KV_PROXY_QMAP=1).
The contiguous-span prior measures adjacency in logical stream positions:
after a compaction, physically adjacent survivors can be hundreds of tokens
apart and must not lift each other (fixing this took kvsquared from 13 to
16 of 24 needle cases at 2%/5% budgets).

Lookahead observation (FORGE_KV_LOOKAHEAD=16, default): the first
compaction waits 16 decode steps, and the capture hooks keep the
single-token decode inputs so the first generated tokens' real queries vote
on survivors (an LAQ-style lookahead, but the lookahead tokens are real
output, not discarded pseudo-queries). The prompt-end observation window
attends to the first subtoken of a copied entity; the next queries read its
successors. Peak memory is unchanged (the full prefill cache already
existed). Requests ending inside the window release the capture; an engine
whose decode bypasses the hooks (graph replay) disables lookahead after one
warned request.

Copy-pointer prefetch (FORGE_KV_POINTER=32, default;
FORGE_KV_POINTER_THR=0.05): a DecodeQueryTap keeps the newest decode query
per full-attention layer, and at every compaction the logical forward run
of its strongest non-local attended position is forced into the keep set
(run capped at a third of the budget). Induction heads step the copy
source forward one position per generated token, but static and
observation scores never scored the unread successors, so compaction
evicted them mid-copy — the "sequential forgetting" failure KVFetch
(arXiv:2610.08811) names.

Cold-tier recall (FORGE_KV_COLD=1, default; FORGE_KV_COLD_MB=1024 cap) is
the second half of the temporal channel: every evicted slot goes to a
full-fidelity pinned-host store indexed by logical position (the 4-bit
quantization and frequency-filtered admission of KVFetch are unnecessary
at these lengths — LFM3 attention KV is ~22.5 KB/token, so the 1GB cap
holds ~46k tokens). When the copy pointer's forward run crosses a gap the
hot cache no longer holds, the missing positions are spliced back before
the protected observation tail and recompete in the unchanged selection,
so the total hot size is invariant (iso-budget recall-and-swap).
Survivors are re-sorted by logical position and carry their true
positions; multi-length-group compactions skip recall honestly.

Opt-in ablations: FORGE_KV_SPAN_FORWARD=k (causal
copy-continuation lift for successors of attended tokens) and
FORGE_KV_HEAD_AGG=hnorm|rank.

Needle bench (scripts/bench_kv_needle.py, LFM3 1.7B, seeds 23+31, ctx
1024+2048, depths 0.1/0.5/0.9, budgets 2/5/10%), short passkey, before
lookahead: standard 36/36, snapkv 29/36, kvsquared 25/36. With lookahead the
short answer is written from the uncompressed cache, so long answers are
needed (`--passkey-extra N`): a 20-token passkey went from 0/36 to 8/36
exact hits at lookahead 8; a ~33-token passkey stays 0/36 at every setting
(verbatim copies of a third of the budget are beyond token eviction —
before the copy pointer). With copy-pointer prefetch at the production
default the 16-char passkey needle is 36/36 for BOTH snapkv and kvsquared
through the pure production path at every budget including 2% (seeds
23+31; fair after-lookahead copy fraction 1.000), and the 32-char passkey
goes 18/36 to 23/36 (fair fraction .28/.30 to .88). Re-scoring old
survivors with rolling decode queries was measured and rejected: no gain.
With cold-tier recall added at production defaults the 16-char needle
stays 36/36 for both strategies across seeds 23/31/7/42 and ctx
1024/2048/4096, the 32-char passkey probe reaches 34/36 with the 2%
capacity floor broken. Production 32-char passkey needle (seeds 23+31,
ctx 1024+2048): kvsquared 35/36, snapkv 34/36 — the only failures are
the tightest cell (ctx1024/2%, hot budget 20 tokens vs a ~40-token copy;
pre-lookahead baseline 0/36). Production teacher-forced KL at 2/5/10%
improves further to snapkv 3.08/2.00/1.40, kvsquared 3.14/2.04/1.36
nats.
Teacher-forced fidelity (scripts/bench_kv_fidelity.py, 8 docs x 128
tokens, KL vs standard at 5%/10% budget): snapkv 2.36/1.57, kvsquared
2.37/1.53 nats; scored from step 16 for every variant, lookahead 16 vs 0
lowers 2%/5% KL by 0.16-0.23/0.13 nats and is neutral at 10%. The copy
pointer is not a natural-text tax: 8-doc KL at 2/5/10% budgets, pointer
run 32 vs off — snapkv 3.61/2.35/1.60 vs 3.70/2.38/1.63, kvsquared
3.77/2.32/1.59 vs 3.76/2.41/1.62 nats. Harness evidence on one model, not
a paper-quality claim.
