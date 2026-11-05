# Reverted Promotions & External Postmortems

Back to [Tried Inventory](../Tried-Inventory).

## Evolution promotions — kept (validated)

- MTP `n_heads=4`, `w=0.495`
- PEAGLE `n_draft=7`
- BatchQueue 52ms window / max 15
- SFT `accum=5` + int4 gradient compression
- AirMoE `lfu` + disk cache 4096
- CREATIVE_SAMPLING (T=1.98, top-p=0.989, top-k=69)
- W8A8 `α=0.999`
- PagedEvictKV page=64/LRU
- `aux_loss=1e-8`
- CheckpointRecompute `block=512`
- FocalLoss `γ=4.93`

## Reverted (synthetic-metric artifacts)

Each produced a scoring fix:

- **MoE top_k=1** — synthetic score rewarded trivial routing; removed
  ensemble diversity.
- **RoPE θ=10M** — metric rewarded angle diversity, not attention
  quality.
- **warmup=0** — synthetic AUC ignored training stability.
- **label-smoothing 0.29** — metric rewarded gradient magnitude, not
  quality.
- **Timing-luck wins** (quantize_4bit −55%, top_p_probs −11%) —
  median-not-mean scoring fix followed.

**Rule**: never treat a synthetic evolution metric as proof of real
improvement — validate promoted settings against actual behavior before
keeping them.

## External-technique postmortems (failure catalog)

Dead ends learned from others' published failures, and what each
salvaged for us:

- **Unverified online writes** (Tay, BlenderBot 3) → admission-gated
  writes = our L1 surprise-gate.
- **TTT layers**: deep-MLP inner loop IO-bound; linear TTT ≈ GDN2
  already; ParaTTT 32× noted for future.
- **RWKV bounded recall** → justifies exact-store backup (NGramMemory).
- **Imitation learning** (ICLR'24, Alpaca-clones): mimics style not
  factuality → argument for verified teacher_logp pipeline.
- **Sky-T1 warning**: small models loop on long-CoT → never-loops
  `loop_detect` prerequisite.
- **ROME/MEMIT + RippleEdits**: edits break related facts; in-context
  baseline beat every editing method → facts live in context/state,
  editing only for defect repair.
- **Hyena→pure-SSM lesson**: hybrids (conv/SSM + real attention) win —
  already our stack.
- **KAN**: dead (1.36–100× slower). **MoE upcycling**: strictly worse at
  single-GPU scale — MoE must be native. **Prefix/prompt-tuning,
  hypernetworks**: lost to LoRA family. **PETALS**: latency killed it.
- **Galactica / OPT-175B / Falcon / BLOOM / BabyLM**: grounding,
  instability, curation>scale, cramming teaches grammar not knowledge
  → bootstrap via distill/port, never from-scratch.
- **Diffusion LMs**: declared dead, revived (Mercury ~1000tps, LLaDA) —
  watch as speed wildcard.
