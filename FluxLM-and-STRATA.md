# FluxLM & STRATA

Two live non-transformer associative-memory families
(`docs/design/STRATA_VS_FLUXLM.md` — audit A12 division of labor).

## FluxLM (`forge/model/flux/`) — the research vehicle

Sparse online associative-memory store repositioned as **a revertible
memory layer, not an LM** — competitive set is agent memory
(mem0/MemGPT/Letta), not transformers.

- `FluxConfig` ~100 knobs over ~25 channel families: suffix-hash order
  cells (orders 3,4,6,8,12,16,24,32,48,64), episodic `deep`, `knn`
  fingerprint bank, Hebbian `topic`/`sem`/`csem`, learned `gcell`/`gsyn`/
  `gsyn_deep`/`dnet` channels, `rev`/`gv`, domain lanes, cold-tier
  `FluxBank`, GPU `cuda_primary` fused paths.
- AdaHedge geometric channel mixture (backoff/recency/fatigue/uni,
  sleeping-experts abstention, `uni_escape`).
- **`FluxJournal` bit-exact undo** + `explain()`/`audit()`/`inspect_cell`
  provenance — the moat (A6).
- `.flux` snapshots; `teach`/`write_counts`/`ingest` tagged writes;
  `revert_tag`/`revert_since`.
- Bulk ingest 4.5–7.5K tok/s. Head-to-head vs TF-IDF RAG baseline:
  `scripts/bench_flux_vs_rag.py`.
- v2 design: `docs/design/FLUXLM_V2_DESIGN.md` — finish `live.py` L0/L1/L2
  tiering, don't resurrect dict tables.
- R69 knn extractive recall: two-stage retrieval + coverage rerank +
  merged-decode lift (`lg += knn_lift * log p_votes` for first
  `knn_lift_steps` tokens). Seen-QA 0.86–0.96, paraphrase 54–80%.
- R68 `gen_live`: incremental consolidate_gen — order cells' recalled
  successor distributions transfer into gen channels; head owns no
  weights (routes mass between existing stores).
- `dnet`: iterated gated delta-rule memory stack — layer-l input is
  `relu(o_{l-1})`, giving iterated content routing; ~0.34 MB for a
  2-layer stack, params seeded never trained; provably exceeds the
  linear ceiling (3/4 vs 2/4 on antipodal-key task).
- `gsyn_deep`: nonlinear online-trained memory channel (2-layer MLP
  `f_theta(k)` → successor fingerprint, surprise-scaled).

## STRATA (`forge/model/strata/`) — the deployment artifact

M1 packed-cell container format; deliberately small CPU-eager reference
(~86 tok/s learn, ~1700 predict). Real content is the format:

- **WEIGHTS** `.strata` — labeled `CellBlock`s of packed 48B cells
  (tag32+meta+8×u32 followers+raw64), log-quant counts, 2-choice cuckoo,
  active/sealed/cold lifecycle, per-block undo arenas, memmap IO.
- **PARAMS** `.iq` — seeded tensors `{seed,shape}`.
- **KNOBS** `.cond` — named scalar overlays.

Design targets (`docs/design/STRATA_M1_DESIGN.md`): ≥800 tok/s live, ~1–3k
predict-only via one CUDA graph, 100+ pages/s ingest.

## The rule going forward

A capability may exist in STRATA only after stabilizing in FluxLM and
being ported as packed cells — nothing is prototyped in STRATA.
Consolidation trigger: if the container ships no consumer `.flux`
snapshots can't serve, fold `blocks/cells/io` into `flux/` as the
packed-cell substrate and retire the package.

## LiveT (`forge/model/live.py` + `ngram_mem.py`)

`LiveSession` wrapper on `ConfigurableResearchLLM`: frozen substrate +
journaled GDN2 states + Titan fast weights + NGramMemory/SuffixMemory
sidecars; ingest/revert/snapshot. See [[Self-Play]] for L1/L2 numbers.
