# FluxLM Channels — Wins and Dead Ends

~25 memory-channel families in `forge/model/flux/`. FluxLM is the
auditable-memory research vehicle; STRATA gets the packed deployment
form. Back to [Tried Inventory](../Tried-Inventory).

## ✅ Live / wins

- **order cells** — orders 3..64 sweep-proven, −69% NLL vs old set;
  orders 1–2 = noise
- **deep/episodic + cert_orders** archives
- **knn bank** — R69/R70 iterations (Triton kernels ~692 tok/s)
- **topic / sem / csem** Hebbian channels
- **gcell / gsyn / gsyn_deep** — TTT-MLP side paths
- **dnet** — iterated delta-rule, provably above linear ceiling
- **r_live** rows, **gen_live** / **gen_recall** (R68)
- **domain lanes** — EXP-6 fix: pool_dom 6.79 < docs-only 6.82
- **FluxBank** cold tier
- **teacher channel** — `teacher_w0=0.6` floor fixes 15M collapse;
  hybrid 4.55 vs Qwen 4.30
- **distill head**
- Hedge/calibration: AdaHedge, hedge_share, discount, cond_hedge,
  sleeping_experts, calib, bloom_admit, write_gate / surprise_gate
- cuda_primary tables

## Dead ends / default-off

| Channel | Result | Verdict |
|---|---|---|
| **rev** (EXP-2 reverse bigram) | rev alone 2.70 vs plain o1 2.50; fights generative direction → cliché decode; sidecar rerank hurts (0.456→0.429) | ❌-leaning, default-off; revisit: prev-k-gram reverse ctx |
| **gv** (EXP-3 1-edit class generalizer) | synth +0.0015, text **+0.015 worse**, ~20× slower eval | ❌-leaning, default-off; revisit: semantic variant classes |
| FluxLM-as-LM (EXP-4 BPE) | 6.692 vs Qwen 4.298 — every aux channel dilutes at 190K tokens | ❌ honest loss → repositioned as memory layer (A6) |
| flux-vs-RAG QA | flux 0.0 vs TF-IDF 1.0 @500 docs; entity-binding broken | ❌ for QA; retrieval/extraction is the gap |
| flux spec decode | bit-exact verified; spec=4 98 vs spec=0 **398 tok/s** — host draft costs > saved passes | 📦 shelved; revisit if decode >10ms/tok or device-side draft |
| Hedge mixture collapse @corpus | h0 0.972/o3 0.982 → recitation of most-recent doc | ❓ open problem, diagnosed |
| knn-QA entity confusion | fact-TYPE-correct, wrong entity (BPE pieces) | partially fixed R70 |

## Division-of-labor rule

New memory/research capability lands in **FluxLM** first; once proven,
its packed form is ported to **STRATA** cells. STRATA does not grow new
research channels.
