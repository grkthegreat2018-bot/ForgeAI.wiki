# EXP-XTAL: Rule Crystallization — Memorization vs. Machinery

A controlled synthetic-grammar testbed for measuring *when transformers learn
per-token lookup tables vs. class-based rule machinery*, run on tiny
`ConfigurableResearchLLM` models (~0.87M params, d64/L4). Code:
`forge/exp/xtal_grammar.py`, `forge/exp/xtal_probe.py`,
`scripts/exp_xtal.py`, `scripts/probe_xtal_readout.py`. Curves in
`results/xtal/*.jsonl`.

## Setup

- V=256 vocabulary; 8 latent classes x configurable members/class (m8 = 64
  items, m64 = 512 items).
- Tagged chunk types: noise, ruleA (agree chains — successor class is a fixed
  function of trigger class), ruleB (rare pattern), ruleC (copy — genuinely
  non-memorizable), ruleD (class-copy), ruleR (relational pairwise class
  composition — lookup surface grows *quadratically* in members).
- Holdout members: appear as chain-terminating successors (class-revealing)
  but never as triggers. Correct prediction for them requires genuine class
  computation, not lookup.
- Metrics: per-rule excess-over-floor loss, gradient cosine alignment between
  rule groups, embedding class geometry, per-layer linear readout probes.

## Findings (2026-11)

1. **Memorization is a first-mover absorbing equilibrium.** Lookup-shaped
   rules crystallize by step ~50-250; copy (non-memorizable) takes 10-20x
   longer. Once lookup hits floor loss the gradient dies — error is the only
   fuel — so no residual signal remains to fund rule machinery.
2. **Geometry/usage decoupling.** Input embeddings cluster by latent class
   purely as a byproduct (even for never-triggered holdout members:
   own-class cosine 0.42-0.48 vs train 0.51-0.61) — but the readout never
   uses it. Heldout-trigger loss flat at ceiling in every condition.
3. **Depth-wise destruction of class information.** Per-layer probes at
   holdout triggers: embed 1.000, L1 0.989, L2 0.338, L3 0.345, L4 0.091
   (chance 0.125). Class info enters perfectly and is *actively scrambled*
   with depth by the memorized circuit — it is noise to lookup, and noise
   gets filtered.
4. **Context-gated mode multiplexing.** Same network, same weights: in
   rule-D contexts class info is assembled with depth (0.097 -> 1.000 at
   L4 — extraction machinery photographed mid-operation); in rule-A contexts
   it is erased (1.000 -> 0.143). The mode boundary is economic, not
   architectural: structure is preserved only where the loss pays for it.
5. **Paid-for machinery generalizes distributionally.** Rule-D evaluation
   with never-trained holdout tokens dropped 4.8 -> 2.27 (floor 2.08) —
   impossible for lookup. Rule-A holdout never moved: modes do not
   cross-recruit even when suitable machinery exists in the same network.
6. **Generalization erosion.** After step ~2400 the holdout-token rule-D
   loss drifted upward (2.27 -> 2.50 oscillating) while train loss stayed
   flat — memorization overlays the machinery invisibly. Only holdout
   probes see it. The lookup attractor never sleeps.
7. **The rule-formation threshold is lookup feasibility (v5, relational).**
   Rule-R pairwise composition: m8 lookup surface = 4,096 token-pairs
   (memorizable) — holdout excess stuck at ceiling (~1.96 vs blind-ceiling
   2.08). m64 surface = 262,144 pairs (infeasible) — the network is forced
   into class-composition machinery and holdout excess fell to 1.19 by step
   6000 (well below ceiling), then partially eroded to 1.59 by 8000 —
   replicating the erosion signature. Copy damage at m64 (xs 0.15 vs 0.07)
   shows capacity competition is real but secondary.

## Implications for training-data design

- *Geometry forms for free; usage must be paid for with residual gradient.*
- The art of data design is the art of never letting lookup complete:
  relational/compositional structure, large entity vocabularies, and
  context-dependent targets keep per-position error alive, which is the
  only funding rule machinery ever receives.
- Memorization pressure persists after machinery forms — long training on
  completable surfaces can silently erode compositional generalization
  while every train metric improves. Holdout-probe monitoring is necessary.

## Reproduce

```powershell
$env:PYTHONPATH="D:\windsurf\ForgeAI"
venv\Scripts\python.exe scripts\exp_xtal.py --run myrun --steps 8000 --members 64 --rule-r
venv\Scripts\python.exe scripts\exp_xtal_read.py --run results/xtal/myrun.jsonl
```
