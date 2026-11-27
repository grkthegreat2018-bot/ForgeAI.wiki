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

## Extended findings — interventions, oscillation, scaffold (v6-v8)

8. **Oscillation, not simple erosion.** Fine-grained relational runs show
   holdout excess swinging 0.54-2.27 on ~1000-step timescales, with
   whole-network mode flips (copy and relational losses moving inversely
   within single 200-step windows). Embedding geometry degrades slowly and
   continuously while behavior flips abruptly — representational collapse
   is gradual, circuit failure is thresholded.
9. **Interference is the engine, not the cost.** PCGrad-style gradient
   deconfliction *destroys* relational generalization entirely (frac-below-
   ceiling 0.00 vs 0.84 baseline) while producing the cleanest copy
   crystallization. Isolating structure-sharing tasks starves the shared
   structure. Design rule: never gradient-deconflict compositional mixtures.
10. **Weight decay is a mode selector.** wd=1.0 extends relational
    generalization (frac 0.99) but copy never crystallizes — decay
    selectively preserves directional/compositional structure while taxing
    precision machinery. The tradeoff is real, not free.
11. **Capacity is a permissive threshold, not a dial.** d32: relational
    generalization extinct. d256: baseline-level. Nothing smooth in between.
12. **Memorization-as-scaffold duality / critical window.** With rule-A
    absent early, relational positions entrench as noise and are never
    recovered even when rule-A later enters. Class geometry must appear
    first (it did, ~800 steps after rule-A entered) before relational
    training signal even exists. Implication: compositional pressure must
    be present *from the start* — simple-first curricula invert the
    correct ordering.
13. **Memory sidecar valve test (inconclusive, noise-bound).** A bigram
    logit-bias sidecar (imperfect, colliding) if anything *helped*
    generalization (frac 0.88 vs 0.39 no-mem, single seed); a collision-
    free large table landed near no-mem. Within-cell variance across 3
    seeds (0.02-0.88 in the same config) dwarfs between-cell effects —
    single-run comparisons in this regime are nearly meaningless; the
    chaotic oscillation dominates. Weak unconfirmed hint: imperfect memory
    scaffolds, complete memory drains.

## Scale bridge — random-init Qwen2 359M (v12qwen, 2026-11)

Same grammar/protocol on a 24-layer Qwen2 architecture (vocab shrunk to
fit grammar; 358.8M params; fp32 master weights, bf16 autocast, batch 64,
grad-ckpt + 8-bit AdamW, torch.compile). The scale-transfer verdict:

- **Crystallization ordering replicates**: memorization first, class
  geometry trailing as byproduct, structural probes dormant until substrate.
- **Phase-transition machinery formation is scale-invariant**: copy
  crystallized 6.4 -> 0.69 excess, onset ~step 4000 (vs tiny ~600-1200 —
  the scale clock runs ~4-6x slower in steps for circuit assembly).
- **Bistable oscillation is scale-invariant — and wilder**: copy collapsed
  back to ceiling twice mid-crystallization (steps 6600, 7400) and
  re-formed within 200-400 steps each time. Repeated dissolution and
  reassembly of a formed circuit, not drift.
- **Interference measured directly in gradient space**: align(A,C) went
  -0.04 -> -0.88 in the endgame — memorization and machinery gradients
  nearly antiparallel, emerging endogenously.
- **Memorization consumes its own scaffold at scale**: class geometry
  peaked mid-run (0.084) then eroded (0.072) and holdout-clustering decayed
  (+0.031 -> +0.011) exactly as memorization deepened — the duality holds.
- **Heldout entities DO join their true class clusters at scale** (positive
  holdout geometry most of the run) — abstraction happens, then erodes.
- **Relational composition never ignited — it went backwards** (excess
  2.1 -> 2.9) as copy won the mode war. Casualty of competition, not
  capacity. Testable prediction: reduced competitive pressure (R-heavier
  mix or scaffold sequencing) should ignite relational composition.
- Negative transfer measurable at scale: heldout rule-A positions get
  *worse than blind* as memorization deepens (excess 2.4 -> 3.0+).

## Engineering lessons (RTX 5070 12GB, Windows/WDDM)

- **WDDM sysmem paging is a silent 10-30x catastrophe**: training at
  reserved>physical VRAM collapses throughput with no error. Symptom:
  seconds/step at trivial utilization; system-wide lag. Fix path that
  worked: gradient checkpointing + 8-bit optimizer moments + bf16 autocast
  with fp32 masters + `torch.compile`. Never run above ~11GB reserved.
- **bf16 master weights silently stall training**: fast initial learning,
  then hard stop when updates shrink below bf16 rounding resolution —
  looks like a physics result, is actually quantization swamping. fp32
  masters + bf16 compute is the correct recipe.
- **Full-parameter gradient probes are memory bombs**: 3 fp32 gradient
  vectors of a 359M model = 4.3GB transient. bf16-cast probe gradients
  before storing.
- Pause/resume checkpointing (weights + optimizer + grammar RNG + step)
  is built into `scripts/exp_xtal.py` via `--ckpt-every` / `--resume`.

## Literature calibration (2026-11 survey)

- Known/prior art: memorization-before-generalization speed asymmetry
  (Bietti 2023, Power 2022, Nanda 2023); knowledge storage/use decoupling
  (Allen-Zhu Physics of LMs 3.1); weight-decay-driven circuit efficiency
  as grokking null model (Varma 2023). CE residual persists post-floor
  (margin maximization) — the strict "gradient dies" framing must be
  stated as *relative* starvation, not zero gradient.
- Strongest novel claims: interference-as-engine causal ablation;
  context-gated multiplexing; memorization-as-scaffold duality; sustained
  bistable oscillation; the unified synthesis.
- Mandatory controls before strong claims: last-layer norm monitoring
  (slingshot artifact), suppression-vs-deletion language (activation
  patching required for "destroyed"), multi-seed everything.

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
venv\Scripts\python.exe scripts\exp_xtal.py --run myrun --steps 8000 --members 64 --ruler
venv\Scripts\python.exe scripts\exp_xtal_read.py --run results/xtal/myrun.jsonl

# scale bridge (random-init Qwen2 359M, ~40 min on RTX 5070):
venv\Scripts\python.exe scripts\exp_xtal.py --run qrun --steps 8000 --batch 64 \
    --members 64 --ruler --arch qwen --grad-ckpt --lr 2e-3 \
    --ckpt-every 500 --resume
```
