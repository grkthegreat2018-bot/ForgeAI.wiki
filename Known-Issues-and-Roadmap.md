# Known Issues & Roadmap

## Known issues (documented, unfixed)

| Issue | Detail |
|---|---|
| `<tool_call:` colon emission | model emits marker with colon; parser compensates (qwen_adapter) |
| WANDA pruning | not implemented (BitNet/FP8/NVFP4 are the live paths) |
| SFT anti-regression | L2-SP shipped (`--anchor` + `--l2-lambda`, layer-scaled λ; `--sfa-alpha` periodic anchor-pull); token reweighting = `--loss-band` culling |
| fastsafetensors | broken on this Windows box (missing cudart/DirectStorage DLLs) — pipelined loader is the fast path |
| `sft_train --distill` | flag parsed, one path stubbed (see [[Training]]) |
| V12 PIT head | `use_pit` + `use_kronecker_embed` elif-chain → PIT head init skipped |
| `attn_type`/`ffn_type` comments | stale — builders support more values than documented |
| Vision (V11) | SigLIP2 fields + `research/vision/` exist, no preset enables it |
| Dormant strategy zoo | most KV strategies registry-only (`decode_live: False`); audit recommends wire-or-cull |
| Eval-pool orphans | eval workers can survive `taskkill /F` (daemon cleanup only on exceptions) |
| Loop RAM-guard | 90% RAM guard silently zeroes epochs when zombie `python.exe` procs hold ~20 GB — orphaned `infinite_loop` children (~10 GB) survive killed runs; check on repeat failures |
| AGENTS.md `hybrid_offload.py` | the file lives at `forge/training/optim/hybrid_offload.py`; `ModelLoader.hybrid_offload` is a separate per-layer split |
| D: drive is SMR + USB-BOT | WD Elements 2620 = device-managed SMR (WD40NDZW inside) on `USBSTOR` (no UASP, no cmd queue) — sequential ~230 MB/s but small-file I/O ~38 files/s and random writes collapse <10 MB/s when the CMR cache fills. Mitigation: packed single-file token cache (shipped); keep random I/O on C: (see [[Development]] storage topology) |

## Queued / in-flight (`docs/EVOLVE_ROADMAP.md`)

**Steal-first remainder**: randomized bench inputs (reward-hack armor) ·
API-teacher ensemble proposals over the `forge/distillation` free-tier
pool (single-endpoint `api` proposer shipped — see [[Evolution-RSI]]) ·
code-fragment archive.

**Quant/proposer path**: GemLite+HQQ proposer (research's winner for
B=8–32 decode) · Hadamard-rotation ForgeQuant variant · LFM3 vs
Qwen2.5-Coder-1.5B A/B harness · fresh Tavily key.

**Training speed**: implement `sft_train --distill` (top-50 chunked-KL —
unlocks >200M warm-start+KD in ≤2h) · ~124M modded-stack 2h sprint
(modded + muon_sf + chunked CE) · Inheritune-style warm-start.

**Audit queue**: hygiene top-10 (two quant packages, two decoding roots,
novel_quant versioned siblings, code_evolve 2.7k→split, vendored ckpt
dirs inside `forge/evolution/`) · eval-pool orphan Job-object watcher ·
LLM-judge second score channel · `prequant_forge_quant` AWQ/GPTQ-style
activation-aware rounding · LoftQ/QA-LoRA init · remaining ~10 LoRA
hone plans · expand auto-target coverage · watch `SEARCH:` adoption.

## Sunset policy

`use_*` flags must beat the incumbent within 3 R&D rounds or get deleted
(`docs/RD_SUNSET_POLICY.md`) — the codebase's answer to flag rot.

## Strategy baseline obligations

New work must beat the right incumbent (AGENTS.md §F): KV schemes vs
`s4r`, optimizers vs `muon_sf_plain` (V3) / `cpu_offload` (V4), not
strawmen. Reverted-promotion examples live in [[Evolution-RSI]].
