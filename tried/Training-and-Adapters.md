# Training, Adapters & Optimizers — History

Back to [[Tried-Inventory]]. Current-state reference:
[[Training]], [[Evolution-RSI]].

## Adapters (R38, all shipped)

LoRA · BitNet-LoRA · DLoRA · DoRA · PiSSA · AdaLoRA · rsLoRA ·
**ForgeAdapter** (novel entropy-routed fusion) — 69 tests.

**Hard finding**: LoRA r=32 for proposer capability = dead end
(3 adapters ~4% valid — capability needs full-FT or distill, not PEFT).

## Optimizers

- `muon_sf` family (V3 baseline — the reference to beat)
- CPUAdamW / `hybrid_offload` (V4)
- bitsandbytes 8/4-bit
- fp8_training
- R20 nvme_muon_4bit
- TernaryOptimizer
- grad_compression=int4 (evolution-promoted, validated)

## RL / post-training

GRPO (+MC/SC/OM variants, ACR monitoring) · DPO · KTO · RLVR ·
CISPO+ETR (R49). On file: DAPO deltas recommended; ORPO/KTO fit 12 GB
better than DPO (frozen ref ~6 GB).

## Landed fixes — do not regress

- **RSI fake chat-format** — nonexistent tokens were being trained.
- **Reasoning-comments-in-data** — lesson recorded in distill pipeline.
- **51%-poisoned v1 teacher rows** — `qwen_distill` adapter deleted;
  full-FT v5 reached ~19.2% valid vs base 0%.
- **Inert-adapter placebo** — `blocks.N.attn.*` key convention mismatch
  meant trained adapters never loaded; now a load-time check.
- **Distill corpus plateau** — broken only by LLM-goal diversity
  (26→137 targets → 34.3% valid).
- **Consolidation on packed `_fq` ckpts** — post_ce > pre_ce instability
  observed, uninvestigated — don't consolidate packed checkpoints until
  diagnosed.
- **L2 LoRA consolidation** — replay + selected LRs retain facts;
  control-set drift is a concern.
- **sft1 fused-QKV dead-adapter collapse (2026-11-05, `56e0437`/`d003e24`)** —
  LoRA on `q/k/v_proj` attached to modules the fused `qkv_proj` forward
  never calls → `lora_B` stayed zero; BitNet-everywhere made the live
  adapters learn *ternary-error compensation*; boundary-blind packing
  held loss ~10. Merged model emitted fence/tool-call soup (0% valid).
  Fix: target `qkv_proj` (delta applied pre-split, merge mirrors back),
  `--no-bitnet-everywhere` for SFT on fp models, `--no-pack-sequences`.
  sft2 with the fixed recipe: loss 1.04 at step 1, clean fenced output,
  50% valid with code in all 12 proposer outputs.
