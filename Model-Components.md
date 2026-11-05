# Model Components

Component inventory for `ConfigurableResearchLLM`
(`forge/model/llm.py` + `forge/model/layers.py` + `forge/keys/`).
Blocks are assembled by `ModularBlock` from the `layer_types` /
`attn_type` / `ffn_type` vocabulary in `forge/config.py`.

## Sequence mixers

| Mixer | Class / file | Config | Notes |
|---|---|---|---|
| GQA | `layers.py` attention | `layer_types="attention"`, `attn_type="gqa"` | sliding-window + out-gate + partial-RoPE options |
| GLA | `keys/attention/gla_key.py` | `attn_type="gla"` | gated linear attention, latent d_c; decoupled RoPE split |
| GTA | `GroupedTiedAttention` (`gta_key.py`) | `attn_type="gta"` | ties V=K at init (lossless), halves KV; arXiv 2505.21487 |
| Differential | `DifferentialAttention` (`differential_attn_key.py`) | `attn_type="diff"` | dual-softmax subtraction (Diff-Transformer) |
| Mamba-2 (S6) | `MambaLayer` (`keys/architecture/mamba_probe.py`) | `"mamba"/"ssm"` | pure-PyTorch selective scan, Jamba dt/B/C norms |
| Mamba-3 | `Mamba3Block` (`forge/engine/mamba3.py`) | `ssm_type="mamba3"` | complex states, MIMO, exp-trapezoidal discretization |
| Double-gated conv | `DoubleGatedConvLayer` (`layers.py`) | `"conv"/"liquid"` | LFM2-exact gated depthwise conv, O(1) state |
| KDA | `KDALayer` (`kda_key.py`) | `use_kda` side-path | gated DeltaNet `S_t=Diag(a)S+b·k(v−…)ᵀ`, fixed state, no KV |
| GDN2 | `GDN2Layer` (`gdn2_key.py`) | `use_gdn2` side-path | decoupled erase/write gates — strict KDA superset; `gdn2_layers` subset |
| ForgeHybrid | `ModularBlock._forge_hybrid_ssm` | `use_forge_hybrid` | per-block SSM routing w/ sink-norm signal |
| CSA | `CSAAttention` (`csa_key.py`) | `attention_pattern="csa"` | top-k position selection |
| QSA | `QSALayer` (`qsa_key.py`) | `use_qsa` | Qwen sparse attention, top-k blocks |

KDA/GDN2 use `forge/keys/attention/fla_delta.py` chunked DPLR Triton
kernels on CUDA (`fla==0.4.2` pin — 0.6.x needs `gluon`, absent in
triton-windows) with eager fallback.

### Auxiliary per-block modules (grafted, zero/gate-init)

`TitanMemory` (gated fast-weight memory; solvers `gd`/`cg`/`solve`),
`AttnResModule` (cross-layer retrieval), `MHCModule` (manifold
hyper-connections), `ModRouter` (mixture-of-depths skipping),
`GatedResidualLayer`, `ValueResidual` (V₀ resformer), `LearnedSink`,
`HyperloopKey` (looped shared blocks), `LisaKey` (cross-layer Q/K sharing),
`NGramEmbeddingLayer` (host n-gram table), `OutRo` (sink-aware mask).

## FFN variants

| `ffn_type` / `ffn_compression` | Class | Ratio / notes |
|---|---|---|
| `swiglu` | `SwiGLUFFN` | default; GPT-OSS clamp; Triton fused act |
| `geglu` | `SwiGLUFFN(act_mode="gelu")` | Spark-X2.6 |
| `use_moe` | `MoELayer` (`forge/moe/moe.py`) | N routed + shared expert (DSv3); `switch`/`aux_free` routers; `dense_bypass` exact at init; expert tying; BitNet experts option |
| `monarch` | `MonarchSwiGLUFFN` | block-diag L·R·P ≈70% cut |
| `kron` | `KroneckerSwiGLUFFN` | A⊗B ≈71% |
| `tt` | `TTSwiGLUFFN` | tensor-train rank |
| `nlrq` | `NLRQSwiGLUFFN` | SVD rank + quant factors + INT4 residual ≈12.8× |
| (opt) | `HashedNLRQ`, `SmoothSwiGLUFFN` | hashed NLRQ ≈50–100×; per-channel gate norm for FP8 |

## Embedding / LM head

`nn.Embedding`+tied head (default), untied (Jamba V2 / Llama-3.1),
`FactorizedEmbedding`+`FactorizedLMHead` (ALBERT-style SVD),
`KroneckerEmbedding` (byte-level), `PITEmbedding`/`PITLMHead`
(pseudo-inverse tying), `BitNetEmbedding` (ternary QAT).

## Positional encodings

- Standard `RotaryEmbedding` + YaRN + llama3 scaling (`rope_scaling` dict)
- `LeRoPE`/`AdaRoPE` learnable variants (`rope_variant`)
- Partial rotary: `partial_rotary_factor` + `partial_rotary_mode`
  (`zero_tail` for LFM3, `slice` for Spark/GPT-NeoX)
- No-RoPE (`use_rope=False`, Jamba V2), GLA decoupled split, `share_rope`
- `attn_scale` fixed-scale option

## Output + auxiliary heads

| Head | Flag | Notes |
|---|---|---|
| LM head | — | tied/untied/PIT/factorized/BitNet int8 buffer |
| MTP | `use_mtp` | `mtp_n_heads` shared-trunk zero-init heads; `mtp_adapter_heads` = d→d adapters sharing tied vocab head; aux loss weights |
| CopySpan | `use_edit_head` | `<copy>` op → (start,end) pointer over source hiddens |
| Verifier | `use_verifier_head` | scalar P(pass), BT-trained |
| Medusa / DSpark / EAGLE-3 / P-EAGLE | decoding | see [[Decoding]] |

Norms: `use_embed_norm`, `use_final_norm`, `use_sandwich_norm` +
`sandwich_norm_mode` (`pre_residual`/`post_residual`), `zero_centered_norm`,
`use_qk_norm`. Conditioning: `AdaLNZero` (DiT-style `cond_dim`).

## Known accuracy caveats

- V12 enables `use_kronecker_embed` AND `use_pit`, but embed dispatch is
  elif-chained → Kronecker wins the embed; PIT head init is skipped in
  that config.
- `attn_type`/`ffn_type` config comments claim fewer supported values than
  builders actually implement (comments are stale).
- Vision fields exist (`use_vision`, SigLIP2 tower in `research/vision/`)
  but no preset enables them.
