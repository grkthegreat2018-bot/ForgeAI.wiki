# Checkpoints & Conversion

## Formats

| Format | Reader | Notes |
|---|---|---|
| `.safetensors` | `load_checkpoint` | preferred; sidecar `<stem>.meta.json` for step/config/tokenizer |
| `.pt` | `load_checkpoint` | `weights_only=True` default, `allow_unsafe` gate, warns loudly |
| Sharded dirs | `_load_sharded_safetensors` | `model-*.safetensors` + `index.json` |
| GGUF | `ForgeLoader` | + `GGUFTekkenTokenizer`, arch params from metadata |
| `forge_convert.json` | dir sidecar | names preset (`forge_config`), `primed`, `fq_rotation`, `fq_residual_rank`, `source_gguf` |
| Pre-packed | loader detects | ForgeQuant `*.dense_packed` / NF4 `*.weight_packed` / BitNet int8 `*.weight`+`*.qscale` / IRI-FP4 `*.iri_packed` / NanoQuant+ASVD latent factors |

## `forge/checkpoint_io.py`

- `save_checkpoint` — atomic `.tmp` → verify-by-readback → `os.replace`;
  disk-space pre-check (10% headroom); writes `.meta.json`.
- `load_checkpoint` — fastsafetensors → **pipelined** → safetensors mmap.
- **`load_safetensors_pipelined`** — N parallel file reads → per-thread
  pinned staging → per-tensor async H2D on a side stream.
  **12.9 GB/s vs 1.9 GB/s** on the 6.4 GB V2 ckpt (0.49 s vs 3.30 s).
  De-facto fast path: fastsafetensors is broken on this Windows box
  (missing cudart DLL).
- Hardening bounds: file ≤128 GB, header ≤100 MB, ≤100k tensors,
  shape×dtype == data_offsets.
- `verify_checkpoint`, `cleanup_orphaned_tmp`.
- Training state: `model.safetensors` + `.meta.json` (step) + `.train.pt`
  (optimizer/EMA/RNG) — `save_training_checkpoint`, `load_training_state`,
  `step_checkpoint_path`, `emergency_save` (SIGINT `*stepN*` artifacts).

## `ModelLoader` (`forge/model/loader.py`)

- `build_model_fast` — meta-device init + `load_state_dict(assign=True)`;
  bg-thread weight load overlapping meta-init; page-cache prefetch;
  cached blank state-dict shapes (`_config_signature` covers every
  arch-affecting field) + 4-entry LRU model cache.
- **`_remap_hf_keys`** — HF→ForgeAI names: `model.embedding|embed_tokens`→`embed`,
  `model.norm|embedding_norm`→`ln_f`, `lm_head`→`head`,
  `model.layers.{i}.conv.*`→`blocks.{i}.attn.*` (LFM conv lives on `.attn`),
  `feed_forward.w1/w3/w2`→`w_gate/w_up/w_down`, `operator_norm`→`ln1`,
  `ffn_norm`→`ln2`, `post_*_norm`→`post_attn/post_ffn_norm`,
  `self_attn.*`→`attn.*` (o_proj→out_proj, g_proj→gate_proj),
  `q_k_v_proj` split (Spark), `input/post_attention_layernorm`→`ln1/ln2`,
  `mlp.gate/up/down_proj`→ffn.
- Post-load: `_reset_non_persistent_buffers` (re-derive RoPE tables),
  `_scan_qk_norm_identity` (skip no-op norms), `_refresh_fused_qkv` /
  `_refresh_fused_gate_up` (re-pack fused GEMMs), `_post_quant_iri_fp4`.
- `hybrid_offload` — per-layer GPU/CPU split (auto: attn→GPU, conv→CPU).
- `load_default_model` — config+ckpt+tokenizer one call;
  `_tokenizer_for_vocab` dispatch; tokenizer load overlapped on daemon
  thread in `from_checkpoint`.
- Engine `_detect_config_from_header` auto-pairs checkpoints to presets by
  `(vocab, d_model, n_layers)`.

## KeyStack — conversion key classes (`forge/keys/`)

`Key` base: `forward(data→weights)`, `reverse(weights→data)`,
`KeyClass` (PARTIAL/BI/FULL/TRIVIAL), `cross_arch`; `KeyStack` composes.

| Key | Conversion |
|---|---|
| `GDN2Key` (BI) | zero-init `gdn2.*` OR `kda.*`→`gdn2.*` function-exact (`kda_state_to_gdn2`); reverse strips (lossless iff gate≈0) |
| `KDAKey` | adds `kda.*` zero/identity init |
| `GLAKey` | GQA→GLA identity up-projs (lossless at full latent) |
| `GTAKey` | GQA→GTA (V=K, gate=0); + `convert_v3_to_v4_state` |
| `DifferentialAttentionKey` | GQA→diff (λ=0 identity) |
| `Mamba3Key` | Mamba-2 2D A_log → Mamba-3 3D complex (imag=0); Jamba norm remap |
| `KroneckerEmbedKey` | embed→factorized byte-level (SVD warm start) |
| `PITKey` | embed/head→PIT tying (L=I lossless) |
| `BitNetB158Key` | `apply_bitnet_b158`, `convert_model_to_int8`; `BitNetLinear/Conv1d/Embedding`, `_Int8TrainableFn` GPU↔CPU master |
| `IRIFP4Key` | `apply_iri_fp4`, `convert_model_to_iri_fp4`; packed FP4 + iterative residual (×2 = 9 bits/w, lossless) |
| `ExpertTyingKey` | pointer-alias expert groups post-build |
| `NGramEmbeddingKey` | zero-init n-gram table |
| `QSAKey` / `CSAKey` / `TitanMemoryKey` / `HyperloopKey` / `LisaKey` / `OutRoKey` / LeRoPE `apply_*` | graft their modules |
| `MonarchLinear/KroneckerLinear/TTLinear/NLRQLinear.from_dense` | dense→factored at load |

Port scripts: `scripts/port_qwen_mla_moe.py` (GQA→GLA joint-SVD
d_c=2·kv_dim + dense FFN→expert partition — the bit-exact recipe for all
`*_mla_moe` ckpts), `scripts/convert_gguf_forge.py`, `port_lfm3` family,
`research/vision/port_v10_to_v11.py` (VLM), `scripts/assemble_evolve_ckpt.py`
(copies tokenizer + `forge_convert.json` onto trained safetensors).

## The lossless invariant

Every graft is zero/identity-init → warm start reproduces the parent
logits exactly. Preset lineage check: max logit diff **must be 0.0**
unless intentionally non-lossless (V14 — documented in `dropped_keys` and
`docs/design/V14_RSI_DESIGN.md`). See [[Model-Presets]].
