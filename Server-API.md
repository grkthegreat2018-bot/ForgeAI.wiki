# Server & API

`forge/engine/forge_server.py` — FastAPI + Pydantic. Default bind
`127.0.0.1` (was 0.0.0.0 — see [[Security]]).

## Env vars

| Var | Effect |
|---|---|
| `FORGE_HOST` / `FORGE_PORT` | bind address/port |
| `FORGE_API_KEY` | bearer key gating **all** `/v1` methods (GETs too) |
| `FORGE_MODEL_ALIASES` | `fast=forgelm-v2-jamba,code=lfm3` style |
| `FORGE_LOG_REQUESTS=1` | one JSON line/request to stderr |
| `FORGE_NO_CACHE=1` | disable exact-match response cache |
| `FORGE_LORA_ROOTS` | `os.pathsep`-separated allowed LoRA dirs |
| `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` | cached artifacts only; load fails loudly on miss |
| `FORGE_HF_REVISION` | default HF revision |
| `FORGE_WANDB=1` / `FORGE_TB_DIR=` | status-scalar fan-out (training_utils) |

## Endpoints

**Generation** (OpenAI-compatible)

- `POST /v1/chat/completions` — tools/tool_choice, temperature/top_p/top_k,
  stop strings + stop ids, rep/min_p/DRY penalties, `seed`, `logprobs`,
  `lora_adapter`, `response_format` (xgrammar json_schema on non-stream),
  `n` choices (streaming `n>1` → 400), presence/frequency penalties,
  `logit_bias`; SSE streaming; per-request LoRA validation/swap;
  exact-match response cache (non-stream); tool-call + reasoning-block
  parsing; usage counts. ChatML rendering for `llama*`/`lfm3*` configs
  (no Jamba thinking prefix).
- `POST /v1/completions`, `POST /v1/embeddings`, `POST /v1/rerank`,
  tokenize / detokenize / infill routes.
- `POST /v1/chat/agent` — server-side multi-round tools (`max_tool_rounds`).

**Tools**

- `GET /v1/tools`, `POST /v1/tools/execute` — run one built-in tool off
  the event loop (see [[GUI-and-Tools]] for the tool registry).

**Engine control** (pending → applied on next `generate()` via `HotSwapManager`)

- `GET/PATCH /v1/engine/settings`, `POST /v1/engine/apply`,
  `GET /v1/engine/pending`
- `POST /v1/engine/kv-cache`, `POST /v1/engine/kv-cache-type`
  (f32/f16/bf16/q8_0/q4_0 → kv_bits; mismatched K/V types refused honestly),
  `POST /v1/engine/decoding`, `POST /v1/engine/context-limit`,
  `POST /v1/engine/infinite-context`

**Models / sessions / batch**

- Model registry: register/load/unload/sleep/wake/stats —
  `model_registry.py` manages concurrent engines with byte-level VRAM
  budgets, measured-footprint eviction, idle-TTL auto-sleep.
- Sessions + `BatchQueue` (50 ms window, 256 pending cap) + task routes.

**Library** (`forge/engine/library.py` — persistent lorebook)

- `GET /v1/library/stats`, `POST /v1/library/save`, search/lookup/delete/
  update/optimize routes. Pre-tokenized `.tokens` files, tag/keyword
  indexes, trigger-based prompt injection w/ token budget, LRU/priority
  trimming, categories `failure/win/research/common_data/custom`.
  `entry_id` confined to `[A-Za-z0-9_-]{1,128}` (path-traversal fix).

**Security** (`forge/engine/tool_security.py`)

- `GET/PATCH /v1/security/config` (PATCH can only ADD patterns — the
  `.env`/`.ssh`/`.git`/`sandbox.json` blacklist floor is non-removable),
  `POST /v1/security/reload`, `GET /v1/security/access/{path}`.

**Ops**

- `/info` capabilities, `/health/ready` (503 while loading),
  `/metrics` (`?format=prometheus` or `Accept: text/plain`; JSON default),
  `/v1/chat/agent`, abort + router routes.

## Sessions & lifecycle layers

| Layer | File | Role |
|---|---|---|
| `SessionCacheManager` | `session_cache.py` | per-session (past_kv + recurrent state + token history), TTL pinning — O(Δt)/turn |
| `engine_sessions` | mixin | engine-level session ops |
| `session_manager` | server | per-task history + optional KV snapshots + `BatchQueue` dispatcher |

## Secondary environments

- `venv_ov` (`requirements_ov.txt`) — OpenVINO GenAI for NPU/CPU proposer
  offload.
- `venv_train` (`requirements_train.txt`) — SFT/LoRA hone rounds (TF5.20
  for HF-parity checks).
