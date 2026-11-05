# Security

Posture updated 2026-02 (audit + hardening round, AGENTS.md §Security).

## THE sandbox: `research/persistent_executor.py`

All model-generated code routes through it:

- **PEP 578 audit hook** — denies process/network/ctypes/frame/code-obj
  audit events; confines `open()` + all fs ops to a per-worker jail.
- Restricted builtins; env scrub (secrets never reach workers);
  per-exec builtins/sys.modules restore.
- Windows Job Object: process tree-kill + memory cap.
- `build_once_script()` gives the same containment for one-shots.

Consumers: `forge/self_play/self_play_sandbox.py` (persistent + once
fallback — the old two-stage wrapper's import hook ran in the WRONG
process and was inert; in-process `exec(all_code)` critique removed),
`forge/self_play/infinite_curriculum.py`, `forge/evolution/eval_pool.py`
+ `_candidate_eval.py` + `code_evolve.py` (secret-env scrub + Job Object +
`__RESULT__` marker parsed from LAST line only),
`forge_gui/api/agent_tools.py` (env-scrub + timeout cap; pytest arg
allowlist), `forge/evolution/llm_domain_gen.py` (AST gate before
in-process exec).

## Server hardening (`forge_server.py` + `forge_gui_server/app.py`)

- Default bind 127.0.0.1 (was 0.0.0.0); `FORGE_API_KEY` gates **all**
  `/v1` methods (was mutating-only — GETs leaked task history/security
  config); loopback-only CORS (was wildcard+credentials); WebSocket
  Origin check; `lora_adapter`/`adapter_path` confined to repo +
  `FORGE_LORA_ROOTS`.
- `forge_gui_server` binds 127.0.0.1 **without auth** — do not
  port-forward.

## Filesystem policy (`forge/engine/tool_security.py`)

- Default blacklist (`.env`/`.ssh`/`.git`/`sandbox.json`, credentials,
  key material) is a **non-removable floor** — `/v1/security/config`
  PATCH can only add patterns.
- Precedence: denied → blacklist → protected engine files → read/write →
  read-only → default read-only.
- `sandbox.json`: `forge/evolution` read_only for model-facing tools;
  `PROTECTED_ENGINE_FILES` guards the evolve internals.
- `forge/engine/library.py`: `entry_id` `[A-Za-z0-9_-]{1,128}`
  (path-traversal fix).

## Loader hardening

- `checkpoint_io.py` + `model/loader.py` + `engine_checkpoints.py`:
  safetensors header ≤100 MB, ≤100k tensors, file ≤128 GB,
  shape×dtype == blob range — corrupt safetensors can't OOM/OOB loaders.
- `forge/aux_models.py`: `kind=="module"` manifest imports confined to
  project roots + `FORGE_AUX_MODULE_ROOTS` (was arbitrary class
  instantiation = RCE via remote manifest).

## Honest residuals — NOT guaranteed

- "100% memory safe" is unattainable for Python/CUDA/Triton: hooks +
  Job Objects contain Python-level escapes, not interpreter bugs,
  native-extension memory errors, or GPU kernel OOB.
- Audit-hook jail assumes no buggy native code in the worker; a
  memory-corruption primitive could in principle defeat it (hence Job
  tree-kill + mem cap).
- eval_pool/candidate workers intentionally keep full capabilities
  (torch.compile subprocess, CUDA) — only env secrets are stripped;
  treat evolved candidate code as hostile-but-jailed.
- `weights_only=False` `torch.load` sites remain for genuinely
  pickle-required formats (flux snapshots, optimizer/RNG resume) — load
  only self-produced artifacts; all now warn.
- `tempfile`/`os.stat` inside the jail are confined; `os.stat` on
  outside paths is a file-existence oracle only.
