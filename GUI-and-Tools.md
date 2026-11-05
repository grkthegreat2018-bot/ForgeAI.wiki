# GUI & Agent Tools

Three surfaces: a FastAPI backend, a React/Vite frontend, and a Python
API layer.

## `forge_gui_server/` — FastAPI backend

`app.py` (uvicorn via `__main__.py`), `deps.py` DI, `hub.py` WS hub,
`routes/` (`chat.py`, `core.py`, `system.py`, `train.py`),
`services/` (`agent_loop.py`, `chat_loop.py`, `engine_rt.py`, `gen.py`,
`gpu.py`, `lora.py`, `procs.py`, `support.py`, `boot.py`).

```powershell
python launch_gui.py             # desktop window (pywebview)
python launch_gui.py --browser   # open in default browser
python launch_gui.py --no-window # serve only (headless API+UI)
python launch_gui.py --dev       # API only; Vite dev on :5173
```

**Security**: binds 127.0.0.1 with **no auth** — any local process can
call it; do NOT port-forward or serve on LAN. Loopback-only CORS +
WebSocket Origin check (hardened 2026-02 — was wildcard CORS + no WS
check = browser drive-by RCE on localhost).

## `forge_ui/` — React + TS + Vite frontend

Built once (`npm run build` → `dist/`, served by the backend). Dev:
`npm run dev` on :5173. Oxlint config included.

## `forge_gui/api/` — Python API layer

| Module | Role |
|---|---|
| `agent_tools.py` | `run_python` (env-scrubbed, timeout-capped) + `run_tests` (pytest flag allowlist) for the agent |
| `activation_catalog.py` | engine activation param catalog for UI |
| `tool_harness.py` | tool-call harness |
| `lorebook.py` | lorebook/entry editing over engine library |
| `lora_store.py` / `lora_training_trigger.py` | adapter mgmt + train triggers |
| `chat_store.py` / `events_reader.py` / `status_reader.py` / `log_tailer.py` | persistence + observability |
| `mcp_client.py` | MCP client for external tool servers |
| `safety_checker.py` | content/action safety checks |
| `master_prompt.py`, `time_manager.py`, `backup_manager.py`, `library_install.py`, `models_index.py`, `process_manager.py`, `sub_agent.py`, `web_tools.py` | supporting services |

## Engine tool registry (`forge/engine/engine_tools.py`)

MCP-style tiers: `read` / `write` / `destructive` / `network`.

Built-ins: library ops; `engine_set_kv_cache/decoding/context_limit/
infinite_context/generation_params/feature`; `engine_apply_changes`;
`engine_get_settings/stats/pending`; `batch_generate`;
`generate_adaptive`; `math_eval`/`calc`; `random_number`/`chance`;
`web_search`/`web_search_semantic`/`web_scrape`; file read/list/write/
edit/move/rename/delete; `scan_script`; security config/pending.

Approval policy: reads auto-approved except blacklisted paths; writes
gated by sandbox rules + content scans; destructive requires permission
unless `auto_mode="allow"`; network gated by domain allow/deny. Unknown
user-defined tools are passed to the model but never executed
server-side.

## `tool_security.py` precedence

`denied → file blacklist → protected engine files → read/write →
read-only → default read-only`. Non-removable floor: `.env`,
credentials/secrets, PEM/key/p12/pfx, `.ssh`, `.git`, `__pycache__`,
`.pyc`, `sandbox.json`. `sandbox.json` marks `forge/evolution` read_only
for model-facing tools + `PROTECTED_ENGINE_FILES` covers
code_evolve/eval_pool/mutator/database/best_configs (audit A18).
