# crashtral-study

Crash-dynamics surrogate study (Crashtral-style vs PhysicsNeMo). Folders: specs, data, sims, models, experiments, reports.

Env: uv venv .venv (Python 3.11), torch 2.13.0+cu126, nvidia-physicsnemo 2.3.0, warp-lang 1.20.1+cu12, torch_geometric 2.8.1, torch_scatter = local pure-torch shim (third_party/torch_scatter_shim). Set PYTHONUTF8=1 on this Windows (cp949) machine.

Solver runs: sims\run_opencourant.ps1 -Deck <deck.k> -Threads 4

