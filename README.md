# AI Game Asset Studio

Local, Windows-native generator for style-consistent pixel-art RPG assets (RTX 5080).
Platform choices: see docs/PLATFORM.md.

## Layout
- `.venv/` – Python 3.12.16 (project-local, in tools/python) + PyTorch 2.15 cu134, TensorRT 11.5
- `tools/` – Prometheus, Grafana, Nsight Systems (portable); installers in tools/dl
- `backend/`, `frontend/`, `models/`, `outputs/`, `data/`

## Environment
Every cache (uv, pip, npm, Hugging Face, temp files) stays inside this folder:

    . .\env.ps1
    .venv\Scripts\python backend\smoke_test.py

Secrets go in `.env` (git-ignored; template in `.env.example`).

`start.ps1` / `stop.ps1` arrive in Phase 1.
