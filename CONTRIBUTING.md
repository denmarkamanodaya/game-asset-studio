# Contributing

Thanks for helping out. Bug reports, fixes, new asset types, palettes, styles and docs improvements are all welcome.

## Set up

1. Install the project the normal way (`.\setup.ps1` on Windows, `./setup.sh` on Linux). See the README.
2. The Python environment lives in `.venv`; the web UI in `frontend/` (React + Vite).
3. For UI work: `.\start.ps1`, then `cd frontend; npm run dev` (Vite proxies the API to port 8000).

## Run the tests

The pixel post-processor tests need no GPU, no network and no models:

```powershell
.venv\Scripts\python backend\tests\test_pixel.py      # Windows
.venv/bin/python backend/tests/test_pixel.py          # Linux
```

For an end-to-end check, start the studio and generate one image of each asset type.

## Pull requests

- Keep each PR focused on one change, and add or update tests for post-processing logic.
- Never commit `.env`, tokens, model files (`models/`), engines (`*.plan`, `*.onnx`), generated images (`outputs/`)
  or art you don't have the rights to. The `.gitignore` already covers these.
- New models or tools: add them to `MODELS.md` with their licence, and to `scripts/download_models.py` if they are
  downloaded.
- New asset types: add them to `backend/app/templates.py` (prompt template, default size, size choices, colours)
  and to the asset type table in the README.

## Reporting bugs

Open an issue with the bug report template. Include your GPU, VRAM and driver version (`nvidia-smi`), the setup mode
(studio / `-Full` / `-WithLLM`), and the end of `tools\logs\backend.err.log`. Remove any keys or personal paths first.
