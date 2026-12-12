"""FastAPI orchestrator. Run from the project root:  uvicorn backend.app.main:app --port 8000"""
import json
import random
import re
import time
import uuid
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest
from pydantic import BaseModel, Field

from . import generator, library, llm, pixel, rag, spritesheet
from .config import FRONTEND_DIST, MODEL_NAME, OUTPUTS, ROOT
from .palettes import load_palettes
from .templates import ASSET_TYPES, build_prompt

app = FastAPI(title="AI Game Asset Studio")
library.init()

GEN_SECONDS = Histogram("asset_generate_seconds", "SDXL generation time per request", ["backend", "batch"],
                        buckets=(1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64))
POST_SECONDS = Histogram("asset_postprocess_seconds", "Pixel post-processing time per image")


class GenerateReq(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    asset_type: str = "sprite"
    negative: str = ""
    seed: int = -1
    steps: int = Field(30, ge=1, le=100)
    cfg: float = Field(7.0, ge=0, le=20)
    sampler: str = "dpmpp_2m_karras"
    batch: int = Field(4, ge=1, le=4)
    grid: int | None = None          # 16 / 32 / 48 for sprites, icons and tiles
    palette: str = "adaptive"
    colors: int | None = Field(None, ge=2, le=256)
    remove_bg: bool | None = None
    outline: bool = False
    bg_tolerance: int = Field(48, ge=0, le=255)
    backend: str = "auto"            # auto | pytorch | triton-fp16 | triton-int8
    lora: str | None = None          # name of a LoRA under models/lora (forces the PyTorch U-Net)
    lora_scale: float = Field(1.0, ge=0, le=2)
    subject: str | None = None       # the user's original words when `prompt` came from the LLM enhancer
    item_card: dict | None = None    # stored with each generated asset


class EnhanceReq(BaseModel):
    subject: str = Field(min_length=1, max_length=300)
    asset_type: str = "sprite"
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.9, gt=0, le=1)
    item_card: bool = True


class ReprocessReq(BaseModel):
    grid: int | None = None
    palette: str = "adaptive"
    colors: int | None = None
    remove_bg: bool | None = None
    outline: bool = False
    bg_tolerance: int = 48


class SaveReq(BaseModel):
    name: str | None = None


class ExportReq(BaseModel):
    ids: list[str]
    name: str = "sheet"
    columns: int = 8
    padding: int = 0


def _opts(asset_type: str, grid, palette, colors, remove_bg, outline, tol) -> pixel.PixelOptions:
    t = ASSET_TYPES[asset_type]
    if asset_type == "backdrop":          # fixed SNES frame size
        gw, gh = t["grid"], t["grid_h"]
    else:
        gw = gh = grid or t["grid"]
    return pixel.PixelOptions(grid_w=gw, grid_h=gh, palette=palette, colors=colors or t["colors"],
                              remove_bg=t["remove_bg"] if remove_bg is None else remove_bg,
                              crop=t["crop"], outline=outline, bg_tolerance=tol)


def _rel(p):
    return p.relative_to(ROOT).as_posix()


def _process_and_store(asset_id, raw_path, opts):
    t = time.perf_counter()
    out = pixel.process(Image.open(raw_path), opts)
    ms = (time.perf_counter() - t) * 1000
    POST_SECONDS.observe(ms / 1000)
    pix = raw_path.with_name(f"{asset_id}_pixel.png"); out.save(pix)
    prev = raw_path.with_name(f"{asset_id}_preview.png")
    pixel.preview(out, max(1, 512 // max(out.width, out.height))).save(prev)
    return pix, prev, round(ms, 1), pixel.color_count(out), pixel.last_stats.get("bg_fraction")


def _resolve_backend(b: str) -> str:
    from .triton_unet import triton_ready
    if b == "auto":
        return "triton-fp16" if triton_ready() else "pytorch"
    if b not in generator.BACKENDS:
        raise HTTPException(400, f"unknown backend {b}")
    if b != "pytorch" and not triton_ready():
        raise HTTPException(503, f"{b}: Triton is not running (start it with start.ps1)")
    return b


def _backend_status():
    """Triton backends are available when the server is up; the engine is (un)loaded on demand."""
    from .triton_unet import triton_ready
    up = triton_ready()
    return {k: (True if v is None else up) for k, v in generator.BACKENDS.items()}


@app.get("/api/config")
def config():
    return {"asset_types": {k: {kk: v[kk] for kk in ("label", "grid", "colors", "remove_bg", "width", "height")}
                            for k, v in ASSET_TYPES.items()},
            "samplers": list(generator.SAMPLERS), "palettes": ["adaptive", *load_palettes()],
            "grids": [16, 32, 48], "model": MODEL_NAME, "backends": _backend_status(), "llm": llm.llm_ready(),
            "loras": list(generator.list_loras())}


@app.post("/api/generate")
def generate(req: GenerateReq):
    if req.asset_type not in ASSET_TYPES:
        raise HTTPException(400, f"unknown asset_type {req.asset_type}")
    if req.sampler not in generator.SAMPLERS:
        raise HTTPException(400, f"unknown sampler {req.sampler}")
    if req.palette != "adaptive" and req.palette not in load_palettes():
        raise HTTPException(400, f"unknown palette {req.palette}")
    t = ASSET_TYPES[req.asset_type]
    seed = req.seed if req.seed >= 0 else random.randint(0, 2**31 - 1)
    if req.subject is None:          # typed prompts go through the input rail too (when the LLM is up)
        _check_input(req.prompt)
    pos, neg = build_prompt(req.asset_type, req.prompt, req.negative)
    backend = _resolve_backend(req.backend)
    if req.lora and req.lora not in generator.list_loras():
        raise HTTPException(400, f"unknown LoRA {req.lora}")
    images, info = generator.generate(pos, neg, seed=seed, steps=req.steps, cfg=req.cfg, sampler=req.sampler,
                                      batch=req.batch, width=t["width"], height=t["height"], seamless=t["seamless"],
                                      backend=backend, lora=req.lora, lora_scale=req.lora_scale)
    GEN_SECONDS.labels(info["backend"], str(req.batch)).observe(info["gen_ms"] / 1000)
    opts = _opts(req.asset_type, req.grid, req.palette, req.colors, req.remove_bg, req.outline, req.bg_tolerance)
    day = OUTPUTS / datetime.now().strftime("%Y-%m-%d"); day.mkdir(exist_ok=True)
    results = []
    for img, s in zip(images, info["seeds"]):
        aid = uuid.uuid4().hex[:12]
        raw = day / f"{aid}_raw.png"; img.save(raw)
        pix, prev, post_ms, ncol, bgf = _process_and_store(aid, raw, opts)
        timings = {"gen_ms_batch": info["gen_ms"], "gen_ms_per_image": round(info["gen_ms"] / len(images)),
                   "post_ms": post_ms, "peak_vram_gib": info["peak_vram_gib"], "backend": info["backend"],
                   "triton_rpc_ms": info.get("triton_rpc_ms")}
        library.insert({"id": aid, "asset_type": req.asset_type, "user_prompt": req.subject or req.prompt, "prompt": pos,
                        "negative": neg, "seed": s, "cfg": req.cfg, "steps": req.steps, "sampler": req.sampler,
                        "model": f'{MODEL_NAME} [{info["backend"]}]',
                        "lora": f"{req.lora}@{req.lora_scale}" if req.lora else None, "width": t["width"], "height": t["height"],
                        "grid_w": opts.grid_w, "grid_h": opts.grid_h, "palette": opts.palette,
                        "colors": opts.colors, "raw_path": _rel(raw), "pixel_path": _rel(pix),
                        "preview_path": _rel(prev), "timings": timings,
                        "extra": {"colors_used": ncol, "remove_bg": opts.remove_bg, "outline": opts.outline,
                                  "bg_fraction": bgf, "item_card": req.item_card,
                                  "enhanced": req.subject is not None}})
        results.append(library.get(aid))
    return {"prompt": pos, "negative": neg, "info": info, "results": results}


def _check_input(text: str):
    if llm.llm_ready():
        g = llm.guard(text, "input")
        if not g["allowed"]:
            raise HTTPException(422, {"blocked_by": g["rail"], "message": "Blocked by the input guardrail."})


@app.post("/api/enhance")
def enhance(req: EnhanceReq):
    """Guarded RAG pipeline: input rail -> retrieve game bible -> LLM prompt (+ item card) -> output rails."""
    if req.asset_type not in ASSET_TYPES:
        raise HTTPException(400, f"unknown asset_type {req.asset_type}")
    if not llm.llm_ready():
        raise HTTPException(503, "LLM server is not running (start.ps1 starts it)")
    t = time.perf_counter()
    rails = [llm.guard(req.subject, "input")]
    if not rails[0]["allowed"]:
        raise HTTPException(422, {"blocked_by": rails[0]["rail"], "rails": rails,
                                  "message": "Blocked by the input guardrail."})
    e = llm.enhance(req.subject, req.asset_type, req.temperature, req.top_p)
    rails.append({**llm.guard(e["prompt"], "output"), "checked": "prompt"})
    if not rails[-1]["allowed"]:
        raise HTTPException(422, {"blocked_by": rails[-1]["rail"], "rails": rails,
                                  "message": "The generated prompt was blocked by the output guardrail."})
    card = None
    if req.item_card:
        card = llm.item_card(req.subject, req.temperature, req.top_p)
        if card["card"]:
            g = llm.guard(json.dumps(card["card"]), "output")
            rails.append({**g, "checked": "item_card"})
            if not g["allowed"]:
                card = {**card, "card": None, "valid": False, "blocked_by": g["rail"]}
    return {"subject": req.subject, "prompt": e["prompt"], "negative": e["negative"], "match": e["match"],
            "context": e["context"], "item_card": card, "rails": rails,
            "llm": {k: e["llm"][k] for k in ("ms", "prompt_tokens", "completion_tokens", "tokens_per_s")},
            "total_ms": round((time.perf_counter() - t) * 1000)}


@app.post("/api/bible/reindex")
def bible_reindex():
    return rag.reindex()


@app.post("/api/assets/{asset_id}/reprocess")
def reprocess(asset_id: str, req: ReprocessReq):
    a = library.get(asset_id) or _404()
    opts = _opts(a["asset_type"], req.grid, req.palette, req.colors, req.remove_bg, req.outline, req.bg_tolerance)
    pix, prev, post_ms, ncol, bgf = _process_and_store(asset_id, ROOT / a["raw_path"], opts)
    library.update(asset_id, grid_w=opts.grid_w, grid_h=opts.grid_h, palette=opts.palette, colors=opts.colors,
                   timings={**a["timings"], "post_ms": post_ms},
                   extra={**a["extra"], "colors_used": ncol, "remove_bg": opts.remove_bg, "outline": opts.outline,
                          "bg_fraction": bgf})
    return library.get(asset_id)


@app.post("/api/assets/{asset_id}/save")
def save(asset_id: str, req: SaveReq):
    a = library.get(asset_id) or _404()
    base = req.name or f'{a["user_prompt"][:40]}_{a["seed"]}'
    name = re.sub(r"[^a-z0-9_]+", "_", base.lower()).strip("_")[:56] or a["id"]
    taken = {x["name"] for x in library.list_saved() if x["id"] != asset_id}
    name = name if name not in taken else f"{name}_{asset_id[:4]}"
    library.update(asset_id, saved=1, name=name)
    return library.get(asset_id)


@app.get("/api/library")
def get_library(asset_type: str | None = None):
    return library.list_saved(asset_type)


@app.post("/api/export")
def export(req: ExportReq):
    items = []
    for i in req.ids:
        a = library.get(i) or _404()
        items.append((a["name"] or a["id"], Image.open(ROOT / a["pixel_path"]),
                      {"id": a["id"], "asset_type": a["asset_type"], "seed": a["seed"]}))
    if not items:
        raise HTTPException(400, "no ids")
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", req.name) or "sheet"
    d = OUTPUTS / "exports"; d.mkdir(exist_ok=True)
    sheet, meta = spritesheet.pack(items, req.columns, req.padding)
    spritesheet.write(sheet, meta, d / f"{name}.png", d / f"{name}.json")
    return {"png": f"outputs/exports/{name}.png", "json": f"outputs/exports/{name}.json", **meta}


@app.get("/files/{path:path}")
def files(path: str):
    p = (ROOT / path).resolve()
    if not p.is_relative_to(OUTPUTS.resolve()) or not p.is_file():
        _404()
    return FileResponse(p, headers={"Cache-Control": "no-cache"})


# Study guide (docs/guide/index.html, figures in docs/img and docs/guide/img): http://127.0.0.1:8000/learn/guide/
app.mount("/learn", StaticFiles(directory=ROOT / "docs", html=True), name="learn")


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/health")
def health():
    return {"ok": True, "model_loaded": generator._pipe is not None, "load_seconds": generator.load_seconds}


def _404():
    raise HTTPException(404, "not found")


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="ui")
