"""Phase 3 LLM features: RAG prompt enhancer and item-card generator, wrapped in NeMo Guardrails.

LLM: any OpenAI-compatible server (settings.LLM_BASE_URL / LLM_MODEL). Default: Qwen3-4B-Instruct-2507 as an
NVFP4 TensorRT-LLM engine on Triton (container asset-studio-llm), OpenAI frontend on :9000, model "ensemble".
LM Studio, Ollama, llama.cpp or vLLM work too (see .env.example).
"""
import json
import re
import sys
import threading
import time

from openai import OpenAI
from prometheus_client import Histogram

from . import rag, settings
from .config import ROOT

LLM_URL = settings.LLM_BASE_URL
MODEL = settings.LLM_MODEL
_client = OpenAI(base_url=LLM_URL, api_key=settings.LLM_API_KEY, timeout=settings.LLM_TIMEOUT, max_retries=0)

LLM_SECONDS = Histogram("asset_llm_seconds", "LLM call latency", ["task"], buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16))
RAIL_SECONDS = Histogram("asset_rail_seconds", "Guardrails check latency", ["direction"],
                         buckets=(0.005, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2))

_rails = None
_rails_lock = threading.Lock()


def llm_ready() -> bool:
    if not settings.LLM_ENABLED:
        return False
    try:
        return any(m.id == MODEL for m in _client.with_options(timeout=2).models.list().data)
    except Exception:
        return False


# ---------------------------------------------------------------- guardrails
def _get_rails():
    global _rails
    if _rails is None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))          # config/actions.py imports backend.app.rag
        from nemoguardrails import LLMRails, RailsConfig
        cfg = RailsConfig.from_path(str(ROOT / "backend" / "guardrails" / "config"))
        for m in cfg.models:                       # the LLM judge uses the same server as the enhancer
            if m.type == "main":
                m.model = MODEL
                m.parameters = {**(m.parameters or {}), "base_url": LLM_URL, "api_key": settings.LLM_API_KEY}
        _rails = LLMRails(cfg)
    return _rails


def guard(text: str, direction: str) -> dict:
    """Run the input or output rails on one message. Returns {allowed, rail, ms}."""
    if not settings.GUARDRAILS:
        return {"direction": direction, "allowed": True, "rail": None, "ms": 0, "disabled": True}
    from nemoguardrails.rails.llm.options import RailType
    role, rt = ("user", RailType.INPUT) if direction == "input" else ("assistant", RailType.OUTPUT)
    t = time.perf_counter()
    with _rails_lock:
        r = _get_rails().check([{"role": role, "content": text}], rail_types=[rt])
    ms = (time.perf_counter() - t) * 1000
    RAIL_SECONDS.labels(direction).observe(ms / 1000)
    status = getattr(r.status, "value", r.status)
    return {"direction": direction, "allowed": status != "blocked", "rail": getattr(r, "rail", None),
            "ms": round(ms)}


# ---------------------------------------------------------------- LLM helpers
def _chat(task: str, messages: list, temperature: float, top_p: float, max_tokens: int) -> dict:
    t = time.perf_counter()
    r = _client.chat.completions.create(model=MODEL, messages=messages, temperature=temperature, top_p=top_p,
                                        max_tokens=max_tokens)
    s = time.perf_counter() - t
    LLM_SECONDS.labels(task).observe(s)
    toks = r.usage.completion_tokens if r.usage else 0
    return {"text": r.choices[0].message.content or "", "ms": round(s * 1000), "completion_tokens": toks,
            "prompt_tokens": r.usage.prompt_tokens if r.usage else 0,
            "tokens_per_s": round(toks / s, 1) if s > 0 else None}


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in LLM output")
    return json.loads(m.group(0))


def _context(hits: list[dict]) -> str:
    return "\n\n".join(h["text"] for h in hits)


ENHANCE_SYSTEM = """You are the art director of a 16-bit SNES-era fantasy JRPG. Turn the user's short request into a
visual description for an image model that draws ONE {asset} in pixel art.
Use the game bible below: if the request matches a party member, enemy, item or place, use its exact colours,
clothing, weapons and details; otherwise invent details that fit the bible's world, factions and palette rules.
Rules:
- "subject": at most 25 words describing ONE {asset}. Start with the core noun from the request (for example
  "young fire mage" or "iron longsword"), then attach every detail to it ("wearing ...", "holding ...", "with ...")
  so it reads as a single figure or object, never as a list of separate items. Include colours and materials.
  No style words (pixel art, 16-bit, sprite), no background, no camera words, no names.
- "negative": up to 6 extra comma-separated things to avoid for this subject (or "").
- "match": the title of the bible entry you used, or "none".
Reply with JSON only: {{"subject": "...", "negative": "...", "match": "..."}}

GAME BIBLE (retrieved):
{context}"""

ASSET_WORDS = {"sprite": "battle character or creature sprite", "boss": "huge boss monster sprite",
               "field": "small overworld character sprite", "icon": "item or skill icon",
               "tile": "seamless map tile", "backdrop": "battle backdrop scene"}


def enhance(subject: str, asset_type: str, temperature: float, top_p: float) -> dict:
    hits = rag.retrieve(subject, k=4)
    msgs = [{"role": "system", "content": ENHANCE_SYSTEM.format(asset=ASSET_WORDS.get(asset_type, asset_type),
                                                                context=_context(hits))},
            {"role": "user", "content": subject}]
    out = _chat("enhance", msgs, temperature, top_p, 160)
    try:
        j = _parse_json(out["text"])
        prompt = str(j.get("subject", "")).strip()
    except (ValueError, json.JSONDecodeError):
        j, prompt = {}, out["text"].strip().splitlines()[0]
    prompt = re.sub(r"\s+", " ", prompt)[:300] or subject
    return {"prompt": prompt, "negative": str(j.get("negative", "")).strip(), "match": j.get("match", "none"),
            "context": [{"title": h["title"], "score": h["score"]} for h in hits], "llm": out}


CARD_SYSTEM = """You write item cards for a 16-bit fantasy JRPG. Follow the game bible's item rules exactly
(types, elements, rarities, stat ranges, price bands, naming conventions, flavour-text length).
Create ONE item that fits the user's request; if the request is a character, create that character's signature item.
Reply with JSON only, using exactly these keys:
{{"name": str, "type": str, "element": str, "rarity": str,
  "stats": {{"attack": int, "defence": int, "magic": int, "speed": int, "hp_restore": int, "mp_restore": int}},
  "price": int or null, "flavor": str, "icon_prompt": str (at most 15 words, visual description of the item)}}

GAME BIBLE (retrieved):
{context}"""


def item_card(subject: str, temperature: float, top_p: float) -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from backend.guardrails.config.actions import validate_card
    hits = rag.retrieve(subject + " item", k=3)
    ctx = rag.section_text("Items") + "\n\n" + _context([h for h in hits if not h["section"].startswith("Items")])
    msgs = [{"role": "system", "content": CARD_SYSTEM.format(context=ctx)}, {"role": "user", "content": subject}]
    attempts = []
    for attempt in range(2):                     # one self-repair round with the validator's errors
        out = _chat("item_card", msgs, temperature, top_p, 320)
        try:
            card = _parse_json(out["text"])
            errs = validate_card(card)
        except (ValueError, json.JSONDecodeError) as e:
            card, errs = None, [f"invalid JSON: {e}"]
        attempts.append({"ms": out["ms"], "errors": errs, "tokens_per_s": out["tokens_per_s"]})
        if not errs:
            break
        msgs += [{"role": "assistant", "content": out["text"]},
                 {"role": "user", "content": "Fix these problems and reply with the corrected JSON only: "
                                             + "; ".join(errs)}]
    return {"card": card, "valid": not attempts[-1]["errors"], "attempts": attempts}
