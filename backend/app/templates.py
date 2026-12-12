"""Per-asset-type prompt templates and output geometry."""

STYLE = ("16-bit SNES JRPG pixel art, early Final Fantasy style, limited palette, "
         "crisp clean pixels, flat cel shading, bold dark outline")

NEGATIVE = ("photo, photorealistic, realistic, 3d render, blurry, soft focus, smooth gradient, "
            "anti-aliasing, noise, jpeg artifacts, text, letters, watermark, signature, logo, frame, "
            "border, cropped, out of frame, multiple views, deformed, extra limbs")

ASSET_TYPES = {
    "sprite": {
        "label": "Character sprite",
        "template": "pixel art of one single character, solo, full body, standing, facing forward, centered, "
                    "plain white background, {prompt}, " + STYLE,
        "negative_extra": "sprite sheet, character sheet, reference sheet, multiple characters, multiple views, turnaround, "
                          "lineup, item sheet, separate items, group, crowd, duplicates, background scenery, ground, shadow",
        "width": 1024, "height": 1024,
        "grid": 32, "remove_bg": True, "crop": True, "seamless": False, "colors": 16,
    },
    "icon": {
        "label": "Item / skill icon",
        "template": "pixel art game item icon of one single object, large and centered, plain white background, "
                    "{prompt}, " + STYLE,
        "negative_extra": "icon sheet, item set, collection, grid, multiple objects, character, hands, background scenery",
        "width": 1024, "height": 1024,
        "grid": 32, "remove_bg": True, "crop": True, "seamless": False, "colors": 16,
    },
    "tile": {
        "label": "Map tile (seamless)",
        "template": "seamless tileable pixel art texture of {prompt}, top-down game map tile, "
                    "repeating pattern, fills the whole frame, " + STYLE,
        "negative_extra": "character, object in center, border, vignette, perspective",
        "width": 1024, "height": 1024,
        "grid": 32, "remove_bg": False, "crop": False, "seamless": True, "colors": 16,
    },
    "backdrop": {
        "label": "Battle backdrop",
        "template": "pixel art battle background of {prompt}, side view landscape, wide scenic "
                    "environment, no characters, " + STYLE,
        "negative_extra": "characters, people, monsters, UI, text",
        "width": 1152, "height": 1008,          # 8:7 like the SNES 256x224 frame
        "grid": 256, "grid_h": 224, "remove_bg": False, "crop": False, "seamless": False, "colors": 32,
    },
}


_tok = None
MAX_TOKENS = 75          # CLIP context is 77 incl. start/end tokens; the TensorRT U-Net takes exactly 77


def _ntok(text: str) -> int:
    global _tok
    if _tok is None:
        from transformers import CLIPTokenizer
        from .config import SDXL_DIR
        _tok = CLIPTokenizer.from_pretrained(SDXL_DIR / "tokenizer")
    return len(_tok(text, add_special_tokens=False).input_ids)


def _terms(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def fit_positive(template: str, prompt: str) -> str:
    """Template text before {prompt} (composition) is kept whole; when over the limit, drop trailing style terms
    first (keep 3), then trailing subject details (keep the first term)."""
    head, tail = template.split("{prompt}")
    subj, style = _terms(prompt), _terms(tail)
    def build():
        return head + ", ".join(subj) + (", " + ", ".join(style) if style else "")
    while _ntok(build()) > MAX_TOKENS:
        if len(style) > 3:
            style.pop()
        elif len(subj) > 1:
            subj.pop()
        else:
            break
    return build()


def fit_negative(*parts: str) -> str:
    """Join in priority order, dedupe, drop whole trailing terms past the token limit."""
    out, seen = [], set()
    for t in (t for p in parts for t in _terms(p)):
        if t.lower() not in seen and _ntok(", ".join(out + [t])) <= MAX_TOKENS:
            out.append(t); seen.add(t.lower())
    return ", ".join(out)


def build_prompt(asset_type: str, prompt: str, negative: str = "") -> tuple[str, str]:
    t = ASSET_TYPES[asset_type]
    pos = fit_positive(t["template"], prompt.strip())
    neg = fit_negative(t["negative_extra"], negative.strip(), NEGATIVE)
    return pos, neg
