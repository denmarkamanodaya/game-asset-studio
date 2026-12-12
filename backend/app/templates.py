"""Per-asset-type prompt templates and output geometry."""

STYLE = ("16-bit SNES JRPG pixel art, early Final Fantasy style, limited palette, "
         "crisp clean pixels, flat cel shading, bold dark outline")

NEGATIVE = ("photo, photorealistic, realistic, 3d render, blurry, soft focus, smooth gradient, "
            "anti-aliasing, noise, jpeg artifacts, text, letters, watermark, signature, logo, frame, "
            "border, cropped, out of frame, multiple views, deformed, extra limbs")

# Sizes follow a 640x360 base resolution (x3 = 1920x1080), the usual choice for a modern pixel-art web game:
# battle characters 64x64, bosses 128x128, overworld sprites 32x48, icons and map tiles 32x32, backdrops 640x360.
# "size" is the default (w, h); "sizes" are the choices offered in the UI. Bigger sizes keep more colours.
SPRITE_NEG = ("sprite sheet, character sheet, reference sheet, multiple characters, multiple views, turnaround, "
              "lineup, item sheet, separate items, group, crowd, duplicates, background scenery, ground, shadow")
ASSET_TYPES = {
    "sprite": {
        "label": "Battle character (64×64)",
        "template": "pixel art of one single character, solo, full body, battle stance, facing forward, centered, "
                    "plain white background, detailed, {prompt}, " + STYLE,
        "negative_extra": SPRITE_NEG,
        "width": 1024, "height": 1024,
        "size": (64, 64), "sizes": [(48, 48), (64, 64), (96, 96)],
        "remove_bg": True, "crop": True, "seamless": False, "colors": 24,
    },
    "boss": {
        "label": "Boss / big monster (128×128)",
        "template": "pixel art of one single huge monster boss, solo, full body, menacing, centered, "
                    "plain white background, highly detailed, {prompt}, " + STYLE,
        "negative_extra": SPRITE_NEG + ", small, cute",
        "width": 1024, "height": 1024,
        "size": (128, 128), "sizes": [(96, 96), (128, 128), (160, 160), (192, 192)],
        "remove_bg": True, "crop": True, "seamless": False, "colors": 32,
    },
    "field": {
        "label": "Overworld / field sprite (32×48)",
        "template": "pixel art of one single small character, solo, full body, standing, facing forward, "
                    "simple chibi proportions, centered, plain white background, {prompt}, " + STYLE,
        "negative_extra": SPRITE_NEG,
        "width": 1024, "height": 1024,
        "size": (32, 48), "sizes": [(16, 24), (24, 32), (32, 48), (48, 64)],
        "remove_bg": True, "crop": True, "seamless": False, "colors": 16,
    },
    "icon": {
        "label": "Item / skill icon (32×32)",
        "template": "pixel art game item icon of one single object, large and centered, plain white background, "
                    "{prompt}, " + STYLE,
        "negative_extra": "icon sheet, item set, collection, grid, multiple objects, character, hands, background scenery",
        "width": 1024, "height": 1024,
        "size": (32, 32), "sizes": [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64)],
        "remove_bg": True, "crop": True, "seamless": False, "colors": 16,
    },
    "tile": {
        "label": "Map tile, seamless (32×32)",
        "template": "seamless tileable pixel art texture of {prompt}, top-down game map tile, "
                    "repeating pattern, fills the whole frame, " + STYLE,
        "negative_extra": "character, object in center, border, vignette, perspective",
        "width": 1024, "height": 1024,
        "size": (32, 32), "sizes": [(16, 16), (32, 32), (48, 48), (64, 64)],
        "remove_bg": False, "crop": False, "seamless": True, "colors": 16,
    },
    "backdrop": {
        "label": "Battle backdrop (640×360)",
        "template": "pixel art battle background of {prompt}, side view landscape, wide scenic "
                    "environment, no characters, " + STYLE,
        "negative_extra": "characters, people, monsters, UI, text",
        "width": 1344, "height": 768,          # SDXL's native 16:9 bucket
        "size": (640, 360), "sizes": [(480, 270), (640, 360), (256, 224)],
        "remove_bg": False, "crop": False, "seamless": False, "colors": 48,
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
