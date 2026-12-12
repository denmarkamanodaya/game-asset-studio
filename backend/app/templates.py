"""Per-asset-type prompt templates and output geometry."""

STYLE = ("16-bit SNES JRPG pixel art, early Final Fantasy style, limited palette, "
         "crisp clean pixels, flat cel shading, bold dark outline")

NEGATIVE = ("photo, photorealistic, realistic, 3d render, blurry, soft focus, smooth gradient, "
            "anti-aliasing, noise, jpeg artifacts, text, letters, watermark, signature, logo, frame, "
            "border, cropped, out of frame, multiple views, deformed, extra limbs")

ASSET_TYPES = {
    "sprite": {
        "label": "Character sprite",
        "template": "pixel art of a single {prompt}, solo, one character only, full body portrait, standing, "
                    "facing forward, large and centered, isolated on a plain flat white background, " + STYLE,
        "negative_extra": "sprite sheet, character sheet, item sheet, frame, title, text, reference sheet, turnaround, lineup, multiple "
                          "characters, two people, group, crowd, duplicates, background scenery, ground, shadow",
        "width": 1024, "height": 1024,
        "grid": 32, "remove_bg": True, "crop": True, "seamless": False, "colors": 16,
    },
    "icon": {
        "label": "Item / skill icon",
        "template": "pixel art of a single {prompt}, one object only, large and centered, "
                    "isolated on a plain flat white background, game item icon, " + STYLE,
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


def build_prompt(asset_type: str, prompt: str, negative: str = "") -> tuple[str, str]:
    t = ASSET_TYPES[asset_type]
    pos = t["template"].format(prompt=prompt.strip())
    neg = ", ".join(x for x in (NEGATIVE, t["negative_extra"], negative.strip()) if x)
    return pos, neg
