"""Pack assets into a sprite sheet PNG + engine-agnostic JSON (Godot-friendly: regions in pixels)."""
import json
import math

from PIL import Image


def pack(items: list[tuple[str, Image.Image, dict]], columns: int, padding: int = 0):
    cw = max(im.width for _, im, _ in items); ch = max(im.height for _, im, _ in items)
    cols = max(1, min(columns, len(items))); rows = math.ceil(len(items) / cols)
    sheet = Image.new("RGBA", (cols * (cw + padding) - padding, rows * (ch + padding) - padding), (0, 0, 0, 0))
    frames = []
    for i, (name, im, meta) in enumerate(items):
        x, y = (i % cols) * (cw + padding), (i // cols) * (ch + padding)
        sheet.paste(im, (x, y))
        frames.append({"name": name, "x": x, "y": y, "w": im.width, "h": im.height, **meta})
    return sheet, {"cell": {"w": cw, "h": ch}, "columns": cols, "rows": rows, "padding": padding,
                   "frames": frames}


def write(sheet: Image.Image, meta: dict, png_path, json_path):
    sheet.save(png_path)
    meta = {"image": png_path.name, "size": {"w": sheet.width, "h": sheet.height}, **meta,
            "filter": "nearest", "note": "Godot: Texture filter = Nearest; use AtlasTexture regions or "
                                         "Sprite2D hframes/vframes = columns/rows."}
    json_path.write_text(json.dumps(meta, indent=2))
