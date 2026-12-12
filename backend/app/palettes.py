"""Palettes. 'adaptive' derives up to N colours from the image; named palettes are fixed.
All colours are snapped to SNES 15-bit colour (RGB555). Edit data/palettes.json to add your own."""
import json
from .config import PALETTES_PATH

DEFAULT_PALETTES = {
    # A 32-colour JRPG palette: darks, skin, reds, oranges, yellows, greens, blues, purples, greys.
    "snes32": ["#000000", "#1c1418", "#3c2c34", "#5c4c54", "#8c7c84", "#c4b8bc", "#f8f8f8",
               "#7c3020", "#b84830", "#e87050", "#f8b090", "#f8d8b8", "#c07838", "#e8a040",
               "#f8d058", "#f8f0a0", "#305820", "#509030", "#88c048", "#c0e878", "#183058",
               "#2858a0", "#4890e0", "#90c8f8", "#402868", "#7048a8", "#a880e0", "#601830",
               "#a83058", "#e868a0", "#6c4828", "#a07848"],
    "gameboy4": ["#0f380f", "#306230", "#8bac0f", "#9bbc0f"],
}


def load_palettes() -> dict:
    if not PALETTES_PATH.exists():
        PALETTES_PATH.write_text(json.dumps(DEFAULT_PALETTES, indent=2))
    return json.loads(PALETTES_PATH.read_text())


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
