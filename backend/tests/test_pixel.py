"""Run: python backend/tests/test_pixel.py from the project root (uses .venv python)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.app import pixel, spritesheet  # noqa: E402


def synthetic():
    im = Image.new("RGB", (1024, 1024), (250, 250, 248))
    d = ImageDraw.Draw(im)
    d.ellipse((430, 180, 590, 340), fill=(240, 200, 170))          # head
    d.polygon([(380, 860), (512, 300), (650, 860)], fill=(200, 40, 40))  # red robe
    d.rectangle((660, 200, 690, 880), fill=(120, 80, 40))          # staff
    return im


def test_sprite_32():
    out = pixel.process(synthetic(), pixel.PixelOptions(grid_w=32, grid_h=32, colors=8))
    a = np.asarray(out)
    assert out.size == (32, 32) and out.mode == "RGBA"
    assert a[0, 0, 3] == 0 and a[16, 16, 3] == 255             # transparent corner, opaque body
    assert set(np.unique(a[..., 3])) <= {0, 255}                 # binary alpha
    assert pixel.color_count(out) <= 8
    rgb = a[a[..., 3] > 0][:, :3]
    assert ((rgb >> 3 << 3 | rgb >> 5) == rgb).all()             # RGB555-snapped


def test_sizes_and_palette():
    for g in (16, 48, 64, 128):
        assert pixel.process(synthetic(), pixel.PixelOptions(grid_w=g, grid_h=g)).size == (g, g)
    field = pixel.process(synthetic(), pixel.PixelOptions(grid_w=32, grid_h=48))
    assert field.size == (32, 48) and np.asarray(field)[-2, :, 3].any()      # stands on the bottom edge
    wide = pixel.process(Image.new("RGB", (1344, 768), (40, 90, 160)), pixel.PixelOptions(
        grid_w=640, grid_h=360, remove_bg=False, crop=False, colors=48))
    assert wide.size == (640, 360) and np.asarray(wide)[..., 3].min() == 255
    out = pixel.process(synthetic(), pixel.PixelOptions(palette="snes32", colors=6))
    assert pixel.color_count(out) <= 6
    tile = pixel.process(synthetic(), pixel.PixelOptions(remove_bg=False, crop=False))
    assert np.asarray(tile)[..., 3].min() == 255


def test_main_subject_drops_extra_figure():
    im = synthetic(); ImageDraw.Draw(im).ellipse((40, 700, 140, 980), fill=(30, 140, 60))   # second, smaller figure
    a = np.asarray(pixel.process(im, pixel.PixelOptions(grid_w=64, grid_h=64, colors=8)))
    rgb = a[a[..., 3] > 0][:, :3].astype(int)
    assert not ((rgb[:, 1] > rgb[:, 0] + 60) & (rgb[:, 1] > rgb[:, 2] + 60)).any()   # no green left


def test_sheet():
    ims = [("a", Image.new("RGBA", (32, 32)), {}), ("b", Image.new("RGBA", (32, 32)), {})]
    sheet, meta = spritesheet.pack(ims, columns=8)
    assert sheet.size == (64, 32) and meta["frames"][1]["x"] == 32


if __name__ == "__main__":
    test_sprite_32(); test_sizes_and_palette(); test_main_subject_drops_extra_figure(); test_sheet()
    pixel.preview(pixel.process(synthetic(), pixel.PixelOptions(colors=8))).save("outputs/_synthetic_preview.png")
    print("all ok")
