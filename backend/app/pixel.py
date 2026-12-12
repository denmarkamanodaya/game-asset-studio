"""Pixel post-processor: SDXL output (1024 px) -> clean grid-sized pixel art.

Steps: downscale to a working size -> background removal (edge flood-fill on the background
colour) -> crop to content -> fit to the grid (box filter) -> palette quantisation (no dither)
-> snap to SNES RGB555 -> binary alpha + orphan-pixel cleanup -> optional 1 px outline."""
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from .palettes import hex_to_rgb, load_palettes

def work_size(grid_w: int, grid_h: int) -> int:
    """Working resolution for masking/cropping: at least 4x the target so the box filter has real pixels to
    average (256 for 64x64 sprites, 512 for 128x128 bosses), capped at 1024."""
    return int(min(1024, max(256, 4 * max(grid_w, grid_h))))


@dataclass
class PixelOptions:
    grid_w: int = 32
    grid_h: int = 32
    palette: str = "adaptive"      # 'adaptive' or a name in data/palettes.json
    colors: int = 24               # max colours (adaptive mode, or subset of a fixed palette)
    remove_bg: bool = True
    crop: bool = True
    bg_tolerance: int = 48         # RGB distance from the background colour
    outline: bool = False
    margin: int = 1                # empty pixels around a cropped sprite
    despeckle: bool = True         # remove isolated single-pixel colour noise
    main_subject: bool = True      # keep only the main figure (+ touching pieces)


def _bg_mask(rgb: np.ndarray, tol: int) -> np.ndarray:
    """True where pixel is background: connected to the border and close to the border colour."""
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int32)
    bg = np.median(border, axis=0)
    close = np.sqrt(((rgb.astype(np.int32) - bg) ** 2).sum(-1)) <= tol
    lab, _ = ndimage.label(close)                       # 4-connected regions of background-coloured pixels
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return np.isin(lab, edge[edge > 0])


def _components(fg: np.ndarray):
    """4-connected components of the foreground: (labels, [(area, y0, y1, x0, x1, label), ...]) with inclusive bounds."""
    lab, n = ndimage.label(fg)
    if n == 0:
        return lab, []
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    comps = [(int(areas[i + 1]), sl[0].start, sl[0].stop - 1, sl[1].start, sl[1].stop - 1, i + 1)
             for i, sl in enumerate(ndimage.find_objects(lab))]
    return lab, comps


def _main_subject(fg: np.ndarray, pad: int = 6) -> np.ndarray:
    """Keep the largest figure plus pieces overlapping its (padded) box, e.g. a held staff.
    Drops extra figures when SDXL draws a line-up instead of one character."""
    lab, comps = _components(fg)
    if len(comps) <= 1:
        return fg
    big = max(comps)
    _, by0, by1, bx0, bx1, _ = big
    by0, by1, bx0, bx1 = by0 - pad, by1 + pad, bx0 - pad, bx1 + pad
    keep = [c[5] for c in comps
            if c is big or not (c[2] < by0 or c[1] > by1 or c[4] < bx0 or c[3] > bx1)]
    return np.isin(lab, keep)


def _snap555(a: np.ndarray) -> np.ndarray:
    """Snap 8-bit channels to 5-bit (SNES) and expand back so 0x1f -> 0xff."""
    v = (a.astype(np.int32) >> 3)
    return ((v << 3) | (v >> 2)).astype(np.uint8)


def _quantize(rgb: np.ndarray, alpha: np.ndarray, opts: PixelOptions) -> np.ndarray:
    opaque = rgb[alpha]
    if len(opaque) == 0:
        return rgb
    if opts.palette == "adaptive":
        strip = Image.fromarray(opaque.reshape(1, -1, 3))
        q = strip.quantize(colors=max(2, min(256, opts.colors)), method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.NONE)
        pal = np.array(q.getpalette()[: 3 * len(q.getcolors())], np.uint8).reshape(-1, 3)
    else:
        pal_all = np.array([hex_to_rgb(c) for c in load_palettes()[opts.palette]], np.uint8)
        pal = pal_all
        if opts.colors < len(pal_all):
            # keep the N palette colours the image actually uses most
            d = ((opaque[:, None, :].astype(np.int32) - pal_all[None].astype(np.int32)) ** 2).sum(-1)
            counts = np.bincount(d.argmin(1), minlength=len(pal_all))
            pal = pal_all[np.argsort(-counts)[: opts.colors]]
    pal = _snap555(pal)
    flat = rgb.reshape(-1, 3).astype(np.int32)
    idx = ((flat[:, None, :] - pal[None].astype(np.int32)) ** 2).sum(-1).argmin(1)
    return pal[idx].reshape(rgb.shape)


def _despeckle(rgb: np.ndarray, alpha: np.ndarray, passes: int = 1) -> np.ndarray:
    """Replace an opaque pixel that matches none of its 4 neighbours with the most common
    neighbour colour when at least 3 neighbours agree. Removes single-pixel noise."""
    rgb = rgb.copy(); h, w = alpha.shape
    for _ in range(passes):
        key = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2]
        key = np.where(alpha, key, -1)
        p = np.pad(key, 1, constant_values=-1)
        nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]], -1)
        out = rgb.copy()
        lonely = alpha & ~(nb == key[..., None]).any(-1)    # matches none of its 4 neighbours
        for y, x in zip(*np.nonzero(lonely)):
            n = nb[y, x]
            vals, cnt = np.unique(n[n >= 0], return_counts=True)
            if len(cnt) and cnt.max() >= 3:
                v = int(vals[cnt.argmax()]); out[y, x] = (v >> 16 & 255, v >> 8 & 255, v & 255)
        rgb = out
    return rgb


def _clean_orphans(alpha: np.ndarray) -> np.ndarray:
    """Drop opaque pixels with no opaque 4-neighbour (stray specks)."""
    p = np.pad(alpha, 1)
    n = p[:-2, 1:-1].astype(int) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    return alpha & (n > 0)


def _outline(rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.pad(alpha, 1)
    near = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    ring = near & ~alpha
    rgb = rgb.copy(); rgb[ring] = (16, 8, 16)
    return rgb, alpha | ring


last_stats: dict = {}


def process(img: Image.Image, opts: PixelOptions) -> Image.Image:
    """Return an RGBA image of size grid_w x grid_h. Sets last_stats['bg_fraction']."""
    img = img.convert("RGB")
    if opts.remove_bg or opts.crop:
        W = work_size(opts.grid_w, opts.grid_h)
        work = img.resize((W, max(1, round(W * img.height / img.width))), Image.Resampling.BOX)
    else:
        W, work = img.width, img      # tiles / backdrops: box-filter straight from the full image
    rgb = np.asarray(work)
    fg = ~_bg_mask(rgb, opts.bg_tolerance) if opts.remove_bg else np.ones(rgb.shape[:2], bool)
    last_stats["bg_fraction"] = round(float(1 - fg.mean()), 3)

    if opts.crop and opts.remove_bg and fg.any():
        if opts.main_subject:
            fg = _main_subject(fg, pad=max(6, W // 40))
        ys, xs = np.where(fg)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        rgb, fg = rgb[y0:y1, x0:x1], fg[y0:y1, x0:x1]
        inner_w, inner_h = opts.grid_w - 2 * opts.margin, opts.grid_h - 2 * opts.margin
        s = min(inner_w / rgb.shape[1], inner_h / rgb.shape[0])
        tw, th = max(1, round(rgb.shape[1] * s)), max(1, round(rgb.shape[0] * s))
    else:
        tw, th = opts.grid_w, opts.grid_h

    # Premultiply so background colour doesn't bleed into edge pixels when averaging.
    a = fg.astype(np.float32)
    pm = Image.fromarray((rgb * a[..., None]).astype(np.uint8)).resize((tw, th), Image.Resampling.BOX)
    am = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((tw, th), Image.Resampling.BOX)) / 255.0
    small = np.asarray(pm).astype(np.float32) / np.maximum(am[..., None], 1e-3)
    small = np.clip(small, 0, 255).astype(np.uint8)
    alpha = am >= 0.5 if opts.remove_bg else np.ones((th, tw), bool)

    if opts.remove_bg:
        alpha = _clean_orphans(alpha)
    small = _quantize(small, alpha, opts)
    if opts.despeckle:
        small = _despeckle(small, alpha)
    if opts.outline and opts.remove_bg:
        # outline needs room: shrink handled by margin >= 1
        canvas_rgb = np.zeros((th + 2, tw + 2, 3), np.uint8); canvas_a = np.zeros((th + 2, tw + 2), bool)
        canvas_rgb[1:-1, 1:-1], canvas_a[1:-1, 1:-1] = small, alpha
        small, alpha = _outline(canvas_rgb, canvas_a)
        th, tw = alpha.shape

    out = np.zeros((opts.grid_h, opts.grid_w, 4), np.uint8)
    oy, ox = max(0, (opts.grid_h - th) // 2), max(0, (opts.grid_w - tw) // 2)
    if opts.crop and opts.remove_bg:
        oy = max(0, opts.grid_h - opts.margin - th)  # sprites stand on the bottom edge
    hh, ww = min(th, opts.grid_h), min(tw, opts.grid_w)
    out[oy:oy + hh, ox:ox + ww, :3] = small[:hh, :ww]
    out[oy:oy + hh, ox:ox + ww, 3] = np.where(alpha[:hh, :ww], 255, 0)
    return Image.fromarray(out, "RGBA")


def preview(img: Image.Image, scale: int = 8) -> Image.Image:
    return img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)


def color_count(img: Image.Image) -> int:
    a = np.asarray(img.convert("RGBA"))
    return len(np.unique(a[a[..., 3] > 0][:, :3], axis=0))
