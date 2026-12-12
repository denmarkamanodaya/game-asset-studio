"""Build a stand-in style dataset: SDXL + pixel-art-xl LoRA -> our pixel pipeline -> small game sprites/icons.
Replace/extend data/lora/<name>/raw/ with your own art later (PNG + same-name .txt caption).
Usage (from backend/lora):  python make_dataset.py [name]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from PIL import Image  # noqa: E402
from backend.app import generator, pixel  # noqa: E402
from backend.app.templates import ASSET_TYPES, build_prompt  # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else "ffpx"
TRIGGER = "ffpx style"
OUT = ROOT / "data" / "lora" / NAME / "raw"
OUT.mkdir(parents=True, exist_ok=True)
SPRITES = ["fire mage in a red robe", "ice knight in silver plate armour", "forest archer in a green hood",
           "white mage healer with a staff", "black mage with a pointed hat", "dwarf warrior with an axe",
           "thief with two daggers", "samurai with a katana", "dragoon with a long spear", "summoner with horns",
           "monk with bare fists", "bard with a lute", "pirate captain", "old wizard with a long beard",
           "royal princess in a gold dress", "armoured king with a crown", "blue slime monster", "goblin with a club",
           "skeleton soldier with a shield", "green dragon whelp", "bat demon", "stone golem", "ghost wraith",
           "orc chieftain", "mushroom creature", "fire elemental", "lizardman warrior", "giant crab"]
ICONS = ["iron longsword", "wooden round shield", "red healing potion", "blue ether bottle", "golden crown",
         "treasure chest", "magic scroll", "fire staff with a red gem", "leather boots", "steel helmet",
         "silver ring with a ruby", "bow and arrows", "spell book", "phoenix feather", "battle axe", "golden key"]


def run():
    jobs = [("sprite", s) for s in SPRITES] + [("icon", s) for s in ICONS]
    for i, (kind, subj) in enumerate(jobs):
        stem = f"{kind}_{i:03d}"
        if (OUT / f"{stem}.png").exists():
            continue
        pos, neg = build_prompt(kind, subj)
        t = ASSET_TYPES[kind]
        imgs, info = generator.generate(pos, neg, seed=1000 + i, steps=30, cfg=7.0, sampler="dpmpp_2m_karras",
                                        batch=1, width=t["width"], height=t["height"], backend="pytorch",
                                        lora="pixel-art-xl", lora_scale=1.0)
        opts = pixel.PixelOptions(grid_w=32, grid_h=32, colors=16, remove_bg=True, crop=True)
        px = pixel.process(imgs[0], opts)
        bgf = pixel.last_stats.get("bg_fraction", 1)
        flat = Image.new("RGB", px.size, (255, 255, 255))
        flat.paste(px, mask=px.split()[3])
        flat.save(OUT / f"{stem}.png")
        (OUT / f"{stem}.txt").write_text(f"{TRIGGER}, pixel art of a {subj}, "
                                         f"{'full body character sprite' if kind == 'sprite' else 'game item icon'}, white background")
        imgs[0].save(OUT.parent / f"_src_{stem}.jpg", quality=85)
        print(f"{stem} {info['gen_ms']} ms bg={bgf:.2f} {subj}", flush=True)


if __name__ == "__main__":
    run()
