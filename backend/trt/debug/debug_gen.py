import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from backend.app import generator
from backend.app.templates import build_prompt
pos, neg = build_prompt("sprite", "fire mage, red robe, staff")
b = int(sys.argv[2]) if len(sys.argv) > 2 else 4
imgs, info = generator.generate(pos, neg, seed=44, steps=30, cfg=7, sampler="dpmpp_2m_karras", batch=b, width=1024, height=1024,
                                backend=sys.argv[1])
print(info)
for i, im in enumerate(imgs):
    im.resize((256, 256)).save(ROOT / f"outputs/_dbg_{sys.argv[1]}_{i}.png")
