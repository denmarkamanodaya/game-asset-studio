"""GPU preprocessing with NVIDIA DALI (Linux-only: run inside the Triton container, see README).
raw/*.png (any size, e.g. 32x32 sprites) -> nearest-neighbour upscale to fit 1024 -> pad/centre to 1024x1024 white
-> original + horizontal flip -> prep/*.npy (uint8 HWC) + caption copies.
Usage: python3 dali_preprocess.py /work/data/lora/ffpx [size]"""
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from nvidia.dali import fn, pipeline_def, types

root = Path(sys.argv[1]); SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
raw, prep = root / "raw", root / "prep"
if prep.exists():
    shutil.rmtree(prep)
prep.mkdir(parents=True)
files = sorted(p.name for p in raw.glob("*.png"))
BATCH = 8


@pipeline_def(batch_size=BATCH, num_threads=4, device_id=0)
def pipe():
    enc, _ = fn.readers.file(file_root=str(raw), files=files, random_shuffle=False, name="reader")
    img = fn.decoders.image(enc, device="mixed", output_type=types.RGB)            # nvJPEG / GPU decode
    img = fn.resize(img, resize_longer=SIZE, interp_type=types.INTERP_NN)          # keep hard pixel edges
    img = fn.crop(img, crop=(SIZE, SIZE), out_of_bounds_policy="pad", fill_values=255)  # centre, white pad
    flip = fn.flip(img, horizontal=1)                                              # augmentation
    return img, flip


p = pipe(); p.build()
t = time.perf_counter(); n = 0
while n < len(files):
    a, b = p.run()
    a, b = a.as_cpu(), b.as_cpu()
    for i in range(len(a)):
        if n >= len(files):
            break
        stem = Path(files[n]).stem
        cap = (raw / f"{stem}.txt").read_text()
        for suffix, arr in (("", a.at(i)), ("_flip", b.at(i))):
            np.save(prep / f"{stem}{suffix}.npy", np.asarray(arr, dtype=np.uint8))
            (prep / f"{stem}{suffix}.txt").write_text(cap)
        n += 1
dt = time.perf_counter() - t
print(f"DALI: {len(files)} images -> {2 * len(files)} samples {SIZE}x{SIZE} in {dt:.2f} s "
      f"({len(files) / dt:.0f} img/s incl. host copy + .npy write)")
