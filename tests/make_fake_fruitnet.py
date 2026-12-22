"""Kodları denemek için FruitNet'e benzer küçük sahte bir klasör üretir (gerçek veri yerine geçmez).

Her meyve rengi farklı bir daire; kötü kalitede koyu lekeler var. Bazı görüntülerin
neredeyse aynı kopyaları da eklenir, böylece dedup_phash.py sınanır.

Kullanım:
    python tests/make_fake_fruitnet.py --out /tmp/fake_fruitnet --per-class 30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLORS = {"Apple": (200, 30, 30), "Banana": (230, 210, 40), "Guava": (120, 180, 60),
          "Orange": (240, 140, 20), "Lime": (90, 200, 40), "Pomegranate": (150, 20, 40)}
QUAL_DIRS = {"Good": "Good Quality_Fruits", "Bad": "Bad Quality_Fruits", "Mixed": "Mixed Qualit_Fruits"}


def draw(color, bad: bool, rng) -> Image.Image:
    bg = tuple(int(v) for v in rng.integers(150, 255, 3))
    im = Image.new("RGB", (256, 256), bg)
    d = ImageDraw.Draw(im)
    cx, cy, r = (int(v) for v in (rng.integers(100, 156), rng.integers(100, 156), rng.integers(50, 90)))
    jitter = rng.integers(-25, 25, 3)
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=tuple(int(np.clip(c + j, 0, 255)) for c, j in zip(color, jitter)))
    if bad:
        for _ in range(int(rng.integers(3, 7))):
            sx, sy, sr = (int(v) for v in (cx + rng.integers(-r // 2, r // 2), cy + rng.integers(-r // 2, r // 2), rng.integers(6, 16)))
            d.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(50, 35, 20))
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=30)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    root = Path(args.out)
    for fruit, color in COLORS.items():
        for q, qdir in QUAL_DIRS.items():
            folder = root / qdir / f"{fruit}_{q}"
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(args.per_class):
                im = draw(color, bad=(q == "Bad"), rng=rng)
                im.save(folder / f"IMG_{i:04d}.jpg", quality=92)
                if i % 10 == 0:  # yakın kopya
                    arr = np.asarray(im).astype(np.int16) + rng.integers(-3, 4, (256, 256, 3))
                    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(folder / f"IMG_{i:04d}_dup.jpg", quality=90)
    print(f"Sahte FruitNet: {root}")


if __name__ == "__main__":
    main()
