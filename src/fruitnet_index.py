"""FruitNet klasörünü tarayıp indeks CSV'si üretir.

Meyve türü ve kalite, klasör/dosya adlarından okunur (ör. "Bad Quality_Fruits/Apple_Bad/x.jpg").
Karışık ("mixed") kalite, FruitQ-GradeX'te olduğu gibi dışarıda bırakılır.

Kullanım:
    python src/fruitnet_index.py --root /veri/FruitNet --out data/fruitnet_index.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import FRUITNET_FRUITS, FRUITS, IMAGE_EXTS, QUALITIES

QUALITY_TOKENS = {"good": "good", "bad": "bad", "mixed": "mixed"}


def detect(parts: list[str], vocabulary: list[str]) -> str | None:
    """Yolun en derin klasöründen başlayarak sözlükteki ilk eşleşmeyi döndürür."""
    for part in reversed(parts):
        low = part.lower()
        hits = [v for v in vocabulary if v in low]
        if len(hits) == 1:
            return hits[0]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="FruitNet'in açıldığı klasör")
    ap.add_argument("--out", default="data/fruitnet_index.csv")
    ap.add_argument("--fruits", nargs="+", default=FRUITS,
                    help=f"Alınacak meyveler (varsayılan: {' '.join(FRUITS)})")
    args = ap.parse_args()

    root = Path(args.root)
    rows, skipped = [], 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = p.relative_to(root)
        dir_parts = list(rel.parts[:-1])
        fruit = detect(dir_parts, FRUITNET_FRUITS)
        quality = detect(dir_parts, list(QUALITY_TOKENS))
        if fruit is None or quality is None:
            skipped += 1
            continue
        rows.append({"relpath": rel.as_posix(), "fruit": fruit, "quality": quality})

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("Hiç görüntü bulunamadı. --root yolunu ve klasör adlarını kontrol edin.")

    print(f"Bulunan görüntü: {len(df)}  (meyve/kalite okunamayan: {skipped})")
    print("\nTüm FruitNet (mixed dahil):")
    print(pd.crosstab(df["fruit"], df["quality"], margins=True))

    df = df[(df["quality"] != "mixed") & (df["fruit"].isin(args.fruits))].copy()
    df["fruit_idx"] = df["fruit"].map({f: i for i, f in enumerate(FRUITS)})
    df["quality_idx"] = df["quality"].map({q: i for i, q in enumerate(QUALITIES)})
    df["source"] = "fruitnet"
    df = df.reset_index(drop=True)

    print(f"\nSeçilen alt küme ({', '.join(args.fruits)}; mixed hariç): {len(df)} görüntü")
    print(pd.crosstab(df["fruit"], df["quality"], margins=True))
    print("\nFruitQ-GradeX Tablo I ile karşılaştırın (toplam 9.146 bekleniyor).")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Yazıldı: {args.out}")


if __name__ == "__main__":
    main()
