"""Algısal hash (pHash) ile yakın kopya görüntüleri bulur ve kopya kümelerine group_id verir.

Aynı kümedeki görüntüler bölme sırasında hep aynı tarafa (eğitim/doğrulama/test) düşer.
Böylece aynı meyvenin neredeyse aynı fotoğrafları hem eğitimde hem testte bulunmaz.

Kullanım:
    python src/dedup_phash.py --index data/fruitnet_index.csv --root /veri/FruitNet \
        --out data/fruitnet_index_dedup.csv --threshold 6
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    """uint64 dizisindeki her elemanın 1 bit sayısı."""
    if hasattr(np, "bitwise_count"):  # NumPy >= 2.0
        return np.bitwise_count(x).astype(np.int32)
    return _POPCOUNT8[x.view(np.uint8).reshape(-1, 8)].sum(axis=1).astype(np.int32)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=int, default=6,
                    help="Hamming mesafesi eşiği (64 bit pHash; 0 = birebir aynı). Varsayılan 6.")
    ap.add_argument("--pairs-out", default=None, help="Bulunan kopya çiftlerinin CSV'si (gözle kontrol için)")
    args = ap.parse_args()

    df = pd.read_csv(args.index)
    root = Path(args.root)
    n = len(df)
    print(f"{n} görüntünün pHash'i hesaplanıyor...")
    hashes = np.empty(n, dtype=np.uint64)
    for i, rel in enumerate(df["relpath"]):
        h = imagehash.phash(Image.open(root / rel).convert("RGB"))
        hashes[i] = np.uint64(int(str(h), 16))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n}")

    uf = UnionFind(n)
    pairs = []
    for i in range(n - 1):
        d = popcount64(hashes[i] ^ hashes[i + 1:])
        for j in np.nonzero(d <= args.threshold)[0]:
            jj = i + 1 + int(j)
            uf.union(i, jj)
            pairs.append((i, jj, int(d[j])))

    roots = [uf.find(i) for i in range(n)]
    root_to_gid = {r: g for g, r in enumerate(dict.fromkeys(roots))}
    df["group_id"] = [f"g{root_to_gid[r]:05d}" for r in roots]
    df["group_size"] = df.groupby("group_id")["relpath"].transform("size")

    cross = [(i, j, d) for i, j, d in pairs
             if (df.at[i, "fruit"], df.at[i, "quality"]) != (df.at[j, "fruit"], df.at[j, "quality"])]
    multi = df[df["group_size"] > 1]
    print(f"\nEşik: Hamming <= {args.threshold}")
    print(f"Kopya çifti: {len(pairs)}")
    print(f"Birden fazla görüntü içeren küme: {multi['group_id'].nunique()} "
          f"(bu kümelerdeki görüntü: {len(multi)})")
    print(f"En büyük küme: {int(df['group_size'].max())} görüntü "
          f"(yüzlerce görüntülük bir küme çıkarsa eşik fazla gevşektir; --threshold'u düşürün)")
    print(f"Farklı etiketli kopya çifti (etiket gürültüsü adayı): {len(cross)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Yazıldı: {args.out}")

    if args.pairs_out:
        pdf = pd.DataFrame(
            [{"a": df.at[i, "relpath"], "b": df.at[j, "relpath"], "hamming": d,
              "label_a": f"{df.at[i, 'fruit']}/{df.at[i, 'quality']}",
              "label_b": f"{df.at[j, 'fruit']}/{df.at[j, 'quality']}"} for i, j, d in pairs]
        ).sort_values("hamming")
        pdf.to_csv(args.pairs_out, index=False)
        print(f"Kopya çiftleri: {args.pairs_out} (en benzerden başlayarak 10 tanesine gözle bakın)")


if __name__ == "__main__":
    main()
