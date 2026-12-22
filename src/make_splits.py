"""Gruplu ve tabakalı eğitim/doğrulama/test bölmesi (yaklaşık %70/%15/%15).

Aynı group_id'ye sahip görüntüler (yakın kopyalar ya da aynı fiziksel meyve) hep aynı bölmeye düşer.
Tabakalama meyve x kalite birleşimine göre yapılır.

Kullanım:
    python src/make_splits.py --index data/fruitnet_index_dedup.csv --out-dir data/splits/fruitnet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def take_fold(df: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """df'den yaklaşık frac oranında bir grup-katmanı ayırır: (kalan, ayrılan)."""
    n_splits = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    strata = df["fruit"] + "_" + df["quality"]
    rest_idx, held_idx = next(sgkf.split(df, strata, groups=df["group_id"]))
    return df.iloc[rest_idx], df.iloc[held_idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.index)
    if "group_id" not in df.columns:
        print("UYARI: group_id yok, her görüntü kendi grubu sayılıyor. Önce dedup_phash.py çalıştırın.")
        df["group_id"] = [f"r{i:06d}" for i in range(len(df))]

    rest, test = take_fold(df, args.test, args.seed)
    rest, val = take_fold(rest.reset_index(drop=True), args.val / (1 - args.test), args.seed + 1)
    train = rest

    for a, b, name in [(train, val, "eğitim-doğrulama"), (train, test, "eğitim-test"), (val, test, "doğrulama-test")]:
        overlap = set(a["group_id"]) & set(b["group_id"])
        assert not overlap, f"{name} arasında ortak grup var: {list(overlap)[:5]}"

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    total = len(df)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:5s}: {len(part):6d} görüntü (%{100 * len(part) / total:.1f}), "
              f"{part['group_id'].nunique()} grup")
        print(pd.crosstab(part["fruit"], part["quality"]).to_string(), "\n")
    print(f"Yazıldı: {out}/train.csv, val.csv, test.csv")
    print("KURAL: test.csv yalnız en sonda, bir kez kullanılır. Model seçimi val.csv ile yapılır.")


if __name__ == "__main__":
    main()
