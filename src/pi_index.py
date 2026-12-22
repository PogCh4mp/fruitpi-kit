"""Pi çekim kaydını kesinleşmiş etiketlerle birleştirir ve meyve kimliğine göre ince ayar bölmesi üretir.

Çıktılar:
    data/pi_index.csv            -> tüm Pi seti (değerlendirme için; group_id = fruit_id)
    data/splits/pi_ft/train.csv  -> ince ayar eğitimi (meyvelerin ~%15'i)
    data/splits/pi_ft/val.csv    -> ince ayar doğrulaması (meyvelerin ~%5'i)
    data/splits/pi_ft/test.csv   -> kalan meyveler + tüm armutlar (ince ayar sonrası test)

Kullanım:
    python src/pi_index.py --capture-log data/pi_raw/capture_log.csv --agreed data/labels/agreed.csv \
        --adjudicated data/labels/disagreements.csv --out data/pi_index.csv --ft-dir data/splits/pi_ft
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import FRUITS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture-log", required=True)
    ap.add_argument("--agreed", required=True)
    ap.add_argument("--adjudicated", default=None, help="'final' sütunu doldurulmuş disagreements.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default=None,
                    help="fruit_id,physical_id sütunlu CSV: aynı fiziksel meyvenin iki hali (ör. taze AP01 ve bozulmuş "
                         "AP07) aynı physical_id'yi alır. group_id = physical_id olur; bölme ve bootstrap bu birimle yapılır.")
    ap.add_argument("--ft-dir", default=None)
    ap.add_argument("--ft-frac", type=float, default=0.2, help="İnce ayara ayrılacak meyve oranı")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    log = pd.read_csv(args.capture_log, dtype={"timestamp": str})
    n_raw = len(log)
    # 'r' ile tekrar çekilen açılar: aynı meyve/koşul/açı için en son çekim kalır
    log = (log.sort_values("timestamp")
              .drop_duplicates(subset=["fruit_id", "lighting", "background", "angle"], keep="last"))
    if len(log) < n_raw:
        print(f"Tekrar çekilmiş {n_raw - len(log)} eski görüntü satırı dışarıda bırakıldı.")
    labels = pd.read_csv(args.agreed)[["fruit_id", "quality"]]
    if args.adjudicated and Path(args.adjudicated).exists():
        adj = pd.read_csv(args.adjudicated, dtype=str).fillna("")
        adj = adj[adj["final"].str.strip() != ""]
        labels = pd.concat([labels, adj.rename(columns={"final": "quality"})[["fruit_id", "quality"]]])
    labels["quality"] = labels["quality"].str.strip().str.lower()

    df = log.merge(labels, on="fruit_id", how="left")
    unl = df[df["quality"].isna()]["fruit_id"].unique()
    if len(unl):
        print(f"UYARI: etiketi kesinleşmemiş meyveler dışarıda bırakıldı: {sorted(unl)}")
    df = df[df["quality"].notna()].copy()
    df["group_id"] = df["fruit_id"]
    if args.pairs:
        pairs = pd.read_csv(args.pairs, dtype=str, comment="#")
        phys = dict(zip(pairs["fruit_id"].str.strip(), pairs["physical_id"].str.strip()))
        df["group_id"] = df["fruit_id"].map(phys).fillna(df["fruit_id"])
        both = df.groupby("group_id")["fruit_id"].nunique()
        print(f"Eşleme: {int((both > 1).sum())} fiziksel meyve birden çok ID ile sette "
              f"({df['group_id'].nunique()} fiziksel meyve, {df['fruit_id'].nunique()} ID)")
    df["source"] = "pi"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Pi seti: {len(df)} görüntü, {df['fruit_id'].nunique()} meyve -> {args.out}")
    print(df.groupby(["fruit", "quality"])["fruit_id"].nunique().unstack(fill_value=0))

    if args.ft_dir:
        rng = np.random.default_rng(args.seed)
        # Bölme birimi group_id (fiziksel meyve): bir meyvenin taze ve bozulmuş hali hep aynı tarafa düşer.
        # Eşleme yoksa group_id = fruit_id ve katman (meyve, kalite) olur, eskisiyle aynı.
        fruits = df.groupby("group_id").agg(fruit=("fruit", "first"),
                                            quality=("quality", lambda q: "+".join(sorted(set(q))))).reset_index()
        ft_ids, ft_val_ids = [], []
        for (fruit, _q), d in fruits[fruits["fruit"].isin(FRUITS)].groupby(["fruit", "quality"]):
            ids = list(rng.permutation(d["group_id"].to_numpy()))
            # Eşleme varken tek kalan katmanlar (eşsiz meyve, ör. BN06 ya da BN07) testte kalır; yoksa hepsi ince ayara giderdi
            k = 0 if (args.pairs and len(ids) == 1) else max(1, round(args.ft_frac * len(ids)))
            chosen = ids[:k]
            n_val = max(1, round(0.25 * k)) if k >= 2 else 0
            ft_val_ids += chosen[:n_val]
            ft_ids += chosen[n_val:]
        if not ft_val_ids and len(ft_ids) > 1:
            ft_val_ids.append(ft_ids.pop())  # doğrulama seti boş kalmasın
        out = Path(args.ft_dir)
        out.mkdir(parents=True, exist_ok=True)
        df[df["group_id"].isin(ft_ids)].to_csv(out / "train.csv", index=False)
        df[df["group_id"].isin(ft_val_ids)].to_csv(out / "val.csv", index=False)
        test = df[~df["group_id"].isin(ft_ids + ft_val_ids)]
        test.to_csv(out / "test.csv", index=False)
        print(f"İnce ayar bölmesi: eğitim {len(ft_ids)} meyve, doğrulama {len(ft_val_ids)} meyve, "
              f"test {test['group_id'].nunique()} meyve (fiziksel meyve bazında) -> {out}")


if __name__ == "__main__":
    main()
