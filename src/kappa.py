"""İki etiketleyici arasındaki uyumu (Cohen kappa) hesaplar; anlaşılan ve anlaşmazlık olan meyveleri ayırır.

Anlaşmazlıklar disagreements.csv'ye yazılır. Özgün Hoca 'final' sütununu (good/bad) doldurur.

Kullanım:
    python src/kappa.py --a data/labels/labels_kayra.csv --b data/labels/labels_yaman.csv --out-dir data/labels
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

VALID = {"good", "bad"}


def read_labels(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).fillna("")
    df["quality"] = df["quality"].str.strip().str.lower()
    bad = df[~df["quality"].isin(VALID)]
    if len(bad):
        raise SystemExit(f"{path}: geçersiz ya da boş etiket(ler): {list(bad['fruit_id'])[:10]}")
    return df[["fruit_id", "quality"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    a, b = read_labels(args.a), read_labels(args.b)
    m = a.merge(b, on="fruit_id", suffixes=("_a", "_b"))
    missing = set(a["fruit_id"]) ^ set(b["fruit_id"])
    if missing:
        print(f"UYARI: yalnız bir etiketleyicide olan meyveler: {sorted(missing)}")

    kappa = cohen_kappa_score(m["quality_a"], m["quality_b"])
    agree = m[m["quality_a"] == m["quality_b"]]
    disagree = m[m["quality_a"] != m["quality_b"]].copy()
    disagree["final"] = ""

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    agree.rename(columns={"quality_a": "quality"})[["fruit_id", "quality"]].to_csv(out / "agreed.csv", index=False)
    disagree.to_csv(out / "disagreements.csv", index=False)
    print(f"Ortak meyve: {len(m)}  Uyum: {len(agree)}  Anlaşmazlık: {len(disagree)}")
    print(f"Cohen kappa: {kappa:.3f}  (bildiride raporlanır)")
    print(pd.crosstab(m["quality_a"], m["quality_b"], rownames=["A"], colnames=["B"]))
    if len(disagree):
        print(f"{out / 'disagreements.csv'} dosyasındaki 'final' sütununu doldurun.")


if __name__ == "__main__":
    main()
