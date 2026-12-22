"""Bilinen etiket hatalarını indeks ve bölme CSV'lerinde düzeltir (görüntü dosyalarına dokunmaz).

Düzeltme listesi data/label_fixes.csv içindedir: pattern (relpath üzerinde kabuk deseni), fruit, quality (boş = aynı
kalır), expect (bütün CSV'lerde toplam kaç satır eşleşmeli), note.

Bölmeler yeniden üretilmez: her görüntü aynı bölmede kalır, yalnızca etiketi değişir. Böylece düzeltilmiş koşular eski
koşularla aynı train/val/test görüntüleri üzerinde karşılaştırılabilir. Özgün dosyalar <ad>.orig.csv olarak saklanır.

Kullanım:
    python tools/fix_labels.py --fixes data/label_fixes.csv \
        data/splits/fruitnet/train.csv data/splits/fruitnet/val.csv data/splits/fruitnet/test.csv
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import FRUITS, QUALITIES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", help="relpath, fruit, quality sütunlu CSV'ler (indeks ya da bölmeler)")
    ap.add_argument("--fixes", default="data/label_fixes.csv")
    ap.add_argument("--dry-run", action="store_true", help="Yalnızca neyin değişeceğini yazar")
    args = ap.parse_args()

    fixes = pd.read_csv(args.fixes, dtype=str, comment="#").fillna("")
    frames = {p: pd.read_csv(p) for p in args.csvs}
    for p in frames:
        if Path(p).name.endswith(".orig.csv"):
            raise SystemExit(f"{p}: .orig.csv yedeği girdi olarak verilemez.")
    problems = []
    for _, fx in fixes.iterrows():
        if fx["fruit"] not in FRUITS or (fx["quality"] and fx["quality"] not in QUALITIES):
            raise SystemExit(f"Geçersiz düzeltme: {dict(fx)}")
        total = 0
        for p, df in frames.items():
            hit = df["relpath"].map(lambda r: fnmatch.fnmatchcase(r, fx["pattern"]))
            n = int(hit.sum())
            total += n
            if n:
                before = df.loc[hit].groupby(["fruit", "quality"]).size().to_dict()
                df.loc[hit, "fruit"] = fx["fruit"]
                if fx["quality"]:
                    df.loc[hit, "quality"] = fx["quality"]
                print(f"{Path(p).name}: {n} satır  {before} -> fruit={fx['fruit']}"
                      + (f", quality={fx['quality']}" if fx["quality"] else ""))
        print(f"'{fx['pattern']}': toplam {total} satır (beklenen {fx['expect'] or '?'})")
        if fx["expect"] and total != int(fx["expect"]):
            problems.append(f"'{fx['pattern']}': {total} satır eşleşti, {fx['expect']} bekleniyordu")
    if problems:
        raise SystemExit("HATA, hiçbir dosya yazılmadı:\n  " + "\n  ".join(problems)
                         + "\nDeseni ya da 'expect' değerini kontrol edin (bütün bölmeleri birlikte verin).")
    if args.dry_run:
        print("Deneme: dosyalar değiştirilmedi.")
        return
    for p, df in frames.items():
        if "fruit_idx" in df.columns:
            df["fruit_idx"] = df["fruit"].map({f: i for i, f in enumerate(FRUITS)})
        if "quality_idx" in df.columns:
            df["quality_idx"] = df["quality"].map({q: i for i, q in enumerate(QUALITIES)})
        backup = Path(p).with_name(Path(p).stem + ".orig.csv")
        if not backup.exists():  # ilk çalıştırmadaki özgün hali koru
            Path(p).replace(backup)
        df.to_csv(p, index=False)
        print(f"Yazıldı: {p}  (özgün: {backup.name})")


if __name__ == "__main__":
    main()
