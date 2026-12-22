"""Bilinen etiket hatalarını indeks ve bölme CSV'lerinde düzeltir (görüntü dosyalarına dokunmaz).

Düzeltme listesi data/label_fixes.csv içindedir: pattern (relpath üzerinde kabuk deseni), fruit, quality (boş = aynı
kalır), expect (bütün CSV'lerde toplam kaç satır eşleşmeli), note.

Bölmeler yeniden üretilmez: her görüntü aynı bölmede kalır, yalnızca etiketi değişir. Böylece düzeltilmiş koşular eski
koşularla aynı train/val/test görüntüleri üzerinde karşılaştırılabilir. Özgün dosyalar <ad>.orig.csv olarak saklanır.

Kullanım:
    python tools/fix_labels.py --fixes data/label_fixes.csv \
        data/splits/fruitnet/train.csv data/splits/fruitnet/val.csv data/splits/fruitnet/test.csv
    # önce bakmak için: --dry-run --sheet kontrol.jpg --root /veri/FruitNet (eşleşen görüntüleri tek resimde gösterir)
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import FRUITS, QUALITIES, center_square_crop  # noqa: E402


def contact_sheet(items: list[tuple[str, str]], root: str, out: str, cell: int = 260, cols: int = 5) -> None:
    """Eşleşen görüntüleri (relpath, başlık) tek resimde dizer; etiketin gözle doğrulanması için."""
    rows = -(-len(items) // cols)
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 34)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (rel, title) in enumerate(items):
        x, y = (i % cols) * cell, (i // cols) * (cell + 34)
        img = center_square_crop(Image.open(Path(root) / rel).convert("RGB")).resize((cell - 6, cell - 6))
        sheet.paste(img, (x + 3, y + 3))
        draw.text((x + 5, y + cell), f"{i + 1}. {Path(rel).name}\n{title}", fill="black")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print(f"Kontrol görseli: {out} ({len(items)} görüntü)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", help="relpath, fruit, quality sütunlu CSV'ler (indeks ya da bölmeler)")
    ap.add_argument("--fixes", default="data/label_fixes.csv")
    ap.add_argument("--dry-run", action="store_true", help="Yalnızca neyin değişeceğini yazar")
    ap.add_argument("--sheet", default=None, help="Eşleşen görüntülerin kontrol görseli (.jpg); --root ister")
    ap.add_argument("--root", default=None, help="FruitNet kök klasörü (yalnız --sheet için)")
    args = ap.parse_args()
    if args.sheet and not args.root:
        ap.error("--sheet için --root gerekli")

    fixes = pd.read_csv(args.fixes, dtype=str, comment="#").fillna("")
    frames = {p: pd.read_csv(p) for p in args.csvs}
    for p in frames:
        if Path(p).name.endswith(".orig.csv"):
            raise SystemExit(f"{p}: .orig.csv yedeği girdi olarak verilemez.")
    problems, matched = [], []
    for _, fx in fixes.iterrows():
        if fx["fruit"] not in FRUITS or (fx["quality"] and fx["quality"] not in QUALITIES):
            raise SystemExit(f"Geçersiz düzeltme: {dict(fx)}")
        total = 0
        for p, df in frames.items():
            hit = df["relpath"].map(lambda r: fnmatch.fnmatchcase(r, fx["pattern"]))
            n = int(hit.sum())
            total += n
            if n:
                matched += [(r, f"{Path(p).stem}: {f}/{q} -> {fx['fruit']}/{fx['quality'] or q}") for r, f, q in
                            df.loc[hit, ["relpath", "fruit", "quality"]].itertuples(index=False)]
                before = df.loc[hit].groupby(["fruit", "quality"]).size().to_dict()
                df.loc[hit, "fruit"] = fx["fruit"]
                if fx["quality"]:
                    df.loc[hit, "quality"] = fx["quality"]
                print(f"{Path(p).name}: {n} satır  {before} -> fruit={fx['fruit']}"
                      + (f", quality={fx['quality']}" if fx["quality"] else ""))
        print(f"'{fx['pattern']}': toplam {total} satır (beklenen {fx['expect'] or '?'})")
        if fx["expect"] and total != int(fx["expect"]):
            problems.append(f"'{fx['pattern']}': {total} satır eşleşti, {fx['expect']} bekleniyordu")
    if args.sheet and matched:
        contact_sheet(matched, args.root, args.sheet)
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
