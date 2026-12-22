"""Pi çekimlerinden etiketleme sayfaları üretir: her meyve kimliği için tüm görüntülerinin küçük resimlerini
tek bir sayfada toplar ve boş bir etiket şablonu yazar.

Etiketleme MEYVE düzeyindedir (görüntü düzeyinde değil). Kayra ve Yaman şablonu ayrı ayrı doldurur
(birbirinin etiketine bakmadan): data/labels/labels_kayra.csv ve data/labels/labels_yaman.csv

Kullanım:
    python src/make_label_sheets.py --capture-log data/pi_raw/capture_log.csv --root data/pi_raw \
        --out-dir data/labels
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

THUMB = 220
COLS = 6


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture-log", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    log = pd.read_csv(args.capture_log)
    root, out = Path(args.root), Path(args.out_dir)
    (out / "sheets").mkdir(parents=True, exist_ok=True)

    for fid, d in log.groupby("fruit_id"):
        paths = list(d["relpath"])[:24]
        rows = (len(paths) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * THUMB, rows * THUMB + 30), "white")
        ImageDraw.Draw(sheet).text((8, 8), f"{fid}  ({d['fruit'].iloc[0]}, {len(d)} görüntü)", fill="black")
        for k, rel in enumerate(paths):
            im = Image.open(root / rel).convert("RGB")
            im.thumbnail((THUMB, THUMB))
            sheet.paste(im, ((k % COLS) * THUMB, 30 + (k // COLS) * THUMB))
        sheet.save(out / "sheets" / f"{fid}.jpg", quality=88)

    tmpl = log.groupby("fruit_id").agg(fruit=("fruit", "first")).reset_index()
    tmpl["quality"] = ""
    tmpl["note"] = ""
    tmpl.to_csv(out / "labels_template.csv", index=False)
    print(f"{tmpl.shape[0]} meyve için sayfa üretildi: {out / 'sheets'}")
    print(f"Şablon: {out / 'labels_template.csv'}  ->  quality sütununa 'good' ya da 'bad' yazın.")
    print("Kayra: labels_kayra.csv, Yaman: labels_yaman.csv olarak kaydedin. Birbirinizin etiketine bakmayın.")


if __name__ == "__main__":
    main()
