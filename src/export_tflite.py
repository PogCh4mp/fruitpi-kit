"""Keras modelini Pi için TFLite'a (LiteRT) çevirir: FP32 ve INT8.

INT8 için temsilî veri olarak eğitim setinden görüntüler kullanılır (varsayılan 200).
Giriş ve çıkışlar float32 kalır; Pi tarafında ek dönüşüm gerekmez.

Kullanım:
    python src/export_tflite.py --model runs/fruitq/best.keras --rep-csv data/splits/fruitnet/train.csv \
        --root /veri/FruitNet --out-dir export/fruitq
    # Eğitim bitmeden Pi ölçüm hattını denemek için rastgele ağırlıklı model:
    python src/export_tflite.py --untrained --backbone fruitq --out-dir export/fruitq_untrained
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from common import FRUITS, IMG_SIZE, QUALITIES, save_json
from data import load_batch
from model import BACKBONES, build_model
from schedules import load_trained


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--untrained", action="store_true", help="Rastgele ağırlıklı model (yalnız süre ölçümü için)")
    ap.add_argument("--backbone", choices=BACKBONES, default="fruitq")
    ap.add_argument("--rep-csv", default=None, help="INT8 temsilî veri için CSV (ör. train.csv)")
    ap.add_argument("--root", default=None)
    ap.add_argument("--n-rep", type=int, default=200)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    if args.untrained:
        model = build_model(args.backbone, weights=None)
        print("UYARI: Rastgele ağırlıklı model. Yalnız gecikme/bellek/güç ölçümünü denemek içindir.")
    elif args.model:
        model = load_trained(args.model)
    else:
        raise SystemExit("--model ya da --untrained verin.")

    if args.rep_csv and args.root:
        df = pd.read_csv(args.rep_csv).sample(frac=1, random_state=0).head(args.n_rep)
        rep = load_batch([str(Path(args.root) / p) for p in df["relpath"]])
    else:
        print("UYARI: Temsilî veri verilmedi; INT8 ölçekleri rastgele görüntülerle çıkarılacak. "
              "Doğruluk ölçümü için gerçek eğitim görüntüleriyle yeniden çalıştırın.")
        rep = np.random.default_rng(0).uniform(0, 255, (args.n_rep, IMG_SIZE, IMG_SIZE, 3)).astype(np.float32)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    try:
        saved = tmp / "saved_model"
        model.export(str(saved), format="tf_saved_model", verbose=False)

        conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
        (out / "model_fp32.tflite").write_bytes(conv.convert())

        conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([rep[i:i + 1]] for i in range(len(rep)))
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        (out / "model_int8.tflite").write_bytes(conv.convert())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    save_json({"fruits": FRUITS, "qualities": QUALITIES, "img_size": IMG_SIZE,
               "input": "float32 RGB 0-255, center square crop, bilinear resize",
               "outputs": "çıkışlar boyutlarına göre ayırt edilir: 4 -> meyve, 2 -> kalite",
               "source_model": args.model or f"untrained:{args.backbone}"}, out / "labels.json")
    for f in ("model_fp32.tflite", "model_int8.tflite"):
        print(f"{f}: {(out / f).stat().st_size / 1e6:.2f} MB")
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
