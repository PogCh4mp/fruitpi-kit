"""Çok görevli (meyve türü + kalite) model eğitimi.

FruitQ-GradeX ayarları varsayılandır: kayıp ağırlıkları 1,5 (meyve) / 1,0 (kalite),
Adam + üçgen döngüsel öğrenme oranı (1e-5 ile 1e-3 arası, adım 2000), 50 epok, batch 32.
En iyi model DOĞRULAMA kaybına göre seçilir; test seti burada hiç kullanılmaz.

Örnekler:
    # FruitQ-GradeX yeniden uygulaması
    python src/train.py --split-dir data/splits/fruitnet --root /veri/FruitNet --backbone fruitq --out runs/fruitq

    # Hafif ön eğitimli omurga
    python src/train.py --split-dir data/splits/fruitnet --root /veri/FruitNet --backbone mobilenetv3s --out runs/mnv3s

    # Pi seti ile ince ayar (C deneyi): eğitilmiş modelden başlar, armut otomatik dışarıda kalır
    python src/train.py --split-dir data/splits/pi_ft --root data/pi_raw --init-model runs/fruitq/best.keras \
        --epochs 15 --step-size 200 --out runs/fruitq_pi_ft
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import keras
import pandas as pd
import tensorflow as tf

from common import FRUITS, IMG_SIZE, QUALITIES, save_json
from data import filter_known, make_dataset
from model import BACKBONES, build_model
from schedules import TriangularCLR


def kit_commit() -> str | None:
    """Kitin git commit numarası; yerel değişiklik varsa '-dirty' eklenir. Zip'ten açıldıysa None."""
    try:
        r = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=Path(__file__).parent,
                           capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout.strip() or None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", required=True, help="train.csv ve val.csv içeren klasör")
    ap.add_argument("--root", required=True, help="relpath'lerin göreli olduğu kök klasör")
    ap.add_argument("--backbone", choices=BACKBONES, default="fruitq")
    ap.add_argument("--weights", default="imagenet", help="Ön eğitimli omurgalar için 'imagenet' ya da 'none'")
    ap.add_argument("--init-model", default=None, help="İnce ayar için başlangıç modeli (.keras)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--base-lr", type=float, default=None)
    ap.add_argument("--max-lr", type=float, default=None)
    ap.add_argument("--step-size", type=int, default=2000)
    ap.add_argument("--fruit-weight", type=float, default=1.5)
    ap.add_argument("--quality-weight", type=float, default=1.0)
    ap.add_argument("--no-aug", action="store_true", help="Geometrik + fotometrik artırmayı kapatır (gri artırma hariç)")
    ap.add_argument("--gray-p", type=float, default=0.0,
                    help="Görüntüyü gri tona çevirme olasılığı, bütün sınıflarda (karar 15.12: 0.1-0.2); --no-aug'dan bağımsız")
    ap.add_argument("--class-weight", action="store_true",
                    help="İki kafada ters frekans örnek ağırlıkları (karar 15.12)")
    ap.add_argument("--max-train", type=int, default=None, help="Hızlı deneme için eğitim satırı sınırı")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    keras.utils.set_random_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    split = Path(args.split_dir)
    train_df = filter_known(pd.read_csv(split / "train.csv"))
    val_df = filter_known(pd.read_csv(split / "val.csv"))
    if args.max_train:
        train_df = train_df.sample(min(args.max_train, len(train_df)), random_state=args.seed)
    print(f"Eğitim: {len(train_df)}  Doğrulama: {len(val_df)}")

    pretrained_like = args.init_model is not None or args.backbone != "fruitq"
    base_lr = args.base_lr if args.base_lr is not None else (1e-6 if pretrained_like else 1e-5)
    max_lr = args.max_lr if args.max_lr is not None else (1e-4 if pretrained_like else 1e-3)

    if args.init_model:
        model = keras.models.load_model(args.init_model, compile=False)
        print(f"Başlangıç modeli yüklendi: {args.init_model}")
    else:
        weights = None if args.weights.lower() == "none" else args.weights
        model = build_model(args.backbone, weights=weights)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TriangularCLR(base_lr, max_lr, args.step_size)),
        loss={"fruit": keras.losses.SparseCategoricalCrossentropy(),
              "quality": keras.losses.SparseCategoricalCrossentropy()},
        loss_weights={"fruit": args.fruit_weight, "quality": args.quality_weight},
        metrics={"fruit": ["accuracy"], "quality": ["accuracy"]},
    )

    train_ds = make_dataset(train_df, args.root, args.batch, training=True, augment=not args.no_aug, seed=args.seed,
                            gray_p=args.gray_p, balance=args.class_weight)
    val_ds = make_dataset(val_df, args.root, args.batch, training=False)

    save_json({
        "backbone": model.name if args.init_model else args.backbone,
        "fruits": FRUITS, "qualities": QUALITIES, "img_size": IMG_SIZE,
        "input_range": "0-255 float32, RGB, center square crop, bilinear resize",
        **vars(args),
        # komut satırı değerlerinin üzerine, gerçekten kullanılan değerler yazılır
        "base_lr": base_lr, "max_lr": max_lr,
        "weights": args.weights if args.backbone != "fruitq" and not args.init_model else None,
        "n_train": len(train_df), "n_val": len(val_df),
        "tensorflow": tf.__version__, "keras": keras.__version__, "kit_commit": kit_commit(),
    }, out / "config.json")

    callbacks = [
        keras.callbacks.ModelCheckpoint(str(out / "best.keras"), monitor="val_loss", save_best_only=True),
        keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)
    model.save(out / "last.keras")

    best = keras.models.load_model(out / "best.keras")  # schedules içe aktarıldığı için yüklenir
    res = best.evaluate(val_ds, return_dict=True, verbose=0)
    print("En iyi modelin doğrulama sonuçları:", {k: round(float(v), 4) for k, v in res.items()})
    hist = pd.read_csv(out / "history.csv")
    print(f"En iyi epok (val_loss): {int(hist['val_loss'].idxmin()) + 1}")
    print(f"Kaydedildi: {out}/best.keras, last.keras, history.csv, config.json")


if __name__ == "__main__":
    main()
