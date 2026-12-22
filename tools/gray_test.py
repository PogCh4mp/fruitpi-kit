"""Gri ton kısayol testi: model "gri görüntü = iyi nar" kısayolunu öğrenmiş mi?

FruitNet'teki gri görüntülerin hepsi Pomegranate_Good sınıfında. Bu betik test görüntülerini renkli ve gri sürümleriyle
modele verir. Kısayol varsa nar olmayan görüntüler gri yapılınca "nar-iyi" tahmini alır.
Yöntem 15.12.2026 raporundakiyle aynıdır, sonuçlar karşılaştırılabilir:
  - görüntüler common.load_image ile okunur (224 x 224),
  - zaten gri olanlar ayrılır: ortalama |R-G| + |G-B| < 2,
  - kalanlar L = 0,299R + 0,587G + 0,114B ile gri yapılıp üç kanala kopyalanır.
Bu test model ya da ayar seçmek için kullanılmaz; yalnızca bir zaafı ölçer.

Kullanım:
    python tools/gray_test.py --csv data/splits/fruitnet/test.csv --root /veri/FruitNet --out-dir results/gri_ton_v2 \
        --models fruitq=runs/fruitq_aug_v2/best.keras fruitq_noaug=runs/fruitq_noaug_v2/best.keras
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import FRUITS, QUALITIES, save_json  # noqa: E402
from data import load_batch  # noqa: E402
from schedules import load_trained  # noqa: E402

POM, GOOD = FRUITS.index("pomegranate"), QUALITIES.index("good")


def to_gray(x: np.ndarray) -> np.ndarray:
    lum = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return np.repeat(lum[..., None], 3, axis=-1)


def is_gray(x: np.ndarray) -> np.ndarray:
    diff = np.abs(x[..., 0] - x[..., 1]) + np.abs(x[..., 1] - x[..., 2])
    return diff.mean(axis=(1, 2)) < 2


def predict_both(models: dict, df: pd.DataFrame, root: Path, batch: int) -> pd.DataFrame:
    out = df[["relpath", "fruit", "quality"]].reset_index(drop=True).copy()
    parts: dict[str, list] = {"already_gray": []}
    paths = [str(root / p) for p in df["relpath"]]
    for i in range(0, len(paths), batch):
        x = load_batch(paths[i:i + batch])
        parts["already_gray"].append(is_gray(x))
        for name, model in models.items():
            for kind, img in (("color", x), ("gray", to_gray(x))):
                p = model.predict(img, verbose=0)
                parts.setdefault(f"{name}|{kind}|fruit", []).append(np.asarray(p["fruit"]).argmax(1))
                parts.setdefault(f"{name}|{kind}|quality", []).append(np.asarray(p["quality"]).argmax(1))
    for k, v in parts.items():
        out[k] = np.concatenate(v)
    return out


def summarize(d: pd.DataFrame, name: str) -> dict:
    d = d[~d["already_gray"]]
    y_f = d["fruit"].map(FRUITS.index)
    y_q = d["quality"].map(QUALITIES.index)
    pf = {k: d[f"{name}|{k}|fruit"] for k in ("color", "gray")}
    pq = {k: d[f"{name}|{k}|quality"] for k in ("color", "gray")}
    good_pom = {k: (pf[k] == POM) & (pq[k] == GOOD) for k in pf}
    non_pom = y_f != POM
    is_gp = (y_f == POM) & (y_q == GOOD)
    err = non_pom & (pf["gray"] != y_f)
    pct = lambda mask, where: float(mask[where].mean()) if where.any() else None  # noqa: E731
    return {
        "n_non_pomegranate": int(non_pom.sum()),
        "good_pom_rate_color": pct(good_pom["color"], non_pom),
        "good_pom_rate_gray": pct(good_pom["gray"], non_pom),
        "fruit_errors_gray": int(err.sum()),
        "share_of_errors_to_pomegranate": pct(pf["gray"] == POM, err),
        "n_not_good_pomegranate": int((~is_gp).sum()),
        "fruit_acc_color": pct(pf["color"] == y_f, ~is_gp),
        "fruit_acc_gray": pct(pf["gray"] == y_f, ~is_gp),
        "quality_acc_color": pct(pq["color"] == y_q, ~is_gp),
        "quality_acc_gray": pct(pq["gray"] == y_q, ~is_gp),
        "n_good_pomegranate": int(is_gp.sum()),
        "good_pom_kept_when_gray": pct(good_pom["gray"], is_gp),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--models", nargs="+", required=True, metavar="AD=YOL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    models = {}
    for m in args.models:
        name, sep, path = m.partition("=")
        if not sep:
            raise SystemExit(f"--models AD=YOL biçiminde olmalı: {m}")
        models[name] = load_trained(path)
    df = pd.read_csv(args.csv)
    df = df[df["fruit"].isin(FRUITS) & df["quality"].isin(QUALITIES)]
    res = predict_both(models, df, Path(args.root), args.batch)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "predictions.csv", index=False)
    summary = {"csv": args.csv, "n_images": len(res), "n_already_gray": int(res["already_gray"].sum()),
               "models": {n: summarize(res, n) for n in models}}
    save_json(summary, out / "ozet.json")
    show = lambda v: "-" if v is None else f"%{100 * v:.1f}"  # noqa: E731
    print(f"{len(res)} test görüntüsü, zaten gri olan: {summary['n_already_gray']}")
    print(f"{'model':18s} {'nar-iyi: renkli -> gri':26s} meyve doğr.: renkli -> gri")
    for n, s in summary["models"].items():
        a = f"{show(s['good_pom_rate_color'])} -> {show(s['good_pom_rate_gray'])}"
        print(f"{n:18s} {a:26s} {show(s['fruit_acc_color'])} -> {show(s['fruit_acc_gray'])}")
    print(f"Yazıldı: {out}/ozet.json, predictions.csv")


if __name__ == "__main__":
    main()
