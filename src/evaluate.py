"""Bir modeli bir CSV (test.csv ya da Pi seti) üzerinde değerlendirir.

- Meyve türü ve kalite için doğruluk, makro F1, karışıklık matrisi
- Grup bazında bootstrap %95 güven aralığı (aynı meyvenin görüntüleri birlikte örneklenir)
- Modelin tanımadığı meyveler (ör. armut) için ayrı "görülmemiş meyve" raporu
- CSV'de lighting/background sütunları varsa koşul bazında kırılım

Kullanım:
    python src/evaluate.py --model runs/fruitq/best.keras --csv data/splits/fruitnet/test.csv \
        --root /veri/FruitNet --out-dir results/fruitq_fruitnet_test
    python src/evaluate.py --model runs/fruitq/best.keras --csv data/pi_index.csv \
        --root data/pi_raw --group-col group_id --out-dir results/fruitq_pi
"""
from __future__ import annotations

import argparse
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import FRUITS, QUALITIES, save_json
from data import load_batch
from schedules import load_trained


def predict(model, paths: list[str], batch: int) -> tuple[np.ndarray, np.ndarray]:
    pf, pq = [], []
    for i in range(0, len(paths), batch):
        out = model.predict(load_batch(paths[i:i + batch]), verbose=0)
        pf.append(np.asarray(out["fruit"]))
        pq.append(np.asarray(out["quality"]))
    return np.concatenate(pf), np.concatenate(pq)


def bootstrap_ci(df: pd.DataFrame, group_col: str, fn, n_boot: int, seed: int) -> list[float]:
    groups = df[group_col].unique()
    if len(groups) < 2:
        return [float("nan"), float("nan")]
    idx_by_group = {g: np.flatnonzero(df[group_col].to_numpy() == g) for g in groups}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        rows = np.concatenate([idx_by_group[g] for g in pick])
        stats.append(fn(df.iloc[rows]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def summarize(df: pd.DataFrame, true_col: str, pred_col: str, group_col: str, n_boot: int, seed: int) -> dict:
    acc = lambda d: accuracy_score(d[true_col], d[pred_col])  # noqa: E731
    return {
        "n_images": int(len(df)),
        "n_groups": int(df[group_col].nunique()),
        "accuracy": float(acc(df)),
        "accuracy_ci95": bootstrap_ci(df, group_col, acc, n_boot, seed),
        "macro_f1": float(f1_score(df[true_col], df[pred_col], average="macro")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--group-col", default="group_id")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    group_col = args.group_col if args.group_col in df.columns else "relpath"
    if group_col != args.group_col:
        print(f"UYARI: '{args.group_col}' sütunu yok; bootstrap görüntü bazında yapılacak.")

    model = load_trained(args.model)
    pf, pq = predict(model, [str(Path(args.root) / p) for p in df["relpath"]], args.batch)
    df["pred_fruit"] = [FRUITS[i] for i in pf.argmax(1)]
    df["pred_quality"] = [QUALITIES[i] for i in pq.argmax(1)]
    df["p_fruit_max"] = pf.max(1)
    for i, f in enumerate(FRUITS):
        df[f"p_fruit_{f}"] = pf[:, i]
    for i, q in enumerate(QUALITIES):
        df[f"p_quality_{q}"] = pq[:, i]
    df.to_csv(out / "predictions.csv", index=False)

    known = df[df["fruit"].isin(FRUITS)]
    unseen = df[~df["fruit"].isin(FRUITS)]
    metrics: dict = {"model": args.model, "csv": args.csv, "group_col": group_col}

    if len(known):
        metrics["fruit_type"] = summarize(known, "fruit", "pred_fruit", group_col, args.n_boot, args.seed)
        metrics["quality_known_fruits"] = summarize(known, "quality", "pred_quality", group_col, args.n_boot, args.seed)
        pd.DataFrame(confusion_matrix(known["fruit"], known["pred_fruit"], labels=FRUITS),
                     index=FRUITS, columns=FRUITS).to_csv(out / "confusion_fruit.csv")
        pd.DataFrame(confusion_matrix(known["quality"], known["pred_quality"], labels=QUALITIES),
                     index=QUALITIES, columns=QUALITIES).to_csv(out / "confusion_quality.csv")

    if len(unseen):
        metrics["unseen_fruits"] = {}
        for fruit, d in unseen.groupby("fruit"):
            metrics["unseen_fruits"][fruit] = {
                "n_images": int(len(d)),
                "predicted_as": d["pred_fruit"].value_counts(normalize=True).round(3).to_dict(),
                "mean_max_fruit_prob": float(d["p_fruit_max"].mean()),
                "quality": summarize(d, "quality", "pred_quality", group_col, args.n_boot, args.seed),
            }

    cond_cols = [c for c in ("lighting", "background") if c in df.columns]
    if cond_cols and len(known):
        by = known.groupby(cond_cols).apply(
            lambda d: pd.Series({
                "n": len(d),
                "fruit_acc": accuracy_score(d["fruit"], d["pred_fruit"]),
                "quality_acc": accuracy_score(d["quality"], d["pred_quality"]),
            }), include_groups=False)
        by.to_csv(out / "by_condition.csv")
        metrics["by_condition_file"] = str(out / "by_condition.csv")

    save_json(metrics, out / "metrics.json")
    for key in ("fruit_type", "quality_known_fruits"):
        if key in metrics:
            m = metrics[key]
            lo, hi = m["accuracy_ci95"]
            print(f"{key:22s} doğruluk {m['accuracy']:.4f}  (%95 GA {lo:.4f}–{hi:.4f})  "
                  f"makro F1 {m['macro_f1']:.4f}  n={m['n_images']} görüntü / {m['n_groups']} grup")
    for fruit, m in metrics.get("unseen_fruits", {}).items():
        print(f"görülmemiş: {fruit}: tahmin dağılımı {m['predicted_as']}, "
              f"ort. en yüksek olasılık {m['mean_max_fruit_prob']:.3f}, kalite doğruluğu {m['quality']['accuracy']:.4f}")
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
