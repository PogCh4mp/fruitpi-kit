"""Kayıtlı predictions.csv dosyasını yeni etiketlerle yeniden puanlar; model yeniden çalıştırılmaz.

Etiket düzeltmesinden sonra (tools/fix_labels.py) eski koşuların test sonucunu düzeltilmiş etiketlerle verir.

Kullanım:
    python tools/rescore.py --pred eski_kit/results/fruitq_fruitnet_test/predictions.csv \
        --labels data/splits/fruitnet/test.csv --out results/fruitq_eski_duzeltilmis.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import save_json  # noqa: E402
from evaluate import summarize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    old = pd.read_csv(args.pred)
    lab = pd.read_csv(args.labels)[["relpath", "fruit", "quality"]]
    if set(old["relpath"]) != set(lab["relpath"]) or len(old) != len(lab):
        raise SystemExit("HATA: tahminler ve etiketler aynı görüntüleri içermiyor; yeniden puanlama yapılmadı.")
    new = old.drop(columns=["fruit", "quality"]).merge(lab, on="relpath", validate="one_to_one")
    group = "group_id" if "group_id" in new.columns else "relpath"
    score = lambda d: {"fruit_type": summarize(d, "fruit", "pred_fruit", group, args.n_boot, 0),  # noqa: E731
                       "quality": summarize(d, "quality", "pred_quality", group, args.n_boot, 0)}
    changed = old[["relpath", "fruit"]].merge(lab, on="relpath")
    res = {"pred": args.pred, "labels": args.labels,
           "n_fruit_labels_changed": int((changed["fruit_x"] != changed["fruit_y"]).sum()),
           "old_labels": score(old), "new_labels": score(new)}
    save_json(res, args.out)
    a, b = res["old_labels"], res["new_labels"]
    print(f"{args.pred}: {res['n_fruit_labels_changed']} etiket değişti | "
          f"meyve {a['fruit_type']['accuracy']:.4f} -> {b['fruit_type']['accuracy']:.4f} | "
          f"kalite {a['quality']['accuracy']:.4f} -> {b['quality']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
