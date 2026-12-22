#!/usr/bin/env bash
# Bütün zinciri sahte veriyle (birkaç dakikada) çalıştırır. Ortamın doğru kurulduğunu sınamak içindir;
# çıkan doğruluk değerlerinin hiçbir anlamı yoktur.
#   bash tests/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_CPP_MIN_LOG_LEVEL=3
T=${SMOKE_DIR:-/tmp/fruitpi_smoke}
rm -rf "$T" && mkdir -p "$T"

echo "== 1) Sahte FruitNet"
python tests/make_fake_fruitnet.py --out "$T/fruitnet" --per-class 20
echo "== 2) İndeks, kopya denetimi, bölme"
python src/fruitnet_index.py --root "$T/fruitnet" --out "$T/data/fruitnet_index.csv" > /dev/null
python src/dedup_phash.py --index "$T/data/fruitnet_index.csv" --root "$T/fruitnet" --out "$T/data/fruitnet_index_dedup.csv" > /dev/null
python src/make_splits.py --index "$T/data/fruitnet_index_dedup.csv" --out-dir "$T/data/splits/fruitnet" > /dev/null
echo "== 2b) Etiket düzeltme aracı (bölmelerin kopyasında; sayı tutmazsa yazmamalı)"
mkdir -p "$T/fix" && cp "$T"/data/splits/fruitnet/{train,val,test}.csv "$T/fix/"
N=$(cat "$T"/fix/{train,val,test}.csv | grep -c "Apple_Good/IMG_000")
printf 'pattern,fruit,quality,expect,note\n*Apple_Good/IMG_000*,banana,,%s,deneme\n' "$N" > "$T/fix/fixes.csv"
python tools/fix_labels.py --fixes "$T/fix/fixes.csv" "$T"/fix/{train,val,test}.csv | tail -1
test "$(cat "$T"/fix/{train,val,test}.csv | grep "Apple_Good/IMG_000" | grep -c ",banana,")" = "$N"
test "$(cat "$T"/fix/{train,val,test}.orig.csv | grep "Apple_Good/IMG_000" | grep -c ",apple,")" = "$N"
printf 'pattern,fruit,quality,expect,note\n*Apple_Good/IMG_000*,banana,,999,deneme\n' > "$T/fix/bad.csv"
cat "$T"/fix/{train,val,test}.csv > "$T/fix/before.txt"
if python tools/fix_labels.py --fixes "$T/fix/bad.csv" "$T"/fix/{train,val,test}.csv > /dev/null 2>&1; then
  echo "HATA: fix_labels yanlış sayıda eşleşmeyi kabul etti"; exit 1; fi
cat "$T"/fix/{train,val,test}.csv | cmp - "$T/fix/before.txt"
echo "== 3) Kısa eğitim (1 epok)"
python src/train.py --split-dir "$T/data/splits/fruitnet" --root "$T/fruitnet" --backbone fruitq \
  --epochs 1 --batch 16 --step-size 20 --out "$T/runs/fruitq" > /dev/null 2>&1
echo "== 3b) Kısa eğitim: --no-aug + --gray-p 0.15 + --class-weight (karar 15.12)"
python src/train.py --split-dir "$T/data/splits/fruitnet" --root "$T/fruitnet" --backbone fruitq \
  --epochs 1 --batch 16 --step-size 20 --no-aug --gray-p 0.15 --class-weight --out "$T/runs/fruitq_cw" 2>&1 \
  | grep -E "class_weight|En iyi epok"
test -f "$T/runs/fruitq_cw/best.keras"
echo "== 4) Değerlendirme ve Grad-CAM"
python src/evaluate.py --model "$T/runs/fruitq/best.keras" --csv "$T/data/splits/fruitnet/test.csv" \
  --root "$T/fruitnet" --out-dir "$T/results/test" --n-boot 100 2>/dev/null
python src/gradcam.py --model "$T/runs/fruitq/best.keras" --csv "$T/data/splits/fruitnet/test.csv" \
  --root "$T/fruitnet" --out-dir "$T/results/gradcam" --n-overlays 2 2>/dev/null | tail -1
echo "== 5) Pi çekimi (sahte kamera), etiketleme, kappa, Pi indeksi"
IDS="AP01 AP02 BN01 BN02 OR01 OR02 PR01 PR02"
python pi/capture.py --lighting L1 --background B1 --backend fake --size 320 240 --out "$T/pi_raw" --auto-ids $IDS > /dev/null
python src/make_label_sheets.py --capture-log "$T/pi_raw/capture_log.csv" --root "$T/pi_raw" --out-dir "$T/labels" > /dev/null
python - "$T" <<'EOF'
import sys, pandas as pd
t = pd.read_csv(f"{sys.argv[1]}/labels/labels_template.csv")
t["quality"] = ["bad" if int(f[2:]) % 2 == 0 else "good" for f in t.fruit_id]
t.to_csv(f"{sys.argv[1]}/labels/labels_kayra.csv", index=False)
t.to_csv(f"{sys.argv[1]}/labels/labels_yaman.csv", index=False)
EOF
python src/kappa.py --a "$T/labels/labels_kayra.csv" --b "$T/labels/labels_yaman.csv" --out-dir "$T/labels" | grep kappa
python src/pi_index.py --capture-log "$T/pi_raw/capture_log.csv" --agreed "$T/labels/agreed.csv" \
  --out "$T/data/pi_index.csv" --ft-dir "$T/data/splits/pi_ft" > /dev/null
python src/evaluate.py --model "$T/runs/fruitq/best.keras" --csv "$T/data/pi_index.csv" --root "$T/pi_raw" \
  --group-col group_id --out-dir "$T/results/pi" --n-boot 100 2>/dev/null
echo "== 6) TFLite dışa aktarma ve ölçüm"
python src/export_tflite.py --model "$T/runs/fruitq/best.keras" --rep-csv "$T/data/splits/fruitnet/train.csv" \
  --root "$T/fruitnet" --n-rep 20 --out-dir "$T/export/fruitq" 2>/dev/null | tail -3
python pi/benchmark.py --model "$T/export/fruitq/model_int8.tflite" --runs 30 --warmup 5 \
  --out "$T/results/bench.json" 2>/dev/null | grep medyan
echo "TAMAM: zincirin tamamı çalıştı ($T)."
