#!/usr/bin/env bash
# tools/m4_train.sh zincirini sahte veri ve sahte "eski kit" ile dener (birkaç dakika). Sayıların anlamı yoktur.
# Çalışma klasörünün dışında, kitin bir kopyasında çalışır.
set -euo pipefail
KIT=$(cd "$(dirname "$0")/.." && pwd)
T=${SMOKE_DIR:-/tmp/fruitpi_smoke_m4}
export TF_CPP_MIN_LOG_LEVEL=3
rm -rf "$T" && mkdir -p "$T/yeni kit" "$T/eski kit"
(cd "$KIT" && tar cf - --exclude .git --exclude export --exclude runs --exclude results --exclude __pycache__ .) \
  | tar xf - -C "$T/yeni kit"
cd "$T/yeni kit"
rm -rf data/splits m4.env

echo "== Sahte veri ve eski kit"
python tests/make_fake_fruitnet.py --out "$T/FruitNet veri" --per-class 12 > /dev/null
python src/fruitnet_index.py --root "$T/FruitNet veri" --out "$T/i.csv" > /dev/null
python src/dedup_phash.py --index "$T/i.csv" --root "$T/FruitNet veri" --out "$T/d.csv" > /dev/null
O="$T/eski kit"
python src/make_splits.py --index "$T/d.csv" --out-dir "$O/data/splits/fruitnet" > /dev/null
for r in fruitq fruitq_noaug; do
  python src/train.py --split-dir "$O/data/splits/fruitnet" --root "$T/FruitNet veri" --backbone fruitq --epochs 1 \
    --batch 16 --out "$O/runs/$r" > /dev/null 2>&1
  python src/evaluate.py --model "$O/runs/$r/best.keras" --csv "$O/data/splits/fruitnet/test.csv" \
    --root "$T/FruitNet veri" --out-dir "$O/results/${r}_fruitnet_test" --n-boot 50 > /dev/null 2>&1
done
find "$O" -type f -exec shasum {} + | sort > "$T/eski_once.txt"

n() { python -c 'import sys,pandas as pd; print(len(pd.read_csv(sys.argv[1])))' "$O/data/splits/fruitnet/$1.csv"; }
export BEKLENEN="$(n train) $(n val) $(n test)"
N=$(cat "$O"/data/splits/fruitnet/{train,val,test}.csv | grep -c "Apple_Good/IMG_000")
printf 'pattern,fruit,quality,expect,note\n*Apple_Good/IMG_000*,banana,,%s,deneme\n' "$N" > "$T/fixes.csv"
export FIXES="$T/fixes.csv" TRAIN_EXTRA="--epochs 1 --max-train 32 --weights none"

echo "== Yanlış bölme boyu ve düzeltilmemiş etiket reddedilmeli"
if BEKLENEN="1 2 3" bash tools/m4_train.sh hazirla "$O" > /dev/null 2>&1; then echo "HATA: yanlış bölme kabul edildi"; exit 1; fi
bash tools/m4_train.sh hazirla "$O"
test -s results/etiket_kontrol.jpg
if bash tools/m4_train.sh egit > /dev/null 2>&1; then echo "HATA: etiket düzeltilmeden başladı"; exit 1; fi
bash tools/m4_train.sh etiket | tail -3

echo "== Zincir (yarım kalmış bir koşu klasörüyle)"
mkdir -p runs/fruitq_aug_v2 && touch runs/fruitq_aug_v2/best.keras
bash tools/m4_train.sh zincir > "$T/zincir.log" 2>&1 || { tail -30 "$T/zincir.log"; exit 1; }
grep -E '^\[|->|class_weight' "$T/zincir.log"
ls -d runs/fruitq_aug_v2_yarim_* > /dev/null
for r in fruitq_aug_v2 fruitq_noaug_v2 effb3_aug_v2 effb3_noaug_v2; do
  test -f "runs/$r/.bitti" -a -f "export/$r/model_int8.tflite" -a -f "results/${r}_fruitnet_test/metrics.json"
done
python - <<'PY'
import json
c = json.load(open("runs/effb3_noaug_v2/config.json"))
assert c["base_lr"] == 1e-6 and c["max_lr"] == 1e-4 and c["gray_p"] == 0.15 and c["class_weight"] and c["no_aug"], c
c = json.load(open("runs/fruitq_aug_v2/config.json"))
assert c["base_lr"] == 1e-5 and c["weights"] is None and not c["no_aug"], c
r = json.load(open("results/eski_kosular/fruitq_duzeltilmis_etiket.json"))
assert r["old_labels"]["fruit_type"]["accuracy"] == json.load(
    open("../eski kit/results/fruitq_fruitnet_test/metrics.json"))["fruit_type"]["accuracy"]
PY
echo "== Hata veren adım zinciri durdurmalı ve günlüğe yazılmalı"
mv runs/effb3_noaug_v2/.bitti "$T/bitti"; mv runs/effb3_noaug_v2 "$T/saklanan"
if TRAIN_EXTRA="--olmayan-secenek" bash tools/m4_train.sh zincir > "$T/hata.log" 2>&1; then echo "HATA: durmadı"; exit 1; fi
grep -q "DURDU" "$T/hata.log"
rm -rf runs/effb3_noaug_v2; mv "$T/saklanan" runs/effb3_noaug_v2; mv "$T/bitti" runs/effb3_noaug_v2/.bitti
echo "== Arka planda başlatma (egit); biten eğitimler atlanmalı"
bash tools/m4_train.sh egit | head -1
for i in $(seq 120); do grep -q "ZİNCİR BİTTİ\|DURDU" logs/m4_v2.log && break; sleep 2; done
cp logs/m4_v2.log "$T/zincir2.log"
grep -q "ZİNCİR BİTTİ" "$T/zincir2.log"
test "$(grep -c 'zaten bitmiş' "$T/zincir2.log")" = 4
if grep -q "EĞİTİM başladı" "$T/zincir2.log"; then echo "HATA: biten eğitim yeniden başladı"; exit 1; fi
bash tools/m4_train.sh durum
find "$O" -type f -exec shasum {} + | sort | cmp - "$T/eski_once.txt"
echo "TAMAM: M4 zinciri çalıştı, eski kit değişmedi ($T)."
