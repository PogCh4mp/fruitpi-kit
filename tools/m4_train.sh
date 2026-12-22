#!/usr/bin/env bash
# M4'te dört yeniden eğitimi (_v2) baştan sona yürütür. Kit klasöründen, TensorFlow ortamı açıkken çalıştırın.
#
#   bash tools/m4_train.sh hazirla ESKI_KIT [FRUITNET]   ortamı, veriyi ve bölmeleri denetler; kontrol görselini üretir
#   bash tools/m4_train.sh etiket                        kontrol görseline bakıldıktan sonra etiketleri düzeltir
#   bash tools/m4_train.sh egit                          bütün zinciri arka planda başlatır (yaklaşık 20 saat)
#   bash tools/m4_train.sh durum                         nerede olduğunu gösterir
#
# ESKI_KIT: 10-11 Aralık koşularının klasörü (içinde data/splits/fruitnet ve runs/ olan). Yalnız okunur, değiştirilmez.
# FRUITNET verilmezse eski koşunun config.json dosyasındaki yol kullanılır.
# Zincir yarıda kesilirse "egit" yeniden çalıştırılır: biten adımlar atlanır, yarım eğitim baştan başlar.
set -euo pipefail
cd "$(dirname "$0")/.."

ENVF=m4.env
S=data/splits/fruitnet
LOG=logs/m4_v2.log
SHEET=results/etiket_kontrol.jpg
RUNS="fruitq_aug_v2 fruitq_noaug_v2 effb3_aug_v2 effb3_noaug_v2"
OLD_RUNS="fruitq fruitq_noaug effb3 effb3_noaug"
# Yalnızca tests/smoke_m4.sh için; gerçek eğitimde bunları ayarlamayın.
BEKLENEN=${BEKLENEN:-"9994 1999 1999"}
FIXES=${FIXES:-data/label_fixes.csv}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}

die() { echo "HATA: $*" >&2; exit 1; }
say() { echo "[$(date '+%d.%m %H:%M')] $*"; }
rows() { python -c 'import sys, pandas as pd; print(len(pd.read_csv(sys.argv[1])))' "$1"; }
load_env() { [ -f "$ENVF" ] || die "önce 'hazirla' çalıştırın"; . "./$ENVF"; }

run_args() {
  case $1 in
    fruitq_aug_v2)    echo "--backbone fruitq" ;;
    fruitq_noaug_v2)  echo "--backbone fruitq --no-aug" ;;
    effb3_aug_v2)     echo "--backbone efficientnetb3 --batch 16" ;;
    effb3_noaug_v2)   echo "--backbone efficientnetb3 --batch 16 --no-aug" ;;
    *) die "bilinmeyen koşu: $1" ;;
  esac
}

hazirla() {
  [ $# -ge 1 ] || die "kullanım: bash tools/m4_train.sh hazirla ESKI_KIT [FRUITNET]"
  [ -d "$1/$S" ] || die "$1 içinde $S yok"
  OLD=$(cd "$1" && pwd)
  [ "$OLD" != "$(pwd)" ] || die "ESKI_KIT bu klasörün kendisi olamaz"

  echo "== Ortam"
  python - <<'EOF'
import platform, sys
try:
    import cv2, imagehash, keras, pandas, sklearn, tensorflow as tf
except ImportError as e:
    sys.exit(f"HATA: eksik paket: {e.name}. TensorFlow ortamını açtınız mı? (ör. conda activate meyve)")
print(f"Python {platform.python_version()}, TensorFlow {tf.__version__}, Keras {keras.__version__}")
if (tf.__version__, keras.__version__) != ("2.21.0", "3.15.1"):
    print("UYARI: 10-11 Aralık koşuları TensorFlow 2.21.0 / Keras 3.15.1 ile yapıldı; sürüm farkını not edin.")
if tf.config.list_physical_devices("GPU"):
    print("UYARI: GPU görünüyor; eski koşular yalnız CPU ile yapıldı.")
EOF

  echo "== Veri"
  FRUITNET=${2:-}
  if [ -z "$FRUITNET" ]; then
    FRUITNET=$(python - "$OLD" <<'EOF'
import json, sys
from pathlib import Path
old = Path(sys.argv[1])
for c in sorted(old.glob("runs/*/config.json")):
    root = json.loads(c.read_text(encoding="utf-8")).get("root")
    if root and (old / root).is_dir():  # mutlak yolda 'old' kendiliğinden düşer
        print((old / root).resolve())
        break
EOF
)
    [ -n "$FRUITNET" ] || die "FruitNet yolu eski koşulardan bulunamadı; ikinci argüman olarak verin"
  fi
  [ -d "$FRUITNET" ] || die "FruitNet klasörü yok: $FRUITNET"
  FRUITNET=$(cd "$FRUITNET" && pwd)
  echo "FruitNet: $FRUITNET"

  if [ -f "$S/train.orig.csv" ]; then
    echo "Bölmeler zaten kopyalanmış ve etiketleri düzeltilmiş; dokunulmadı."
  else
    mkdir -p "$S"
    local f src
    for f in train val test; do
      src="$OLD/$S/$f.csv"
      # eski klasörde düzeltme yapıldıysa özgün dosyadan başla
      if [ -f "$OLD/$S/$f.orig.csv" ]; then src="$OLD/$S/$f.orig.csv"; fi
      cp "$src" "$S/$f.csv"
    done
  fi
  local n="$(rows $S/train.csv) $(rows $S/val.csv) $(rows $S/test.csv)"
  [ "$n" = "$BEKLENEN" ] || die "bölme boyları '$n', beklenen '$BEKLENEN' (train val test): bu, 10-11 Aralık bölmesi değil"
  echo "Bölmeler: $n (train val test)"
  python - "$FRUITNET" $S/train.csv $S/val.csv $S/test.csv <<'EOF'
import sys
from pathlib import Path
import pandas as pd
root = Path(sys.argv[1])
rel = pd.concat([pd.read_csv(p) for p in sys.argv[2:]])["relpath"]
missing = [r for r in rel if not (root / r).is_file()]
if missing:
    sys.exit(f"HATA: {len(missing)} görüntü bulunamadı, ör. {missing[0]}")
print(f"{len(rel)} görüntünün hepsi yerinde.")
EOF
  printf 'OLD=%q\nFRUITNET=%q\n' "$OLD" "$FRUITNET" > "$ENVF"

  if [ -f "$S/train.orig.csv" ]; then
    echo; echo "Hazır. Sıradaki adım: bash tools/m4_train.sh egit"
  else
    echo "== Etiket hatası (yalnızca deneme)"
    python tools/fix_labels.py --fixes "$FIXES" $S/train.csv $S/val.csv $S/test.csv \
      --dry-run --sheet "$SHEET" --root "$FRUITNET"
    echo
    echo "Şimdi $SHEET dosyasını açın. Görüntülerin hepsi muz ve sağlamsa:"
    echo "  bash tools/m4_train.sh etiket"
  fi
}

etiket() {
  load_env
  [ ! -f "$S/train.orig.csv" ] || { echo "Etiketler zaten düzeltilmiş."; return; }
  python tools/fix_labels.py --fixes "$FIXES" $S/train.csv $S/val.csv $S/test.csv
  echo; echo "Sıradaki adım: bash tools/m4_train.sh egit"
}

egit() {
  load_env
  [ -f "$S/train.orig.csv" ] || die "etiketler düzeltilmemiş; önce 'hazirla', sonra 'etiket'"
  if pgrep -f "src/train.py" > /dev/null 2>&1; then
    pgrep -fl "src/train.py" || true
    die "bu makinede zaten bir eğitim çalışıyor; ikisi birlikte çalışırsa ikisi de yavaşlar"
  fi
  mkdir -p logs
  local before after i
  before=$(grep -c "ZİNCİR BAŞLADI" "$LOG" 2>/dev/null || true)
  # trap '' HUP: terminal kapansa da sürer (macOS'ta nohup uzak oturumda "can't detach from console" hatası veriyor).
  # caffeinate: iş bitene kadar Mac uykuya geçmez.
  (trap '' HUP; exec caffeinate -is bash tools/m4_train.sh zincir) < /dev/null >> "$LOG" 2>&1 &
  for i in 1 2 3 4 5 6 7 8 9 10; do
    sleep 1
    after=$(grep -c "ZİNCİR BAŞLADI" "$LOG" 2>/dev/null || true)
    [ "${after:-0}" -le "${before:-0}" ] || break
  done
  if [ "${after:-0}" -le "${before:-0}" ]; then tail -5 "$LOG"; die "zincir başlamadı (yukarıdaki satırlar: $LOG)"; fi
  echo "Başladı. Terminali kapatabilirsiniz; Mac'i kapatmayın ve oturumdan çıkmayın."
  echo "Durum için: bash tools/m4_train.sh durum"
}

zincir() {
  load_env
  trap 'say "DURDU: bir adım hata verdi, yukarıdaki satırlara bakın. Düzeltince egit yeniden çalıştırılır."' ERR
  say "ZİNCİR BAŞLADI (veri: $FRUITNET)"
  [ -z "$TRAIN_EXTRA" ] || say "UYARI: TRAIN_EXTRA='$TRAIN_EXTRA' - bunlar gerçek sonuç değildir"
  local r models=""
  for r in $RUNS; do
    if [ -f "runs/$r/.bitti" ]; then say "$r: zaten bitmiş, atlandı"; continue; fi
    if [ -d "runs/$r" ]; then mv "runs/$r" "runs/${r}_yarim_$(date +%m%d_%H%M%S)"; fi
    say "$r: EĞİTİM başladı"
    # shellcheck disable=SC2046,SC2086
    python src/train.py --split-dir "$S" --root "$FRUITNET" $(run_args "$r") --class-weight --gray-p 0.15 \
      $TRAIN_EXTRA --out "runs/$r"
    touch "runs/$r/.bitti"
    say "$r: EĞİTİM bitti"
  done

  # Test seti ancak dört eğitim de bittikten sonra ve model başına bir kez kullanılır.
  for r in $RUNS; do
    models="$models $r=runs/$r/best.keras"
    if [ ! -f "results/${r}_fruitnet_test/metrics.json" ]; then
      say "$r: test"
      python src/evaluate.py --model "runs/$r/best.keras" --csv $S/test.csv --root "$FRUITNET" \
        --out-dir "results/${r}_fruitnet_test"
    fi
    if [ ! -f "export/$r/model_int8.tflite" ]; then
      say "$r: TFLite"
      python src/export_tflite.py --model "runs/$r/best.keras" --rep-csv $S/train.csv --root "$FRUITNET" \
        --out-dir "export/$r"
    fi
  done
  if [ ! -f results/gri_ton_v2/ozet.json ]; then
    say "gri ton testi: yeni modeller"
    # shellcheck disable=SC2086
    python tools/gray_test.py --csv $S/test.csv --root "$FRUITNET" --out-dir results/gri_ton_v2 --models $models
  fi

  # Eski koşular: yeniden eğitilmez. Tahminleri düzeltilmiş etiketlerle puanlanır; gri ton testi özgün etiketlerle
  # tekrarlanır ve 15 Aralık raporundaki sayıları vermelidir (yeni betiğin doğruluk denetimi).
  local old_models=()
  for r in $OLD_RUNS; do
    if [ -f "$OLD/results/${r}_fruitnet_test/predictions.csv" ]; then
      python tools/rescore.py --pred "$OLD/results/${r}_fruitnet_test/predictions.csv" --labels $S/test.csv \
        --out "results/eski_kosular/${r}_duzeltilmis_etiket.json"
    else say "UYARI: eski $r için predictions.csv yok, yeniden puanlanmadı"; fi
    if [ -f "$OLD/runs/$r/best.keras" ]; then old_models+=("$r=$OLD/runs/$r/best.keras")
    else say "UYARI: eski $r modeli yok, gri ton testi yapılmadı"; fi
  done
  if [ ${#old_models[@]} -gt 0 ] && [ ! -f results/gri_ton_eski/ozet.json ]; then
    say "gri ton testi: eski modeller"
    python tools/gray_test.py --csv $S/test.orig.csv --root "$FRUITNET" --out-dir results/gri_ton_eski \
      --models "${old_models[@]}"
  fi

  local z="sonuclar_v2_$(date +%Y-%m-%d).zip" inc="$LOG $S results"
  for r in $RUNS; do inc="$inc runs/$r export/$r"; done
  rm -f "$z"
  # shellcheck disable=SC2086
  zip -qr "$z" $inc -x '*/last.keras' '*.DS_Store'
  say "ZİNCİR BİTTİ. Götürülecek tek dosya: $(pwd)/$z ($(du -h "$z" | cut -f1 | tr -d ' '))"
}

durum() {
  local r e
  for r in $RUNS; do
    if [ -f "runs/$r/.bitti" ]; then echo "$r: bitti"
    elif [ -f "runs/$r/history.csv" ]; then e=$(($(wc -l < "runs/$r/history.csv") - 1)); echo "$r: $e / 50 epok"
    elif [ -d "runs/$r" ]; then echo "$r: ilk epok sürüyor"
    else echo "$r: bekliyor"; fi
  done
  if pgrep -f "m4_train.sh zincir" > /dev/null 2>&1; then echo "Zincir çalışıyor."; else echo "Zincir şu an çalışmıyor."; fi
  if [ -f "$LOG" ]; then echo "-- son mesajlar ($LOG)"; grep -E '^\[|HATA|Error' "$LOG" | tail -5; fi
}

cmd=${1:-}; [ $# -eq 0 ] || shift
case $cmd in
  hazirla|etiket|egit|zincir|durum) "$cmd" "$@" ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
