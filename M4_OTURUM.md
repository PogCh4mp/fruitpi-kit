# M4 oturumu: dört modelin yeniden eğitimi

Bu dosya, eğitimin yapılacağı Mac mini'de (Apple M4, 16 GB) açılan Claude Code oturumu içindir. Kullanıcıyla Türkçe
ve sade konuş; kullanıcı öğrenci, yazılımcı değil.

## Görev

`tools/m4_train.sh` ile dört modeli yeniden eğitmek ve sonuç zip'ini teslim etmek. Kod hazır ve sahte veriyle denendi
(`tests/smoke_m4.sh`); gerçek veriyle ilk kez burada çalışacak. Yeni kod yazmak ya da ayar denemek görevin parçası değil.

| Koşu | Omurga | Geometrik + fotometrik artırma | Eski koşunun süresi |
|---|---|---|---|
| `fruitq_aug_v2` | FruitQ (sıfırdan) | açık | 2 sa 58 dk |
| `fruitq_noaug_v2` | FruitQ | kapalı | 2 sa 54 dk |
| `effb3_aug_v2` | EfficientNet-B3 (ImageNet) | açık | 7 sa 1 dk |
| `effb3_noaug_v2` | EfficientNet-B3 | kapalı | 6 sa 56 dk |

Hepsi 50 epok, seed 42. Eski koşulardan üç fark: `--class-weight`, `--gray-p 0.15` (dört koşuda da açık) ve 15 görüntünün
elma → muz etiket düzeltmesi. Bu kararlar verildi, yeniden tartışılmaz.

Neden: eski dört model "gri görüntü = iyi nar" kısayolunu öğrenmişti, çünkü veri setindeki gri görüntülerin hepsi
Pomegranate_Good sınıfında.

## Adımlar

1. **Ortam:** `conda activate meyve` (beklenen: TensorFlow 2.21.0, Keras 3.15.1). Ortam her yeni kabukta kapanır:
   komutları `conda run -n meyve --no-capture-output bash tools/m4_train.sh …` ile çalıştırabilirsin, `egit` hariç;
   `egit` için aynı komutta önce ortamı aç:
   `source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate meyve && bash tools/m4_train.sh egit`
2. **Eski kiti bul:** 10–11 Aralık koşularının klasörü; içinde `data/splits/fruitnet/` ve `runs/fruitq/` var.
   `mdfind -name zincir.log` çıktısında `/logs/` öncesi. Birden çok aday varsa kullanıcıya sor.
3. **Denetle:** `bash tools/m4_train.sh hazirla "ESKI_KIT"` (FruitNet yolu bulunamazsa ikinci argüman olarak ver).
   Beklenen: bölmeler `9994 1999 1999`; etiketler train 8, val 3, test 4, toplam 15.
4. **Kontrol görseli:** `results/etiket_kontrol.jpg`. Sen de bak, ama **onayı kullanıcı verir**: 15'i de muz ve sağlam mı?
   Onaydan önce `etiket` çalıştırma.
5. **Etiketi düzelt:** `bash tools/m4_train.sh etiket`
6. **Başlat:** `bash tools/m4_train.sh egit`. Arka planda sürer, Mac'i uyanık tutar. Kendi arka plan görevin olarak değil,
   bu komutla başlat; böylece Claude oturumu kapansa da eğitim sürer.
7. **İlk 10–15 dakikayı izle:** `bash tools/m4_train.sh durum`. `logs/m4_v2.log` içinde `class_weight meyve: …` satırı
   olmalı, epoklar ilerlemeli, kayıp `nan` olmamalı. İlk koşuda bir epok yaklaşık 3,5 dakika.
8. **Bitince:** günlükte `ZİNCİR BİTTİ` yazar ve `sonuclar_v2_<tarih>.zip` oluşur. Kullanıcı bunu kendi Mac'ine götürür.

Yarıda kesilirse 6. adım yeniden çalıştırılır: biten modeller atlanır, yarım kalan `*_yarim_*` adıyla saklanıp baştan başlar.

## Kurallar

- **Eski kit klasörü ve FruitNet yalnız okunur.** Hiçbir dosyasını değiştirme, taşıma ya da silme.
- **Makine başkasının.** Yalnız bu klasörde çalış; sistem ayarı değiştirme, `sudo` kullanma, `meyve` ortamına paket kurma ya da
  güncelleme yapma. Paket eksikse dur ve söyle.
- **Çalışan başka bir eğitim varsa** (`egit` bunu söyler) onu durdurma; kullanıcıya haber ver.
- **Test seti model başına bir kez kullanılır**, dört eğitim de bittikten sonra; bunu zincir yapar. Test sonucuna bakıp ayar
  değiştirme, yeniden eğitme, `evaluate.py`'yi test.csv ile elle çalıştırma.
- `BEKLENEN`, `FIXES`, `TRAIN_EXTRA` değişkenleri yalnız smoke testi içindir. Denetim hata verirse denetimi gevşetme, nedenini bul.
- 15'ten farklı sayıda eşleşme çıkarsa deseni ya da `expect` değerini kendin değiştirme; eşleşen dosya adlarını göster.
- Kodda hata bulursan düzeltmeden önce kullanıcıya anlat. Commit ve push yalnız kullanıcı isterse. Depo herkese açık: veri, model,
  görüntü ya da kişisel bilgi ekleme.
- Sayıları olduğu gibi aktar; tamamlanmayan ya da doğrulanmayan bir şeyi tamamlandı diye yazma.

## Bitince kontrol ve rapor

1. **Yeni gri ton betiği doğru mu?** `results/gri_ton_eski/ozet.json` 15 Aralık ölçümünü vermeli: zaten gri 171 görüntü;
   nar olmayan 980 görüntü gri yapılınca "nar-iyi" oranı (`good_pom_rate_gray`) fruitq %96,2 · fruitq_noaug %66,4 ·
   effb3 %59,5 · effb3_noaug %37,9. Tutmuyorsa yeni modellerin gri ton sonucuna güvenme, farkı bildir.
2. **Kısayol azaldı mı?** `results/gri_ton_v2/ozet.json`, aynı oranlar.
3. **Test doğruluğu:** `results/*_v2_fruitnet_test/metrics.json`. Eski modeller için düzeltilmiş etiketli puanlar
   (`results/eski_kosular/`) kullanılır.
4. `runs/*_v2/config.json`: `gray_p` 0.15, `class_weight` true, `epochs` 50, `n_train` 9994, `kit_commit` dolu ve `-dirty` değil.

Kullanıcıya şu tabloyu ver: model | en iyi epok | meyve doğruluğu [%95 GA] | kalite doğruluğu [%95 GA] | nar-iyi oranı
renkli → gri | aynı modelin eski değerleri. Üç değişiklik birlikte yapıldığı için farkı tek bir nedene bağlama.
