"""tf.data veri hattı ve veri artırma.

Görüntüler common.load_image ile yüklenir; Pi tarafı da aynı fonksiyonu kullanır.
Böylece eğitimle sahadaki ön işleme birebir aynı olur.
"""
from __future__ import annotations

from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers

from common import FRUITS, IMG_SIZE, QUALITIES, load_image


def filter_known(df: pd.DataFrame) -> pd.DataFrame:
    """Modelin tanıdığı meyveler dışındaki satırları (ör. armut) atar. Eğitimde kullanılır."""
    known = df["fruit"].isin(FRUITS) & df["quality"].isin(QUALITIES)
    dropped = int((~known).sum())
    if dropped:
        print(f"Bilinmeyen meyve/kalite içeren {dropped} satır eğitimden çıkarıldı "
              f"({', '.join(sorted(df.loc[~known, 'fruit'].unique()))}).")
    out = df[known].copy()
    out["fruit_idx"] = out["fruit"].map({f: i for i, f in enumerate(FRUITS)})
    out["quality_idx"] = out["quality"].map({q: i for i, q in enumerate(QUALITIES)})
    return out


def build_augmenter() -> keras.Sequential:
    """FruitQ-GradeX'teki geometrik artırmalar (döndürme ±40°, kaydırma %20, çevirme, yakınlaştırma ±%30, kayma)."""
    return keras.Sequential([
        layers.RandomRotation(40 / 360, fill_mode="nearest"),
        layers.RandomTranslation(0.2, 0.2, fill_mode="nearest"),
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomZoom(0.3, fill_mode="nearest"),
        layers.RandomShear(x_factor=0.2, y_factor=0.2, fill_mode="nearest"),
    ], name="geometric_aug")


def photometric(x: tf.Tensor) -> tf.Tensor:
    """Parlaklık x[0,7, 1,3] ve kanal kaydırma ±20 (makaledeki fotometrik artırmalar)."""
    n = tf.shape(x)[0]
    gain = tf.random.uniform([n, 1, 1, 1], 0.7, 1.3)
    shift = tf.random.uniform([n, 1, 1, 3], -20.0, 20.0)
    return tf.clip_by_value(x * gain + shift, 0.0, 255.0)


def random_gray(x: tf.Tensor, p: float) -> tf.Tensor:
    """Her görüntüyü p olasılıkla gri tona çevirir (3 kanal korunur).

    FruitNet'te gri görüntülerin hepsi Pomegranate_Good'da; bu artırma bütün sınıflara gri örnek koyar,
    böylece model "gri = iyi nar" kısayolunu öğrenemez (karar 15.12.2026).
    """
    n = tf.shape(x)[0]
    gray = tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(x))
    pick = tf.random.uniform([n, 1, 1, 1]) < p
    return tf.where(pick, gray, x)


def class_weights(idx: np.ndarray, n_classes: int) -> np.ndarray:
    """Ters frekans ağırlıkları, eğitim örneği başına ortalama 1 olacak şekilde: n / (k * sayı)."""
    counts = np.bincount(idx, minlength=n_classes).astype("float64")
    w = np.where(counts > 0, len(idx) / (n_classes * np.maximum(counts, 1)), 0.0)
    return w.astype("float32")


def make_dataset(df: pd.DataFrame, root: str | Path, batch: int, training: bool,
                 augment: bool = True, seed: int = 42, gray_p: float = 0.0,
                 balance: bool = False) -> tf.data.Dataset:
    root = Path(root)
    paths = [str(root / p) for p in df["relpath"]]
    y_f = df["fruit_idx"].astype("int32").to_numpy()
    y_q = df["quality_idx"].astype("int32").to_numpy()

    def _load(path):
        return load_image(path.decode("utf-8"), IMG_SIZE)

    def _map(path, f, q, *w):
        img = tf.numpy_function(_load, [path], tf.float32)
        img.set_shape((IMG_SIZE, IMG_SIZE, 3))
        if w:
            return img, {"fruit": f, "quality": q}, {"fruit": w[0], "quality": w[1]}
        return img, {"fruit": f, "quality": q}

    ds = tf.data.Dataset.from_tensor_slices((paths, y_f, y_q))
    if balance:
        w_f = class_weights(y_f, len(FRUITS))[y_f]
        w_q = class_weights(y_q, len(QUALITIES))[y_q]
        print("class_weight meyve:", dict(zip(FRUITS, class_weights(y_f, len(FRUITS)).round(3))),
              "kalite:", dict(zip(QUALITIES, class_weights(y_q, len(QUALITIES)).round(3))))
        ds = tf.data.Dataset.from_tensor_slices((paths, y_f, y_q, w_f, w_q))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    if training and augment:
        aug = build_augmenter()
        ds = ds.map(lambda x, *rest: (photometric(aug(x, training=True)), *rest),
                    num_parallel_calls=tf.data.AUTOTUNE)
    if training and gray_p > 0:  # --no-aug'dan bağımsız: gri artırma açık kalır
        ds = ds.map(lambda x, *rest: (random_gray(x, gray_p), *rest), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def load_batch(paths: list[str]) -> np.ndarray:
    return np.stack([load_image(p, IMG_SIZE) for p in paths])
