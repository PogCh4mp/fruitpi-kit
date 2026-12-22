"""Öğrenme oranı planları. Bu modülü içe aktarmak, kayıtlı modellerin yüklenebilmesi için sınıfı kaydeder."""
from __future__ import annotations

import keras
import tensorflow as tf


@keras.saving.register_keras_serializable(package="fruitpi")
class TriangularCLR(keras.optimizers.schedules.LearningRateSchedule):
    """Smith (2017) üçgen döngüsel öğrenme oranı: base_lr ile max_lr arasında, yarım periyot = step_size."""

    def __init__(self, base_lr: float, max_lr: float, step_size: int):
        self.base_lr, self.max_lr, self.step_size = base_lr, max_lr, step_size

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        s = tf.cast(self.step_size, tf.float32)
        cycle = tf.floor(1.0 + step / (2.0 * s))
        x = tf.abs(step / s - 2.0 * cycle + 1.0)
        return self.base_lr + (self.max_lr - self.base_lr) * tf.maximum(0.0, 1.0 - x)

    def get_config(self):
        return {"base_lr": self.base_lr, "max_lr": self.max_lr, "step_size": self.step_size}


def load_trained(path: str):
    """Eğitilmiş modeli tahmin için yükler (optimizer durumu gerekmez)."""
    return keras.models.load_model(path, compile=False)
