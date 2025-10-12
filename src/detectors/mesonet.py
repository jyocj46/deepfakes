# deepguardian/deepguardian/src/detectors/mesonet.py
from __future__ import annotations
from typing import Tuple
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class DeepfakeModel:
    def __init__(self, model_path: str, input_size: Tuple[int,int]=(256,256), output_mode: str = "fake"):
        """
        output_mode: "fake" si la salida del modelo ya es prob_fake,
                     "real" si la salida del modelo es prob_real (se invierte a prob_fake).
        """
        self.model_path = model_path
        self.input_size = input_size
        self.output_mode = output_mode
        self.model = self._load_model(model_path, input_size)

    def _load_model(self, path: str, input_size: Tuple[int,int]):
        # 0) Intentar cargar como modelo completo
        try:
            return keras.models.load_model(path, compile=False)
        except Exception:
            pass

        prefer_inception = "inception" in os.path.basename(path).lower()
        # Probaremos variantes en orden
        if prefer_inception:
            archs = ["mesoInception_bn", "mesoInception_nobn", "meso4_bn", "meso4_nobn"]
        else:
            archs = ["meso4_bn", "meso4_nobn", "mesoInception_bn", "mesoInception_nobn"]

        last_err = None
        for arch in archs:
            try:
                if arch == "meso4_bn":
                    model = self._build_meso4(input_shape=(input_size[0], input_size[1], 3), use_bn=True)
                    model.load_weights(path)
                    return model
                elif arch == "meso4_nobn":
                    model = self._build_meso4(input_shape=(input_size[0], input_size[1], 3), use_bn=False)
                    model.load_weights(path)
                    return model
                elif arch == "mesoInception_bn":
                    model = self._build_mesoInception(input_shape=(input_size[0], input_size[1], 3), use_bn=True)
                    model.load_weights(path)
                    return model
                else:  # mesoInception_nobn
                    model = self._build_mesoInception(input_shape=(input_size[0], input_size[1], 3), use_bn=False)
                    model.load_weights(path)
                    return model
            except Exception as e:
                last_err = e
                # último intento: por nombre y saltando mismatch
                try:
                    model.load_weights(path, by_name=True, skip_mismatch=True)
                    return model
                except Exception as e2:
                    last_err = e2
                continue

        if last_err:
            raise last_err
        raise RuntimeError("No fue posible cargar el modelo .h5 con ninguna variante.")

    def _block(self, x, filters, k, use_bn):
        x = layers.Conv2D(filters, k, padding='same')(x)
        if use_bn:
            x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.1)(x)
        x = layers.MaxPooling2D((2,2), padding='same')(x)
        return x

    def _build_meso4(self, input_shape=(256,256,3), use_bn=True):
        inp = keras.Input(shape=input_shape)
        x = self._block(inp,  8, (3,3), use_bn)
        x = self._block(x,    8, (5,5), use_bn)
        x = self._block(x,   16, (5,5), use_bn)
        x = self._block(x,   16, (5,5), use_bn)
        x = layers.Flatten()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(16, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        out = layers.Dense(1, activation='sigmoid')(x)
        return keras.Model(inp, out, name=f"Meso4_{'bn' if use_bn else 'nobn'}")

    def _inception_module(self, x, f, use_bn):
        b1 = layers.Conv2D(f, (1,1), padding='same')(x)
        if use_bn: b1 = layers.BatchNormalization()(b1)
        b1 = layers.LeakyReLU(0.1)(b1)

        b2 = layers.Conv2D(f, (1,1), padding='same')(x)
        if use_bn: b2 = layers.BatchNormalization()(b2)
        b2 = layers.LeakyReLU(0.1)(b2)
        b2 = layers.Conv2D(f, (3,3), padding='same')(b2)
        if use_bn: b2 = layers.BatchNormalization()(b2)
        b2 = layers.LeakyReLU(0.1)(b2)

        return layers.Concatenate()([b1, b2])

    def _build_mesoInception(self, input_shape=(256,256,3), use_bn=True):
        inp = keras.Input(shape=input_shape)
        x = self._inception_module(inp,  8, use_bn); x = layers.MaxPooling2D((2,2), padding='same')(x)
        x = self._inception_module(x,    8, use_bn); x = layers.MaxPooling2D((2,2), padding='same')(x)
        x = self._inception_module(x,   16, use_bn); x = layers.MaxPooling2D((2,2), padding='same')(x)
        x = self._inception_module(x,   16, use_bn); x = layers.MaxPooling2D((2,2), padding='same')(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(16, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        out = layers.Dense(1, activation='sigmoid')(x)
        return keras.Model(inp, out, name=f"MesoInception_{'bn' if use_bn else 'nobn'}")

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        # Inferencia en modo evaluación (evita efectos de BN/Dropout)
        preds = self.model(batch, training=False).numpy()

        if preds.ndim == 2 and preds.shape[1] == 1:
            p = preds[:, 0]
        elif preds.ndim == 2 and preds.shape[1] == 2:
            p = preds[:, 1]
        else:
            p = preds.reshape(-1)

        # Normalizar a prob_fake hacia afuera si es necesario
        if self.output_mode == "real":
            p = 1.0 - p
        return p
