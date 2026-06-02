"""
AgriScan IA — Entrenamiento CNN con MobileNetV2
Dataset: PlantVillage (Kaggle: abdallahalidev/plantvillage-dataset)
Estructura esperada tras descargar:
    data/plantvillage/color/
        Apple___Apple_scab/
        Apple___Black_rot/
        ... (38 carpetas)
Exporta: model/agriscan_mobilenetv2.h5
         model/class_names.json
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# ─── Configuración ────────────────────────────────────────────────────
IMG_SIZE         = (224, 224)
BATCH_SIZE       = 32
EPOCHS_BASE      = 10       # cabeza clasificadora (base congelada)
EPOCHS_FINE      = 15       # fine-tuning (últimas 30 capas)
LR_BASE          = 1e-3
LR_FINE          = 1e-5
# PlantVillage viene en: plantvillage dataset/color/  (carpetas por clase)
DATA_DIR         = "plantvillage dataset/color"
MODEL_OUT        = "model/agriscan_mobilenetv2.h5"
CLASSES_OUT      = "model/class_names.json"
VAL_SPLIT        = 0.15     # 15% validación, 15% test, 70% train

# 38 clases reales de PlantVillage
PLANTVILLAGE_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
NUM_CLASSES = len(PLANTVILLAGE_CLASSES)   # 38

# ─── Generadores ──────────────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=VAL_SPLIT,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.25,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode="nearest",
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=VAL_SPLIT,
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=42,
)

val_gen = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=42,
)

print(f"Clases detectadas: {train_gen.num_classes}")
print(f"Train: {train_gen.samples} imágenes")
print(f"Val:   {val_gen.samples} imágenes")

# ─── Pesos de clase (manejo de desbalance) ────────────────────────────
from sklearn.utils.class_weight import compute_class_weight
labels = train_gen.classes
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels,
)
class_weights = dict(enumerate(class_weights))

# ─── Arquitectura MobileNetV2 ─────────────────────────────────────────
base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs  = tf.keras.Input(shape=(*IMG_SIZE, 3))
x       = base_model(inputs, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.Dense(256, activation="relu")(x)
x       = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model   = models.Model(inputs, outputs)
model.summary()

# ─── Fase 1: entrenar solo la cabeza ─────────────────────────────────
model.compile(
    optimizer=optimizers.Adam(LR_BASE),
    loss="categorical_crossentropy",
    metrics=["accuracy",
             tf.keras.metrics.Precision(name="precision"),
             tf.keras.metrics.Recall(name="recall")],
)

cb1 = [
    callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
                            restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                patience=3, verbose=1),
    callbacks.ModelCheckpoint("model/ckpt_phase1.h5",
                              monitor="val_accuracy", save_best_only=True),
]

history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_BASE,
    class_weight=class_weights,
    callbacks=cb1,
)

# ─── Fase 2: fine-tuning últimas 30 capas ────────────────────────────
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=optimizers.Adam(LR_FINE),
    loss="categorical_crossentropy",
    metrics=["accuracy",
             tf.keras.metrics.Precision(name="precision"),
             tf.keras.metrics.Recall(name="recall")],
)

cb2 = [
    callbacks.EarlyStopping(monitor="val_accuracy", patience=7,
                            restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                patience=3, verbose=1),
    callbacks.ModelCheckpoint("model/ckpt_phase2.h5",
                              monitor="val_accuracy", save_best_only=True),
]

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_FINE,
    class_weight=class_weights,
    callbacks=cb2,
)

# ─── Guardar modelo .h5 y clases ─────────────────────────────────────
os.makedirs("model", exist_ok=True)
model.save(MODEL_OUT)
print(f"\nModelo guardado: {MODEL_OUT}")

idx_to_class = {str(v): k for k, v in train_gen.class_indices.items()}
with open(CLASSES_OUT, "w") as f:
    json.dump(idx_to_class, f, ensure_ascii=False, indent=2)
print(f"Clases guardadas: {CLASSES_OUT}")

# ─── Curvas de entrenamiento ──────────────────────────────────────────
def plot_history(h1, h2, metric):
    vals     = h1.history[metric]     + h2.history[metric]
    val_vals = h1.history["val_"+metric] + h2.history["val_"+metric]
    pivot    = len(h1.history[metric])
    ep       = range(1, len(vals)+1)
    plt.figure(figsize=(9, 4))
    plt.plot(ep, vals,     label="Train")
    plt.plot(ep, val_vals, label="Val")
    plt.axvline(pivot, color="gray", linestyle="--",
                alpha=.6, label="Fine-tuning inicia")
    plt.xlabel("Época"); plt.ylabel(metric.capitalize())
    plt.title(f"Lif CNN — {metric}")
    plt.legend(); plt.tight_layout()
    os.makedirs("model", exist_ok=True)
    plt.savefig(f"model/{metric}_curve.png", dpi=150)
    print(f"Gráfica: model/{metric}_curve.png")

plot_history(history1, history2, "accuracy")
plot_history(history1, history2, "loss")
