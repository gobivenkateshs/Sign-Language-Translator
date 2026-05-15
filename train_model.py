"""
train_model.py
--------------
Trains a CNN on the collected hand-sign dataset.
Usage:
    python train_model.py

Output:
    model/sign_model.h5        – saved Keras model
    model/class_names.txt      – class order used during training
    model/training_history.png – accuracy/loss curves
"""

import os
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from PIL import Image

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_DIR  = "dataset"
MODEL_DIR    = "model"
MODEL_PATH   = os.path.join(MODEL_DIR, "sign_model.h5")
CLASSES_PATH = os.path.join(MODEL_DIR, "class_names.txt")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.png")

CLASSES   = ["hello", "yes", "no", "thankyou", "please"]
IMG_SIZE  = 64
BATCH     = 32
EPOCHS    = 50
TEST_SIZE = 0.15
VAL_SIZE  = 0.15   # fraction of training set used for validation

os.makedirs(MODEL_DIR, exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_dataset():
    X, y = [], []
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(DATASET_DIR, cls)
        if not os.path.isdir(folder):
            print(f"[WARN] Folder not found: {folder}")
            continue
        imgs = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]
        print(f"  {cls:10s}: {len(imgs)} images")
        for fname in imgs:
            path = os.path.join(folder, fname)
            img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            arr = np.array(img, dtype="float32")
            X.append(arr)
            y.append(idx)
    return np.array(X, dtype="float32"), np.array(y, dtype="int32")


def build_model(num_classes: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.3),

        # Classifier
        layers.Flatten(),
        layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="sign_cnn")
    return model


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Training History", fontsize=14)

    axes[0].plot(history.history["accuracy"],   label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"],   label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(HISTORY_PATH, dpi=120)
    plt.close()
    print(f"[✓] History plot saved → {HISTORY_PATH}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("\n=== Sign Language CNN Trainer ===\n")
    print("Loading dataset …")
    X, y = load_dataset()

    if len(X) == 0:
        print("[ERROR] No images found. Run data_collection.py first.")
        return

    # Normalise
    X = X / 255.0

    # Split: train+val  /  test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=42)

    # Split: train  /  val
    val_fraction = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_fraction, stratify=y_train_val, random_state=42)

    print(f"\nSplit  →  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    # Class weights to handle imbalance
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = dict(enumerate(weights))

    # Data augmentation (applied only to training set)
    # Uses a simple numpy-based augmenter – works on every TF/Keras version.
    def augment(img):
        """Apply random augmentations to a single HxWx3 float32 image [0,1]."""
        h, w = img.shape[:2]
        # Random rotation ±15°
        angle = random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        # Random translate ±10%
        tx, ty = random.uniform(-0.1, 0.1) * w, random.uniform(-0.1, 0.1) * h
        T = np.float32([[1, 0, tx], [0, 1, ty]])
        img = cv2.warpAffine(img, T, (w, h), borderMode=cv2.BORDER_REFLECT)
        # Random zoom ±15%
        scale = random.uniform(0.85, 1.15)
        zh, zw = int(h * scale), int(w * scale)
        img = cv2.resize(img, (zw, zh))
        if scale > 1:
            y0 = (zh - h) // 2; x0 = (zw - w) // 2
            img = img[y0:y0+h, x0:x0+w]
        else:
            pad_h = (h - zh) // 2; pad_w = (w - zw) // 2
            img = np.pad(img, ((pad_h, h-zh-pad_h), (pad_w, w-zw-pad_w), (0, 0)), mode="reflect")
        img = img[:h, :w]  # ensure exact size after zoom
        img = cv2.resize(img, (w, h))
        # Random brightness ±20%
        img = np.clip(img * random.uniform(0.8, 1.2), 0, 1).astype("float32")
        return img

    def aug_generator(X, y, batch_size):
        """Infinite generator yielding augmented batches."""
        n = len(X)
        indices = np.arange(n)
        while True:
            np.random.shuffle(indices)
            for start in range(0, n, batch_size):
                idx = indices[start:start + batch_size]
                batch_X = np.array([augment(X[i]) for i in idx])
                batch_y = y[idx]
                yield batch_X, batch_y

    train_gen = aug_generator(X_train, y_train, BATCH)

    # Build & compile
    model = build_model(len(CLASSES))
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks
    cb_list = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=10,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=5, min_lr=1e-6, verbose=1),
        callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy",
                                  save_best_only=True, verbose=1),
    ]

    steps = max(1, len(X_train) // BATCH)
    print(f"\nTraining for up to {EPOCHS} epochs …\n")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        class_weight=class_weight,
        callbacks=cb_list,
        verbose=1,
    )

    # Evaluate on held-out test set
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✓ Test accuracy: {acc*100:.2f}%  |  Test loss: {loss:.4f}")

    # Save class names
    with open(CLASSES_PATH, "w") as f:
        f.write("\n".join(CLASSES))
    print(f"[✓] Class names  → {CLASSES_PATH}")

    plot_history(history)
    print(f"[✓] Model saved  → {MODEL_PATH}")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
