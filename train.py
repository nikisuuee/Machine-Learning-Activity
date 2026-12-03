"""
Laboratory 3 - Train three CNNs for Cat vs Dog classification.

Expected dataset layout (e.g. Kaggle "salader/dogs-vs-cats"):
    data/
      train/
        cats/  *.jpg
        dogs/  *.jpg
      test/
        cats/  *.jpg
        dogs/  *.jpg

Usage:
    python train.py                       # train all three models
    python train.py --models simple_cnn   # train only one
    python train.py --epochs 5            # quick run (override epochs)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

MODELS_DIR = "models"
LOGS_DIR = "logs"
PLOTS_DIR = "plots"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_datasets(data_dir, val_split=0.2):
    train_dir = os.path.join(data_dir, "train")
    common = dict(
        validation_split=val_split,
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
    )
    train_ds = keras.utils.image_dataset_from_directory(train_dir, subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(train_dir, subset="validation", **common)
    class_names = train_ds.class_names  # alphabetical, e.g. ['cats', 'dogs'] -> 0 = cat, 1 = dog

    autotune = tf.data.AUTOTUNE
    # Skip unreadable/corrupt images instead of crashing mid-epoch
    train_ds = train_ds.ignore_errors().prefetch(autotune)
    val_ds = val_ds.ignore_errors().prefetch(autotune)
    return train_ds, val_ds, class_names


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def build_simple_cnn():
    """1-2 Conv2D layers, basic pooling, dense output."""
    return keras.Sequential([
        keras.Input(shape=IMG_SIZE + (3,)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ], name="simple_cnn")


def build_deeper_cnn():
    """3+ Conv2D layers, MaxPool, increasing filters."""
    return keras.Sequential([
        keras.Input(shape=IMG_SIZE + (3,)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(256, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ], name="deeper_cnn")


def build_optimized_cnn():
    """Dropout + Batch Normalization + Data Augmentation."""
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")  # only active during training, ignored at prediction time

    def conv_block(x, filters):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        return x

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for f in (32, 64, 128, 256):
        x = conv_block(x, f)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="optimized_cnn")


MODEL_CONFIGS = {
    # name: (builder, default epochs, use early-stopping callbacks)
    "simple_cnn": (build_simple_cnn, 10, False),
    "deeper_cnn": (build_deeper_cnn, 15, False),
    "optimized_cnn": (build_optimized_cnn, 25, True),
}


# ----------------------------------------------------------------------------
# Training helpers
# ----------------------------------------------------------------------------
def plot_history(history, name):
    h = history.history
    epochs = range(1, len(h["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, h["accuracy"], label="train")
    ax1.plot(epochs, h["val_accuracy"], label="validation")
    ax1.set_title(f"{name} - accuracy"); ax1.set_xlabel("epoch"); ax1.legend()
    ax2.plot(epochs, h["loss"], label="train")
    ax2.plot(epochs, h["val_loss"], label="validation")
    ax2.set_title(f"{name} - loss"); ax2.set_xlabel("epoch"); ax2.legend()
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{name}_history.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def train_one(name, train_ds, val_ds, epochs_override=None):
    builder, default_epochs, use_callbacks = MODEL_CONFIGS[name]
    epochs = epochs_override or default_epochs
    model = builder()
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    print("\n" + "=" * 70)
    print(f"Training {name}  ({epochs} epochs)")
    print("=" * 70)
    model.summary()

    callbacks = [keras.callbacks.CSVLogger(os.path.join(LOGS_DIR, f"{name}_log.csv"))]
    if use_callbacks:
        callbacks += [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    model_path = os.path.join(MODELS_DIR, f"{name}.keras")
    model.save(model_path)
    plot_history(history, name)

    h = history.history
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)  # final (or best-restored) weights
    return {
        "model": f"{name}.keras",
        "epochs_run": len(h["loss"]),
        "train_accuracy": round(float(h["accuracy"][-1]), 4),
        "train_loss": round(float(h["loss"][-1]), 4),
        "val_accuracy": round(float(val_acc), 4),
        "val_loss": round(float(val_loss), 4),
        "params": int(model.count_params()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data", help="folder that contains train/ and test/")
    parser.add_argument("--models", nargs="+", default=list(MODEL_CONFIGS), choices=list(MODEL_CONFIGS))
    parser.add_argument("--epochs", type=int, default=None, help="override epochs for every model")
    args = parser.parse_args()

    for d in (MODELS_DIR, LOGS_DIR, PLOTS_DIR):
        os.makedirs(d, exist_ok=True)

    print("TensorFlow:", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
    train_ds, val_ds, class_names = load_datasets(args.data)
    print("Classes:", class_names)
    with open(os.path.join(MODELS_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f)

    results_path = os.path.join(LOGS_DIR, "training_results.json")
    results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)

    for name in args.models:
        results[name] = train_one(name, train_ds, val_ds, args.epochs)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY (copy into Section III of the report)")
    print("=" * 70)
    print(f"{'Model':<22}{'Train Acc':>10}{'Val Acc':>10}{'Val Loss':>10}{'Epochs':>8}")
    for r in results.values():
        print(f"{r['model']:<22}{r['train_accuracy']:>10.4f}{r['val_accuracy']:>10.4f}"
              f"{r['val_loss']:>10.4f}{r['epochs_run']:>8}")


if __name__ == "__main__":
    main()
