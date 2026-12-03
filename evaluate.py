"""
Evaluate the trained models on the TEST set and save a confusion matrix per model.

Usage:
    python evaluate.py
Outputs:
    plots/<model>_confusion_matrix.png
    logs/test_results.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from tensorflow import keras

MODEL_FILES = ["simple_cnn.keras", "deeper_cnn.keras", "optimized_cnn.keras"]
MODELS_DIR = "models"
PLOTS_DIR = "plots"
LOGS_DIR = "logs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    results = {}
    for fname in MODEL_FILES:
        path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(path):
            print(f"Skipping {fname} (not trained yet)")
            continue
        model = keras.models.load_model(path)
        img_size = tuple(model.input_shape[1:3])

        test_ds = keras.utils.image_dataset_from_directory(
            os.path.join(args.data, "test"), image_size=img_size, batch_size=32,
            label_mode="binary", shuffle=False)  # shuffle=False keeps labels aligned with predictions
        class_names = test_ds.class_names

        y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel().astype(int)
        y_prob = model.predict(test_ds, verbose=1).ravel()
        y_pred = (y_prob >= 0.5).astype(int)

        acc = float((y_true == y_pred).mean())
        cm = confusion_matrix(y_true, y_pred)
        print(f"\n===== {fname} =====")
        print(f"Test accuracy: {acc:.4f}")
        print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

        disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
        disp.plot(cmap="Blues", values_format="d")
        plt.title(f"{fname}\nTest accuracy = {acc:.2%}")
        plt.tight_layout()
        out = os.path.join(PLOTS_DIR, f"{fname.replace('.keras', '')}_confusion_matrix.png")
        plt.savefig(out, dpi=120)
        plt.close()
        print("Saved", out)

        results[fname] = {"test_accuracy": round(acc, 4), "confusion_matrix": cm.tolist()}

    with open(os.path.join(LOGS_DIR, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
