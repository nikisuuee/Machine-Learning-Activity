"""Print the values needed for Section II (Environment and Dataset Summary)."""
import os
import platform
import sys

import gradio
import tensorflow as tf

DATA = "data"
EXTS = (".jpg", ".jpeg", ".png")


def count_and_size(folder):
    n, size = 0, 0
    for root, _, files in os.walk(folder):
        for f in files:
            size += os.path.getsize(os.path.join(root, f))
            if f.lower().endswith(EXTS):
                n += 1
    return n, size


print("=== System Environment ===")
print("Python Version     :", sys.version.split()[0])
print("TensorFlow/Keras   :", tf.__version__, "/", tf.keras.__version__)
print("Gradio Version     :", gradio.__version__)
print("OS                 :", platform.platform())
print("CPU                :", platform.processor() or platform.machine())
print("GPU                :", tf.config.list_physical_devices("GPU") or "None (CPU only)")

print("\n=== Dataset ===")
n_train, s_train = count_and_size(os.path.join(DATA, "train"))
n_test, s_test = count_and_size(os.path.join(DATA, "test"))
print("Training images    :", n_train, "(80% train / 20% validation split in train.py)")
print("Testing images     :", n_test)
print(f"Total size         : {(s_train + s_test) / 1024**2:.1f} MB")
