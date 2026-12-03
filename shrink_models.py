"""
Make the .keras model files about 3x smaller by removing the optimizer state
(only needed to continue training, not for predictions). Accuracy is unchanged.
"""
import os

from tensorflow import keras

MODELS_DIR = "models"

for f in ["simple_cnn.keras", "deeper_cnn.keras", "optimized_cnn.keras"]:
    path = os.path.join(MODELS_DIR, f)
    if not os.path.exists(path):
        print(f"Skipping {f} (not found)")
        continue
    before = os.path.getsize(path) / 1024**2
    model = keras.models.load_model(path, compile=False)
    model.save(path)
    after = os.path.getsize(path) / 1024**2
    print(f"{f}: {before:.1f} MB -> {after:.1f} MB")