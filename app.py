"""
Gradio web app: upload an image, pick a model, get Cat/Dog prediction + confidence.

Usage:
    python app.py           -> open http://127.0.0.1:7860
"""
import json
import os

import gradio as gr
import numpy as np
from tensorflow import keras

MODELS_DIR = "models"
MODEL_FILES = ["simple_cnn.keras", "deeper_cnn.keras", "optimized_cnn.keras"]
TEST_IMAGES_DIR = "test_images"

# Class order comes from training (alphabetical folder names: cats=0, dogs=1)
class_names = ["cats", "dogs"]
cn_path = os.path.join(MODELS_DIR, "class_names.json")
if os.path.exists(cn_path):
    with open(cn_path) as f:
        class_names = json.load(f)
LABELS = [c.rstrip("s").capitalize() for c in class_names]  # "cats" -> "Cat"

available = [m for m in MODEL_FILES if os.path.exists(os.path.join(MODELS_DIR, m))]
if not available:
    raise SystemExit("No models found in ./models - run `python train.py` first.")

_cache = {}


def get_model(name):
    if name not in _cache:
        _cache[name] = keras.models.load_model(os.path.join(MODELS_DIR, name))
    return _cache[name]


def predict(image, model_name):
    if image is None:
        return None, "Please upload an image first."
    model = get_model(model_name)
    h, w = model.input_shape[1:3]
    img = image.convert("RGB").resize((w, h))
    arr = np.expand_dims(np.asarray(img, dtype=np.float32), 0)  # model rescales /255 itself

    p_second = float(model.predict(arr, verbose=0)[0][0])  # sigmoid = probability of class 1 (Dog)
    probs = {LABELS[0]: 1.0 - p_second, LABELS[1]: p_second}
    label = max(probs, key=probs.get)
    summary = f"Predicted: {label}  |  Confidence: {probs[label] * 100:.2f}%  |  Model: {model_name}"
    return probs, summary


examples = None
if os.path.isdir(TEST_IMAGES_DIR):
    files = sorted(f for f in os.listdir(TEST_IMAGES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    examples = [[os.path.join(TEST_IMAGES_DIR, f), available[-1]] for f in files] or None

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Upload a cat or dog image"),
        gr.Dropdown(choices=available, value=available[-1], label="Select model"),
    ],
    outputs=[
        gr.Label(num_top_classes=2, label="Class probabilities"),
        gr.Textbox(label="Result"),
    ],
    title="Cat vs Dog Classifier - Laboratory 3",
    description="Compare simple_cnn, deeper_cnn and optimized_cnn on your own images.",
    examples=examples,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
