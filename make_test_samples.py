"""
Copy 10 random images from data/test into test_images/ as test_sample_01.jpg ...
(alternating Cat, Dog) and write test_images/labels.csv with the expected labels.
Use these in the Gradio app for Section IV of the report.
"""
import os
import random
import shutil

DATA_TEST = os.path.join("data", "test")
OUT = "test_images"
N = 10

random.seed(7)
os.makedirs(OUT, exist_ok=True)
classes = sorted(os.listdir(DATA_TEST))  # ['cats', 'dogs']
per_class = N // len(classes)
pools = {c: random.sample(os.listdir(os.path.join(DATA_TEST, c)), per_class) for c in classes}

rows = ["file,expected_label,source"]
for i in range(N):
    c = classes[i % len(classes)]
    src = os.path.join(DATA_TEST, c, pools[c][i // len(classes)])
    dst_name = f"test_sample_{i + 1:02d}.jpg"
    shutil.copy(src, os.path.join(OUT, dst_name))
    rows.append(f"{dst_name},{c.rstrip('s').capitalize()},{src}")

with open(os.path.join(OUT, "labels.csv"), "w") as f:
    f.write("\n".join(rows) + "\n")
print("\n".join(rows))
