"""
Split ANY downloaded Cat/Dog dataset into the structure required by the lab:

    data/train/cats  data/train/dogs   (80%)
    data/test/cats   data/test/dogs    (20%)

Works with datasets organised as Cat/ and Dog/ folders, already split into
train/test folders, or flat files named like cat.1.jpg / dog.1.jpg.
Broken or unreadable images are skipped automatically.

Usage:
    python split_dataset.py <folder you extracted the Kaggle zip into>
Example:
    python split_dataset.py raw
"""
import os
import random
import sys

from PIL import Image

OUT = "data"
TEST_RATIO = 0.20
SEED = 42
EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def label_of(path, root):
    """Look at the filename first, then the parent folders, for 'cat' or 'dog'."""
    rel = os.path.relpath(path, root)
    parts = [p.lower() for p in reversed(rel.split(os.sep))]
    for p in parts:
        if p.startswith("cat"):
            return "cats"
        if p.startswith("dog"):
            return "dogs"
    return None  # unlabeled (e.g. Kaggle's test1/ folder) -> skipped


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("Usage: python split_dataset.py <folder with the extracted dataset>")
    src = sys.argv[1]
    if os.path.abspath(src) == os.path.abspath(OUT):
        sys.exit(f"Extract the dataset into a different folder than '{OUT}' (e.g. 'raw').")

    files = {"cats": [], "dogs": []}
    skipped_unlabeled = 0
    for root, _, names in os.walk(src):
        for n in names:
            if n.lower().endswith(EXTS):
                path = os.path.join(root, n)
                lab = label_of(path, src)
                if lab:
                    files[lab].append(path)
                else:
                    skipped_unlabeled += 1

    if not files["cats"] or not files["dogs"]:
        sys.exit(f"Could not find cat and dog images in '{src}'. Found: "
                 f"{len(files['cats'])} cats, {len(files['dogs'])} dogs.")

    random.seed(SEED)
    broken = 0
    summary = {}
    for lab, paths in files.items():
        random.shuffle(paths)
        n_test = int(len(paths) * TEST_RATIO)
        splits = {"test": paths[:n_test], "train": paths[n_test:]}
        for split, split_paths in splits.items():
            out_dir = os.path.join(OUT, split, lab)
            os.makedirs(out_dir, exist_ok=True)
            count = 0
            for i, p in enumerate(split_paths):
                try:
                    with Image.open(p) as img:
                        # re-save as a clean RGB JPEG so TensorFlow can always read it
                        img.convert("RGB").save(os.path.join(out_dir, f"{lab[:-1]}_{i:05d}.jpg"), quality=95)
                    count += 1
                except Exception:
                    broken += 1
            summary[(split, lab)] = count
            print(f"{split}/{lab}: {count} images")

    n_train = summary[("train", "cats")] + summary[("train", "dogs")]
    n_test = summary[("test", "cats")] + summary[("test", "dogs")]
    total = n_train + n_test
    print("-" * 40)
    print(f"Train: {n_train} ({n_train / total:.0%})   Test: {n_test} ({n_test / total:.0%})   Total: {total}")
    print(f"Broken images skipped: {broken}   Unlabeled images skipped: {skipped_unlabeled}")


if __name__ == "__main__":
    main()
