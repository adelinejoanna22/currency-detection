"""
Generates a small synthetic demo dataset so the pipeline can be run
and tested end-to-end without a real currency image dataset.

IMPORTANT: These are NOT real currency images. They're procedurally
generated placeholders (structured patterns for "genuine", noisier/
blurrier versions for "counterfeit") that only exist to prove the
pipeline works mechanically. For real-world accuracy, replace the
data/genuine and data/counterfeit folders with actual scanned note
images before training.
"""

import cv2
import numpy as np
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def make_genuine_note(seed):
    """Simulates a 'genuine' note: crisp edges, consistent color
    bands, low noise — mimicking clean, well-printed currency."""
    rng = np.random.default_rng(seed)
    img = np.full((150, 300, 3), 200, dtype=np.uint8)
    img[:, :] = [190, 210, 170]  # base tone
    # crisp horizontal security-thread-like lines
    for y in range(20, 130, 15):
        cv2.line(img, (10, y), (290, y), (40, 40, 40), 1)
    # sharp central emblem
    cv2.rectangle(img, (120, 50), (180, 100), (60, 60, 160), -1)
    cv2.rectangle(img, (120, 50), (180, 100), (0, 0, 0), 2)
    noise = rng.normal(0, 3, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def make_counterfeit_note(seed):
    """Simulates a 'counterfeit' note: blurrier, higher noise, drifted
    color balance, less crisp detail — mimicking a lower-quality
    reproduction."""
    rng = np.random.default_rng(seed + 1000)
    img = np.full((150, 300, 3), 200, dtype=np.uint8)
    img[:, :] = [175, 195, 190]  # slightly off base tone
    for y in range(20, 130, 15):
        cv2.line(img, (10, y), (290, y), (70, 70, 70), 1)
    cv2.rectangle(img, (118, 52), (182, 102), (80, 70, 150), -1)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    noise = rng.normal(0, 12, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def generate_dataset(n_per_class=40):
    genuine_dir = os.path.join(OUT_DIR, "genuine")
    counterfeit_dir = os.path.join(OUT_DIR, "counterfeit")
    os.makedirs(genuine_dir, exist_ok=True)
    os.makedirs(counterfeit_dir, exist_ok=True)

    for i in range(n_per_class):
        cv2.imwrite(os.path.join(genuine_dir, f"genuine_{i}.png"), make_genuine_note(i))
        cv2.imwrite(os.path.join(counterfeit_dir, f"counterfeit_{i}.png"), make_counterfeit_note(i))

    print(f"Generated {n_per_class} genuine and {n_per_class} counterfeit demo images in {OUT_DIR}")


if __name__ == "__main__":
    generate_dataset()
