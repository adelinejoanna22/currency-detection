"""
Feature extraction for currency authentication.

Pulls a set of hand-engineered image features that are commonly used
as cheap, interpretable signals for counterfeit detection: color
histogram statistics, edge density (security threads / fine print
tend to produce sharper edges on genuine notes), and texture
statistics via Local Binary Patterns.

This is intentionally a classical CV + classical ML pipeline (OpenCV
for preprocessing, scikit-learn for classification) rather than a
deep-learning approach, since the goal was to build and understand
the full pipeline end to end.
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern


def load_and_preprocess(image_path, size=(300, 150)):
    """Load an image, resize to a standard size, and return both the
    color and grayscale versions for downstream feature extraction."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    img = cv2.resize(img, size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def color_histogram_features(img, bins=8):
    """Compute a normalized color histogram per channel. Genuine notes
    tend to have consistent, controlled ink color distributions;
    poor-quality counterfeits often drift in color balance."""
    features = []
    for channel in range(3):
        hist = cv2.calcHist([img], [channel], None, [bins], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist)
    return np.array(features)


def edge_density_feature(gray):
    """Fraction of pixels detected as edges by the Canny detector.
    Fine print and security threads on genuine notes tend to produce
    a distinct edge density signature compared to blurrier reproductions."""
    edges = cv2.Canny(gray, 100, 200)
    return np.array([np.sum(edges > 0) / edges.size])


def texture_features(gray, radius=1, n_points=8):
    """Local Binary Pattern histogram — captures texture patterns,
    useful for picking up on paper texture and print quality
    differences between genuine and counterfeit notes."""
    lbp = local_binary_pattern(gray, n_points, radius, method="uniform")
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist


def extract_features(image_path):
    """Full feature vector for one image: color histogram + edge
    density + texture, concatenated into a single fixed-length array."""
    img, gray = load_and_preprocess(image_path)
    color_feats = color_histogram_features(img)
    edge_feat = edge_density_feature(gray)
    texture_feats = texture_features(gray)
    return np.concatenate([color_feats, edge_feat, texture_feats])
