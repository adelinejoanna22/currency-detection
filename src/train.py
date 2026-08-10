"""
Trains a classifier to distinguish genuine vs counterfeit currency
images using the hand-engineered features in features.py.

Usage:
    python train.py

Reads images from ../data/genuine and ../data/counterfeit, extracts
features for each, trains a Random Forest classifier, evaluates on a
held-out test split, and saves the trained model + scaler to
../models/.
"""

import os
import glob
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

from features import extract_features

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_dataset():
    X, y = [], []
    for label, folder in [(1, "genuine"), (0, "counterfeit")]:
        pattern = os.path.join(DATA_DIR, folder, "*.png")
        paths = glob.glob(pattern) + glob.glob(pattern.replace(".png", ".jpg"))
        for path in paths:
            try:
                X.append(extract_features(path))
                y.append(label)
            except ValueError as e:
                print(f"Skipping {path}: {e}")
    return np.array(X), np.array(y)


def main():
    print("Loading dataset...")
    X, y = load_dataset()
    if len(X) == 0:
        print("No images found. Run generate_demo_data.py first, or add real images to ../data/genuine and ../data/counterfeit.")
        return

    print(f"Loaded {len(X)} samples ({np.sum(y==1)} genuine, {np.sum(y==0)} counterfeit).")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.2%}")
    print(classification_report(y_test, y_pred, target_names=["counterfeit", "genuine"]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, os.path.join(MODEL_DIR, "classifier.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print(f"\nSaved model and scaler to {MODEL_DIR}")


if __name__ == "__main__":
    main()
