"""
utils.py
--------
Shared constants and helper functions used across the project:
- Emotion label definitions
- FER-2013 CSV loading and preprocessing (both a simple in-memory loader
  for small files, and a memory-efficient streaming splitter for the
  full-size dataset - see the "Memory-efficient dataset splitting"
  section below)
- Stress category <-> color mapping for the UI
- Haar Cascade face detector loader

Keeping these in one place avoids duplicating logic between
train_emotion.py, realtime_monitor.py, and app.py.

NOTE ON DATASET FORMATS
------------------------
FER-2013 is distributed in two common CSV shapes:
  1. The original combined release: columns `emotion, pixels, Usage`,
     where Usage is one of Training / PublicTest / PrivateTest.
  2. The Kaggle-competition release (train.csv / test.csv): columns
     `emotion, pixels` only - there is NO Usage column, because the
     competition kept the test labels private.
This project auto-detects which format it has been given (see
`detect_csv_format`) and handles both.
"""

import os
import numpy as np
import pandas as pd
import cv2

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

# FER-2013 label order (this is the official order used in the dataset)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(EMOTIONS)
IMG_SIZE = 48  # FER-2013 images are 48x48 grayscale

# Emotions that push the stress score up vs. down.
# (Used by stress_estimator.py)
STRESS_WEIGHTS = {
    "Angry": 1.0,
    "Fear": 1.0,
    "Sad": 0.8,
    "Disgust": 0.6,
    "Surprise": 0.3,   # ambiguous - mild positive weight
    "Neutral": 0.0,
    "Happy": -1.0,     # actively reduces stress score
}

STRESS_COLORS = {
    "LOW": (0, 200, 0),      # green (BGR for OpenCV)
    "MEDIUM": (0, 165, 255), # orange
    "HIGH": (0, 0, 255),     # red
}

DEFAULT_DATA_PATH = os.path.join("data", "fer2013.csv")
DEFAULT_MODEL_PATH = os.path.join("models", "emotion_cnn.keras")
RESULTS_DIR = "results"
MODELS_DIR = "models"


# ---------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------

def load_fer2013(csv_path=DEFAULT_DATA_PATH):
    """
    Loads the FER-2013 dataset from a CSV file and converts it into
    normalized image arrays and one-hot labels, split by the 'Usage'
    column into train / validation / test sets.

    Expected CSV columns: emotion, pixels, Usage
      Usage values: "Training", "PublicTest", "PrivateTest"

    Returns a dict with keys: X_train, y_train, X_val, y_val, X_test, y_test
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'.\n"
            "Please download the FER-2013 dataset (fer2013.csv) and place it "
            "at 'data/fer2013.csv' before running this script."
        )

    print(f"Loading dataset from {csv_path} ...")
    df = pd.read_csv(csv_path)

    required_cols = {"emotion", "pixels", "Usage"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"CSV is missing required columns. Expected {required_cols}, "
            f"found {set(df.columns)}"
        )

    print("Basic dataset info:")
    print(df.info())
    print("\nEmotion class distribution (0=Angry ... 6=Neutral):")
    print(df["emotion"].value_counts().sort_index())

    def pixels_to_images(pixel_series):
        images = np.zeros((len(pixel_series), IMG_SIZE, IMG_SIZE, 1), dtype="float32")
        for i, pixel_seq in enumerate(pixel_series):
            values = np.array(pixel_seq.split(), dtype="float32")
            images[i] = values.reshape(IMG_SIZE, IMG_SIZE, 1)
        images /= 255.0  # normalize to [0, 1]
        return images

    def to_one_hot(labels):
        one_hot = np.zeros((len(labels), NUM_CLASSES), dtype="float32")
        one_hot[np.arange(len(labels)), labels] = 1.0
        return one_hot

    train_df = df[df["Usage"] == "Training"]
    val_df = df[df["Usage"] == "PublicTest"]
    test_df = df[df["Usage"] == "PrivateTest"]

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(
            "One of the Usage splits (Training / PublicTest / PrivateTest) is empty. "
            "Check that your fer2013.csv file is the standard, unmodified version."
        )

    X_train = pixels_to_images(train_df["pixels"])
    y_train = to_one_hot(train_df["emotion"].values)

    X_val = pixels_to_images(val_df["pixels"])
    y_val = to_one_hot(val_df["emotion"].values)

    X_test = pixels_to_images(test_df["pixels"])
    y_test = to_one_hot(test_df["emotion"].values)

    print(f"\nTrain samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }


# ---------------------------------------------------------------------
# Memory-efficient dataset splitting (for the FULL-size FER-2013 CSV)
# ---------------------------------------------------------------------
#
# load_fer2013() above loads everything into RAM at once, which is fine
# for small files (like a validation sample) but NOT fine for the full
# dataset (hundreds of MB to a few GB). The functions below process the
# CSV in small chunks - at no point is the full file held in memory -
# and write three smaller split files to disk:
#
#   data/train_split.csv, data/val_split.csv, data/test_split.csv
#
# src/data_generator.py then reads batches directly from these split
# files during training, so RAM usage stays flat regardless of dataset
# size.

TRAIN_SPLIT_PATH = os.path.join("data", "train_split.csv")
VAL_SPLIT_PATH = os.path.join("data", "val_split.csv")
TEST_SPLIT_PATH = os.path.join("data", "test_split.csv")


def detect_csv_format(csv_path):
    """
    Peeks at just the header row (no data loaded) to figure out whether
    this CSV has the original 'Usage' column or not.

    Returns True if a 'Usage' column is present, False otherwise.
    Raises a clear error if the required emotion/pixels columns are missing.
    """
    header_df = pd.read_csv(csv_path, nrows=0)
    columns = set(header_df.columns)
    if not {"emotion", "pixels"}.issubset(columns):
        raise ValueError(
            f"'{csv_path}' is missing required columns. "
            f"Expected at least 'emotion' and 'pixels', found {columns}."
        )
    return "Usage" in columns


def prepare_splits_streaming(
    csv_path=DEFAULT_DATA_PATH,
    output_dir="data",
    val_frac=0.15,
    test_frac=0.15,
    chunksize=2000,
    seed=42,
    force=False,
):
    """
    Reads `csv_path` in small chunks (never loading the whole file into
    memory) and writes three smaller CSVs: train_split.csv, val_split.csv,
    test_split.csv, inside `output_dir`.

    - If the CSV has a 'Usage' column (Training/PublicTest/PrivateTest),
      that official split is used directly.
    - If it does NOT (e.g. the Kaggle train.csv, which only has
      emotion+pixels), each row is randomly assigned to train/val/test
      using `val_frac`/`test_frac`, based on a seeded random number per
      row - this is an approximate stratified split (large sample sizes
      keep the per-class ratios close to the overall ratios) done this
      way specifically so we never need to sort/group the whole file in
      memory first.

    Returns (train_path, val_path, test_path).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'.\n"
            "Please place the FER-2013 CSV there before running training."
        )

    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train_split.csv")
    val_path = os.path.join(output_dir, "val_split.csv")
    test_path = os.path.join(output_dir, "test_split.csv")

    if not force and all(os.path.exists(p) for p in (train_path, val_path, test_path)):
        print(
            "Split files already exist in "
            f"'{output_dir}/' (train_split.csv, val_split.csv, test_split.csv).\n"
            "Skipping the split step. Pass force=True to regenerate them."
        )
        return train_path, val_path, test_path

    has_usage = detect_csv_format(csv_path)
    print(f"Detected dataset format: {'Usage column present' if has_usage else 'no Usage column (Kaggle-style train.csv)'}")

    # Start clean
    for p in (train_path, val_path, test_path):
        if os.path.exists(p):
            os.remove(p)

    header_written = {train_path: False, val_path: False, test_path: False}
    class_counts = {"train": {}, "val": {}, "test": {}}
    rng = np.random.RandomState(seed)
    total_rows = 0

    print(f"Streaming through '{csv_path}' in chunks of {chunksize} rows ...")
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        chunk = chunk[["emotion", "pixels"] + (["Usage"] if has_usage else [])]
        total_rows += len(chunk)

        if has_usage:
            train_chunk = chunk[chunk["Usage"] == "Training"][["emotion", "pixels"]]
            val_chunk = chunk[chunk["Usage"] == "PublicTest"][["emotion", "pixels"]]
            test_chunk = chunk[chunk["Usage"] == "PrivateTest"][["emotion", "pixels"]]
        else:
            rand_vals = rng.rand(len(chunk))
            test_mask = rand_vals < test_frac
            val_mask = (rand_vals >= test_frac) & (rand_vals < test_frac + val_frac)
            train_mask = rand_vals >= (test_frac + val_frac)
            train_chunk = chunk[train_mask][["emotion", "pixels"]]
            val_chunk = chunk[val_mask][["emotion", "pixels"]]
            test_chunk = chunk[test_mask][["emotion", "pixels"]]

        for name, split_chunk, path in (
            ("train", train_chunk, train_path),
            ("val", val_chunk, val_path),
            ("test", test_chunk, test_path),
        ):
            if len(split_chunk) == 0:
                continue
            split_chunk.to_csv(path, mode="a", header=not header_written[path], index=False)
            header_written[path] = True
            for emo, cnt in split_chunk["emotion"].value_counts().items():
                class_counts[name][emo] = class_counts[name].get(emo, 0) + int(cnt)

    print(f"\nTotal rows processed: {total_rows}")
    for name in ("train", "val", "test"):
        counts = class_counts[name]
        total = sum(counts.values())
        print(f"  {name}: {total} rows | class distribution (0-6): "
              f"{ {k: counts.get(k, 0) for k in range(NUM_CLASSES)} }")

    if any(sum(class_counts[n].values()) == 0 for n in ("train", "val", "test")):
        raise ValueError(
            "One of the splits ended up empty. If your CSV uses the 'Usage' "
            "column, check that it contains 'Training'/'PublicTest'/'PrivateTest' "
            "values exactly as expected."
        )

    print(f"\nSplit files written:\n  {train_path}\n  {val_path}\n  {test_path}")
    return train_path, val_path, test_path


def count_csv_rows(csv_path):
    """Counts data rows in a CSV without loading it fully into memory."""
    with open(csv_path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # minus header


# ---------------------------------------------------------------------
# Face detection helper
# ---------------------------------------------------------------------

def load_face_detector():
    """
    Loads OpenCV's Haar Cascade frontal face detector.

    Checks for a local bundled copy first (src/haarcascade_frontalface_default.xml),
    then falls back to OpenCV's own bundled copy if available.
    """
    local_cascade_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "haarcascade_frontalface_default.xml",
    )
    candidate_paths = [local_cascade_path]
    try:
        candidate_paths.append(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except AttributeError:
        pass

    for path in candidate_paths:
        if os.path.exists(path):
            detector = cv2.CascadeClassifier(path)
            if not detector.empty():
                return detector

    raise IOError(
        "Could not load the Haar Cascade face detector - no valid "
        "haarcascade_frontalface_default.xml was found.\n"
        "Fix: download it and place it next to utils.py, e.g. (PowerShell):\n"
        '  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml" -OutFile "src\\haarcascade_frontalface_default.xml"\n'
        f"Checked: {candidate_paths}"
    )


def preprocess_face(face_img_bgr):
    """
    Takes a cropped face region (BGR, any size) and converts it into the
    48x48 normalized grayscale format the CNN expects.
    Returns an array of shape (1, 48, 48, 1) ready for model.predict().
    """
    gray = cv2.cvtColor(face_img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    return normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)


def ensure_dirs():
    """Creates models/ and results/ directories if they don't already exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
