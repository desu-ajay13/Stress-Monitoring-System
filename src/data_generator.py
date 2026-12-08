"""
data_generator.py
------------------
A memory-efficient Keras data generator (`FER2013Sequence`) that reads
FER-2013-style CSV rows (columns: emotion, pixels) directly from disk,
one batch at a time - the full CSV is never loaded into RAM.

How it stays memory-efficient:
1. On creation, it makes ONE fast pass over the split file using
   Python's built-in file object to record the *byte offset* of every
   data row (skipping the header). This index only stores small
   integers (8 bytes each) - even a CSV with millions of rows produces
   an index of just a few MB in RAM.
2. For each training batch, it seeks directly to the stored byte
   offsets and reads only those specific lines from disk - never a
   full-file scan per batch, and never more than `batch_size` images
   held in memory at once.

Used by train_emotion.py together with utils.prepare_splits_streaming(),
which creates the train_split.csv / val_split.csv / test_split.csv files
this generator reads from.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import IMG_SIZE, NUM_CLASSES  # noqa: E402

import csv
import numpy as np
import tensorflow as tf


class FER2013Sequence(tf.keras.utils.Sequence):
    """
    Memory-efficient Keras Sequence for a single FER-2013 split CSV
    (columns: emotion, pixels - no Usage column needed, since the split
    into train/val/test has already happened before this file is read).
    """

    def __init__(self, csv_path, batch_size=64, shuffle=True, seed=42):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Split file not found: '{csv_path}'. "
                "Run utils.prepare_splits_streaming() first (train_emotion.py does this automatically)."
            )
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)

        self.offsets = self._index_rows()
        if len(self.offsets) == 0:
            raise ValueError(f"No data rows found in '{csv_path}'.")

        self.indices = np.arange(len(self.offsets))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def _index_rows(self):
        """Records the byte offset of every data row without holding pixel data in memory."""
        offsets = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            f.readline()  # skip header
            offset = f.tell()
            line = f.readline()
            while line:
                if line.strip():
                    offsets.append(offset)
                offset = f.tell()
                line = f.readline()
        return offsets

    def __len__(self):
        """Number of batches per epoch."""
        return int(np.ceil(len(self.offsets) / self.batch_size))

    def __getitem__(self, batch_index):
        """Reads and parses only this batch's rows from disk."""
        start = batch_index * self.batch_size
        end = start + self.batch_size
        batch_row_ids = self.indices[start:end]

        batch_X = np.zeros((len(batch_row_ids), IMG_SIZE, IMG_SIZE, 1), dtype="float32")
        batch_y = np.zeros((len(batch_row_ids), NUM_CLASSES), dtype="float32")

        with open(self.csv_path, "r", encoding="utf-8") as f:
            for i, row_id in enumerate(batch_row_ids):
                f.seek(self.offsets[row_id])
                line = f.readline()
                emotion_str, pixels_str = next(csv.reader([line]))

                pixels = np.array(pixels_str.split(), dtype="float32")
                pixels = pixels.reshape(IMG_SIZE, IMG_SIZE, 1) / 255.0

                batch_X[i] = pixels
                batch_y[i, int(emotion_str)] = 1.0

        return batch_X, batch_y

    def on_epoch_end(self):
        """Called automatically by Keras after each epoch; reshuffles row order."""
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def num_samples(self):
        return len(self.offsets)
