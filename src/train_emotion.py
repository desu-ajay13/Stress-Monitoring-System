"""
train_emotion.py
-----------------
Part 1 (dataset preprocessing) + Part 2 (CNN model) + Part 3 (evaluation)
of the project pipeline.

Run from the project root:
    python src/train_emotion.py

MEMORY-EFFICIENT DESIGN
------------------------
The full FER-2013 CSV can be very large (hundreds of MB to a few GB), so
this script never loads the entire file into RAM:

1. utils.prepare_splits_streaming() reads data/fer2013.csv in small
   chunks and writes three smaller files: data/train_split.csv,
   data/val_split.csv, data/test_split.csv. It auto-detects whether the
   CSV has the original 'Usage' column or is the Kaggle-style
   'emotion,pixels'-only train.csv, and splits accordingly.
2. data_generator.FER2013Sequence reads each split file in on-demand
   batches during training (see that file's docstring for how the
   byte-offset indexing works).
3. model.fit() is called with these generators instead of full X/y
   NumPy arrays.

This means training works the same way whether your CSV is 50 MB or
5 GB - RAM usage stays roughly flat, proportional to batch_size, not
dataset size.

What this script does end to end:
1. Streams + splits the dataset (skipped automatically if already done)
2. Builds a simple CNN in Keras
3. Trains it with EarlyStopping + ModelCheckpoint, reading batches from disk
4. Evaluates on train / validation / test sets
5. Saves accuracy/loss curves and a confusion matrix to results/
6. Saves the final trained model to models/emotion_cnn.keras

No fake numbers are used anywhere in this file - every metric printed
or plotted comes directly from model.evaluate() / model.predict() on
the actual data.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (  # noqa: E402
    EMOTIONS, NUM_CLASSES, IMG_SIZE,
    DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, RESULTS_DIR, ensure_dirs,
    prepare_splits_streaming,
)
from data_generator import FER2013Sequence  # noqa: E402

import numpy as np
import matplotlib
matplotlib.use("Agg")  # allow saving plots without a display
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Training hyperparameters - adjust here if needed
BATCH_SIZE = 64
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 6


def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=NUM_CLASSES):
    """
    Builds the CNN using the beginner-friendly architecture requested:

    Input -> Conv2D -> BatchNorm -> MaxPool -> Dropout
          -> Conv2D -> BatchNorm -> MaxPool -> Dropout
          -> Conv2D -> MaxPool
          -> Flatten -> Dense -> Dropout -> Softmax
    """
    model = models.Sequential(name="Emotion_CNN")

    # Block 1
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # Classifier head
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, results_dir=RESULTS_DIR):
    """Saves training vs validation accuracy and loss curves."""
    plt.figure(figsize=(7, 5))
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "accuracy.png"))
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "loss.png"))
    plt.close()

    print(f"Saved accuracy.png and loss.png to {results_dir}/")


def plot_confusion_matrix(y_true, y_pred, results_dir=RESULTS_DIR):
    """Saves a confusion matrix heatmap for the test set predictions."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix (Test Set)")
    plt.colorbar()
    tick_marks = np.arange(len(EMOTIONS))
    plt.xticks(tick_marks, EMOTIONS, rotation=45)
    plt.yticks(tick_marks, EMOTIONS)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix.png"))
    plt.close()
    print(f"Saved confusion_matrix.png to {results_dir}/")
    return cm


def collect_predictions(model, generator):
    """
    Runs model.predict() batch-by-batch over a generator and collects
    y_true / y_pred as plain arrays of class indices (small - just one
    int per sample - so this stays memory-cheap even for a large test set).
    """
    y_true = []
    y_pred = []
    for i in range(len(generator)):
        X_batch, y_batch = generator[i]
        preds = model.predict(X_batch, verbose=0)
        y_true.extend(np.argmax(y_batch, axis=1).tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())
    return np.array(y_true), np.array(y_pred)


def main():
    ensure_dirs()

    # ---------------- Part 1: Dataset preprocessing (streaming) ----------------
    train_path, val_path, test_path = prepare_splits_streaming(
        csv_path=DEFAULT_DATA_PATH,
        output_dir="data",
        val_frac=0.15,
        test_frac=0.15,
        chunksize=2000,
        seed=42,
        force=False,  # set True to force re-splitting (e.g. after replacing the CSV)
    )

    train_gen = FER2013Sequence(train_path, batch_size=BATCH_SIZE, shuffle=True)
    val_gen = FER2013Sequence(val_path, batch_size=BATCH_SIZE, shuffle=False)
    test_gen = FER2013Sequence(test_path, batch_size=BATCH_SIZE, shuffle=False)

    print(f"\nTrain samples: {train_gen.num_samples()}")
    print(f"Validation samples: {val_gen.num_samples()}")
    print(f"Test samples: {test_gen.num_samples()}")

    # ---------------- Part 2: CNN model ----------------
    model = build_cnn()
    model.summary()

    checkpoint_path = DEFAULT_MODEL_PATH
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        ModelCheckpoint(checkpoint_path, monitor="val_accuracy",
                         save_best_only=True, verbose=1),
    ]

    print("\nStarting training...\n")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=MAX_EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # Reload the best checkpoint explicitly, to be safe.
    model = tf.keras.models.load_model(checkpoint_path)

    # ---------------- Part 3: Evaluation ----------------
    train_loss, train_acc = model.evaluate(train_gen, verbose=0)
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    test_loss, test_acc = model.evaluate(test_gen, verbose=0)

    print("\n===== FINAL RESULTS (actual, not hard-coded) =====")
    print(f"Train Accuracy:      {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Test Accuracy:       {test_acc:.4f}")

    y_true, y_pred = collect_predictions(model, test_gen)

    report = classification_report(y_true, y_pred, target_names=EMOTIONS, digits=4)
    print("\nClassification Report:\n")
    print(report)

    with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
        f.write("FINAL RESULTS\n")
        f.write(f"Train Accuracy:      {train_acc:.4f}\n")
        f.write(f"Validation Accuracy: {val_acc:.4f}\n")
        f.write(f"Test Accuracy:       {test_acc:.4f}\n\n")
        f.write(report)

    plot_history(history)
    plot_confusion_matrix(y_true, y_pred)

    print(f"\nModel saved to: {checkpoint_path}")
    print("Training complete.")


if __name__ == "__main__":
    main()
