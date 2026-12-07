# AI-Driven Emotional Analysis for Stress Monitoring in IT Professionals

A beginner-friendly Deep Learning project that uses a webcam, a CNN facial
emotion recognition model, and a simple temporal heuristic to produce an
**estimated stress level** (Low / Medium / High) for demonstration and
educational purposes.

> ⚠️ **This system provides an AI-based estimate and is not a medical
> diagnosis.** It should never be used to make real health, employment, or
> clinical decisions.

---

## 1. Project Objective

To build an end-to-end deep learning pipeline that:
1. Detects a face from a live webcam feed.
2. Classifies the facial expression into one of 7 emotions using a CNN.
3. Tracks emotional patterns over a short time window.
4. Converts that pattern into an estimated stress level.
5. Presents everything through a simple, clean Streamlit dashboard.

## 2. Problem Statement

IT professionals often work long hours under deadline pressure, and are
frequently unaware of building stress until it becomes a larger issue.
This project explores whether a webcam-based facial emotion recognition
system can give a **rough, non-clinical, self-awareness signal** — not a
diagnosis — about sustained negative emotional patterns during work
sessions.

## 3. Dataset

**FER-2013** (Facial Expression Recognition 2013), provided as a CSV file.
This project supports **both** common release formats:

| Column  | Description                                               |
|---------|-------------------------------------------------------------|
| emotion | Integer label 0–6 (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) |
| pixels  | 48×48 grayscale image, flattened into a space-separated string of pixel values |
| Usage   | *(only in the combined release)* `Training`, `PublicTest`, or `PrivateTest` |

- **Combined release** (`emotion, pixels, Usage`): the official train/val/test
  split is used directly.
- **Kaggle-competition release** (`emotion, pixels` only, e.g. `train.csv`):
  there is no official split, so the project creates its own (see §8 below).
  This is the format verified against a real sample during development —
  28,709 rows, all 7 classes present, correctly imbalanced (Disgust is the
  minority class, matching the well-known FER-2013 distribution).

The full dataset is **not included** in this repository (large file,
separate license — and here, kept off this chat by request). Download it
from Kaggle ("Challenges in Representation Learning: Facial Expression
Recognition Challenge") and place it at:

```
data/fer2013.csv
```

A small **bundled real sample** — `data/sample_fer2013_for_testing.csv`
(70 rows, 10 per class, taken directly from a real FER-2013 file) — ships
with this project so you can smoke-test your local setup in seconds before
running the full multi-hour training job. See §10.

## 4. Technologies Used

- **Python** — core language
- **TensorFlow / Keras** — CNN model definition, training, inference
- **OpenCV** — webcam access, Haar Cascade face detection, image processing
- **NumPy / Pandas** — data loading and array processing
- **Scikit-learn** — evaluation metrics (precision, recall, F1, confusion matrix)
- **Matplotlib** — training curves and confusion matrix visualization
- **Streamlit** — interactive web dashboard

## 5. System Architecture

```
Camera
  ↓
Face Detection (Haar Cascade)
  ↓
Face Preprocessing (crop → grayscale → 48x48 → normalize)
  ↓
CNN Deep Learning Model
  ↓
Emotion Prediction + Confidence Score
  ↓
Temporal Emotion Analysis (rolling window)
  ↓
Estimated Stress Level (Low / Medium / High)
  ↓
Streamlit Dashboard
```

## 6. Methodology

1. **Preprocessing (memory-efficient, streaming)** — `src/utils.py`'s
   `prepare_splits_streaming()` reads `data/fer2013.csv` in small chunks
   (default 2,000 rows at a time) — the full file is **never** loaded
   into RAM at once. It auto-detects the CSV format (§3) and writes
   three smaller files: `data/train_split.csv`, `data/val_split.csv`,
   `data/test_split.csv`. If a `Usage` column exists, it's used directly;
   otherwise each row is randomly assigned to a split (85% train / no —
   see exact fractions in §8) using a seeded random split, which keeps
   per-class ratios close to the overall ratios at real dataset sizes.
   `src/data_generator.py`'s `FER2013Sequence` then reads each split
   file in on-demand batches during training (indexing byte offsets
   once, then seeking directly to each batch's rows) — pixel strings
   are parsed into normalized 48×48 arrays only for the batch currently
   being trained on, so RAM usage stays flat regardless of dataset size.
2. **Model Training** — A CNN is trained with the Adam optimizer,
   categorical cross-entropy loss, `EarlyStopping` (to avoid overfitting)
   and `ModelCheckpoint` (to always keep the best-performing weights on
   validation accuracy).
3. **Evaluation** — Accuracy, precision, recall, F1-score, a full
   classification report, and a confusion matrix are computed directly
   from `model.evaluate()` / `model.predict()` on the held-out test set.
   No numbers are hard-coded.
4. **Real-Time Inference** — OpenCV's Haar Cascade detects the face in
   each webcam frame; the cropped face is resized/normalized and passed
   to the trained CNN for prediction.
5. **Stress Estimation** — A rolling window of the last *N* predictions
   (with their confidence scores) is converted into a single stress score
   using fixed emotion weights (see below).
6. **Dashboard** — Streamlit ties everything together into 6 sections.

## 7. CNN Architecture

```
Input (48x48x1)
 → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
 → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
 → Conv2D(128) → MaxPool
 → Flatten
 → Dense(256) → Dropout(0.5)
 → Dense(7, softmax)
```

- Optimizer: Adam (lr = 0.001)
- Loss: categorical cross-entropy
- Metric: accuracy
- Regularization: BatchNormalization + Dropout to reduce overfitting
- Training safeguards: EarlyStopping (patience=6, restores best weights)
  and ModelCheckpoint (saves only the best validation-accuracy epoch)

This is intentionally a **simple** CNN (not a pretrained/transfer-learning
model, not a transformer) so it is easy to explain end-to-end in a viva.

## 8. How Stress Estimation Works

**A single detected emotion never determines the stress level.** Instead:

1. Every prediction (emotion + confidence) is added to a rolling history
   of the last `window_size` frames (default 30).
2. Each emotion has a fixed weight:
   - Angry: +1.0, Fear: +1.0 (strong stress indicators)
   - Sad: +0.8, Disgust: +0.6
   - Surprise: +0.3 (ambiguous, mild weight)
   - Neutral: 0.0
   - Happy: −1.0 (reduces the score)
3. Each prediction's contribution is scaled by its confidence, so an
   uncertain guess counts less than a confident one.
4. The average weighted contribution (range roughly −1 to +1) is rescaled
   to a 0–100 **stress score**.
5. The score is bucketed into:
   - **LOW**: score < 35
   - **MEDIUM**: 35 ≤ score < 65
   - **HIGH**: score ≥ 65

This is a transparent, explainable heuristic built for a demo/research
project — **not** a clinically validated stress measurement.

## 8b. Memory-Efficient Data Loading (for the full-size CSV)

`train_emotion.py` never calls `pandas.read_csv()` on the whole dataset
at once. Instead:

1. `prepare_splits_streaming()` streams through `data/fer2013.csv` in
   chunks, writing `train_split.csv` / `val_split.csv` / `test_split.csv`
   (default split: ~70% train / 15% val / 15% test when there's no
   `Usage` column). This step is skipped automatically on future runs if
   those three files already exist (pass `force=True` in code to redo it
   — e.g. after replacing the dataset file).
2. `FER2013Sequence` (a Keras `Sequence`) indexes the **byte offset** of
   every row in a split file with one fast pass (storing only small
   integers — a few MB even for millions of rows), then reads and
   decodes only the current batch's rows from disk on each training
   step, via `file.seek()` + `file.readline()`.

This means training RAM usage depends on `batch_size`, not on the size
of `fer2013.csv` — the same code handles a 50 MB sample or a multi-GB
file.

## 9. Installation

```bash
# 1. Clone / copy the project, then move into it
cd AI_Emotion_Stress_Monitoring

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset
#    Download fer2013.csv (see Dataset section above) and place it at:
#    data/fer2013.csv
```

## 10. How to Train

**Optional but recommended — quick smoke test first (a few seconds):**

```bash
# Temporarily point at the bundled 70-row real sample to confirm your
# environment (TensorFlow, OpenCV, etc.) and the code path both work,
# before committing to the full training run:
cp data/sample_fer2013_for_testing.csv /tmp/fer2013_smoke_test.csv
python -c "
import sys; sys.path.insert(0, 'src')
from utils import prepare_splits_streaming
from data_generator import FER2013Sequence
t, v, te = prepare_splits_streaming('/tmp/fer2013_smoke_test.csv', output_dir='/tmp/smoke_out', force=True)
gen = FER2013Sequence(t, batch_size=8)
X, y = gen[0]
print('OK - batch shapes:', X.shape, y.shape)
"
```

If that prints `OK - batch shapes: (8, 48, 48, 1) (8, 7)`, your
environment and code path are both working correctly.

**Full training:**

```bash
python src/train_emotion.py
```

This will:
- Stream through `data/fer2013.csv` in chunks and write
  `data/train_split.csv` / `val_split.csv` / `test_split.csv` (auto-skips
  this step if those files already exist)
- Print dataset info and class distribution per split
- Build and train the CNN (with EarlyStopping/ModelCheckpoint), reading
  batches directly from the split files on disk
- Print train/validation/test accuracy and a full classification report
- Save `results/accuracy.png`, `results/loss.png`,
  `results/confusion_matrix.png`, `results/classification_report.txt`
- Save the trained model to `models/emotion_cnn.keras`

If you replace `data/fer2013.csv` with a different file later, delete
the old `data/train_split.csv`, `val_split.csv`, `test_split.csv` first
(or pass `force=True` to `prepare_splits_streaming()` in the script) so
they get regenerated from the new file.

## 11. How to Test the Webcam Pipeline (optional, standalone)

```bash
python src/realtime_monitor.py
```

Opens a live OpenCV window showing face detection, predicted emotion,
confidence, and estimated stress level. Press `q` to quit.

## 12. How to Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

Dashboard sections:
1. **Dashboard** — live snapshot of current emotion, confidence, stress
   level/score, and recent history/trend.
2. **Live Camera** — Start/Stop buttons to run the webcam pipeline live.
3. **Emotion Detection** — last detected emotion + recent detection table
   and frequency chart.
4. **Stress Monitoring** — current stress level/score and the contents of
   the rolling prediction window.
5. **Emotion/Stress History** — full session log, trend chart, emotion
   distribution, CSV export, and a "Clear History" option.
6. **Model Information** — model summary, parameter count, and saved
   training result plots/reports.

## 13. Expected Output

- Training: printed accuracy/loss per epoch, a final printed classification
  report, and 3 saved plots + 1 saved text report in `results/`.
- Webcam/Dashboard: a live video feed with a bounding box around the
  detected face, the predicted emotion label with confidence percentage,
  and an "Estimated Stress Level: LOW/MEDIUM/HIGH" label with score.

Actual accuracy numbers depend entirely on your training run (hardware,
epochs completed before early stopping, etc.) and are **not** pre-filled
in this repository — run `train_emotion.py` to generate real results.

## 14. Limitations

- Facial expression ≠ internal emotional/physiological state. This is a
  visual, surface-level estimate only.
- Haar Cascade face detection is simple and can miss faces in poor
  lighting, extreme angles, or partial occlusion (glasses, masks, etc.).
- FER-2013 is a somewhat noisy, older benchmark dataset; real-world
  accuracy will typically be lower than controlled benchmark accuracy.
- The stress-score weights and thresholds are simple, hand-chosen
  heuristics for demonstration — they are not clinically calibrated.
- Single-face-camera pipeline; not designed for multiple simultaneous
  users or crowd scenarios.
- No temporal/video-based model (e.g. LSTM/3D-CNN) — each frame is
  classified independently, with temporal smoothing only at the
  stress-estimation stage.

## 15. Future Enhancements

- Replace Haar Cascade with a more robust face detector (e.g. a DNN-based
  detector) for better accuracy in varied lighting.
- Add a lightweight temporal model (e.g. LSTM over CNN embeddings) instead
  of a hand-weighted heuristic for stress scoring.
- Calibrate/validate the stress heuristic against a real self-reported
  stress survey (e.g. PSS - Perceived Stress Scale) for a research-grade
  version.
- Add per-user session history stored in a database instead of in-memory
  Streamlit session state.
- Add model explainability (e.g. Grad-CAM) to visualize which facial
  regions drove a prediction.
- Package as a desktop app or browser extension for easier daily use in
  a work environment (with clear consent and privacy safeguards).

## 16. Project Folder Structure

```
AI_Emotion_Stress_Monitoring/
│
├── data/
│   ├── fer2013.csv                        (you provide this - the full dataset)
│   ├── sample_fer2013_for_testing.csv     (bundled - 70 real rows, for smoke-testing)
│   ├── train_split.csv                    (created by prepare_splits_streaming)
│   ├── val_split.csv                      (created by prepare_splits_streaming)
│   └── test_split.csv                     (created by prepare_splits_streaming)
│
├── models/
│   └── emotion_cnn.keras      (created by train_emotion.py)
│
├── results/
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── src/
│   ├── __init__.py
│   ├── train_emotion.py
│   ├── realtime_monitor.py
│   ├── stress_estimator.py
│   ├── data_generator.py      (memory-efficient batch reader, see §8b)
│   └── utils.py
│
├── app.py
├── requirements.txt
└── README.md
```

## 17. Testing Status / What Still Needs Your Verification

This section is accurate as of the last update — it lists exactly what
has (and hasn't) actually been run, not just written.

**Actually tested, using a real 70–280 row sample pulled from your real
`train.csv`** (this sandbox has no TensorFlow, no GPU, and no network
access, so full training and TensorFlow-dependent code couldn't run
here — but everything below was executed, not just reviewed):
- `detect_csv_format()` correctly identifies your file's actual format
  (`emotion, pixels` only, no `Usage` column — confirmed on your real
  28,709-row `train.csv`, all 7 classes present, realistic class
  imbalance with Disgust as the minority class).
- `prepare_splits_streaming()` run against real sample data: correctly
  splits by chunks, correctly branches for both the `Usage`-column and
  no-`Usage`-column formats, produces the right total row count with no
  data loss/duplication, correctly skips re-splitting when the split
  files already exist.
- `FER2013Sequence` (the memory-efficient batch generator) tested
  against real split files: correct batch shapes `(batch_size, 48, 48, 1)`
  / `(batch_size, 7)`, pixel values correctly normalized to `[0, 1]`,
  one-hot labels correctly sum to 1, every sample is seen exactly once
  per epoch, the final partial batch is sized correctly, shuffling
  actually changes row order between epochs, and — the strictest
  check — the first unshuffled batch's pixels/label were compared
  byte-for-byte against the raw CSV row and matched exactly.
- The Haar Cascade face detector loads correctly with the OpenCV version
  available here.
- All project files (`utils.py`, `train_emotion.py`, `data_generator.py`,
  `realtime_monitor.py`, `app.py`, `stress_estimator.py`) compile with no
  syntax errors.

**Not tested — genuinely requires your machine, and I won't claim
otherwise:**
- **Actual CNN training and its accuracy/precision/recall/F1 numbers** —
  needs TensorFlow (not installed here, no network to install it) and
  your full `data/fer2013.csv`. Run `python src/train_emotion.py` and
  send me the printed results if anything looks off.
- **Webcam capture** — no camera device exists in this sandbox. Run
  `python src/realtime_monitor.py` and the "Live Camera" dashboard page
  on your own machine.
- **The Streamlit dashboard interactively** — Streamlit isn't installed
  in this sandbox. Run `streamlit run app.py` and click through it
  yourself; the code was reviewed and the parts of it that don't need
  TensorFlow/a browser were checked, but the running app itself has not
  been.

No accuracy numbers, training curves, or webcam results anywhere in this
repository are fabricated or pre-filled — every number you'll see once
you run training comes from `model.evaluate()` / `model.predict()` on
your actual data.
