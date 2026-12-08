"""
realtime_monitor.py
--------------------
Part 4 (real-time camera) + Part 5 (stress estimation) of the pipeline,
runnable as a standalone OpenCV window (no Streamlit needed).

Run from the project root:
    python src/realtime_monitor.py

Controls:
    q - quit

Pipeline per frame:
    Camera -> Haar Cascade face detection -> crop -> 48x48 grayscale
    -> normalize -> CNN prediction -> confidence -> update rolling
    stress history -> draw everything on the frame.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (  # noqa: E402
    EMOTIONS, DEFAULT_MODEL_PATH, STRESS_COLORS,
    load_face_detector, preprocess_face,
)
from stress_estimator import StressEstimator  # noqa: E402

import cv2
import numpy as np
import tensorflow as tf


def load_model_or_exit(model_path=DEFAULT_MODEL_PATH):
    if not os.path.exists(model_path):
        print(
            f"ERROR: No trained model found at '{model_path}'.\n"
            "Please run 'python src/train_emotion.py' first to train and save the model."
        )
        sys.exit(1)
    print(f"Loading model from {model_path} ...")
    return tf.keras.models.load_model(model_path)


def run(camera_index=0, window_size=30, confidence_threshold=0.35):
    model = load_model_or_exit()
    face_detector = load_face_detector()
    estimator = StressEstimator(window_size=window_size)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(
            f"ERROR: Could not open webcam (index {camera_index}).\n"
            "Check that a camera is connected and not in use by another application."
        )
        sys.exit(1)

    print("Webcam started. Press 'q' in the video window to quit.")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from webcam. Stopping.")
            break

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray_full, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            face_crop = frame[y:y + h, x:x + w]
            face_input = preprocess_face(face_crop)

            preds = model.predict(face_input, verbose=0)[0]
            class_idx = int(np.argmax(preds))
            confidence = float(preds[class_idx])
            emotion = EMOTIONS[class_idx]

            if confidence >= confidence_threshold:
                estimator.update(emotion, confidence)

            level, score = estimator.get_level()
            color = STRESS_COLORS.get(level, (255, 255, 255))

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"{emotion} ({confidence * 100:.1f}%)"
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Stress: {level} ({score:.0f}/100)",
                        (x, y + h + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # FPS counter (helps show real-time performance in the viva)
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(
            frame, "AI-based estimate only - not a medical diagnosis",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
        )

        cv2.imshow("Emotion & Stress Monitoring - press q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
