"""
app.py
------
Streamlit dashboard for the "AI-Driven Emotional Analysis for Stress
Monitoring in IT Professionals" project.

Run from the project root:
    streamlit run app.py

Sections (sidebar navigation):
    1. Dashboard
    2. Live Camera
    3. Emotion Detection
    4. Stress Monitoring
    5. Emotion/Stress History
    6. Model Information

IMPORTANT: This app produces an AI-based ESTIMATE only.
It is NOT a medical diagnosis of stress or any mental health condition.
"""

import os
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.utils import (
    EMOTIONS, DEFAULT_MODEL_PATH, load_face_detector, preprocess_face,
)
from src.stress_estimator import StressEstimator

import tensorflow as tf


# ---------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="AI Emotional Analysis for Stress Monitoring",
    page_icon="🧠",
    layout="wide",
)


# ---------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------
@st.cache_resource
def get_model():
    if not os.path.exists(DEFAULT_MODEL_PATH):
        return None
    return tf.keras.models.load_model(DEFAULT_MODEL_PATH)


@st.cache_resource
def get_face_detector():
    return load_face_detector()


# ---------------------------------------------------------------------
# Session state initialization (persists across Streamlit reruns)
# ---------------------------------------------------------------------
if "estimator" not in st.session_state:
    st.session_state.estimator = StressEstimator(window_size=30)

if "log" not in st.session_state:
    # Full history log for the History page (timestamp, emotion, confidence, stress_score)
    st.session_state.log = []

if "running" not in st.session_state:
    st.session_state.running = False

if "last_emotion" not in st.session_state:
    st.session_state.last_emotion = "N/A"

if "last_confidence" not in st.session_state:
    st.session_state.last_confidence = 0.0


# ---------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------
st.sidebar.title("🧠 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Live Camera", "Emotion Detection",
     "Stress Monitoring", "Emotion/Stress History", "Model Information"],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "⚠️ This system provides an AI-based estimate and is **not** a "
    "medical diagnosis."
)


# ---------------------------------------------------------------------
# Shared helper: one frame of the detection pipeline
# ---------------------------------------------------------------------
def process_frame(frame, model, face_detector):
    """
    Runs face detection + emotion prediction + stress update on a single
    BGR frame. Returns the annotated frame.
    """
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

        st.session_state.estimator.update(emotion, confidence)
        st.session_state.last_emotion = emotion
        st.session_state.last_confidence = confidence

        level, score = st.session_state.estimator.get_level()
        st.session_state.log.append({
            "time": time.strftime("%H:%M:%S"),
            "emotion": emotion,
            "confidence": round(confidence * 100, 1),
            "stress_level": level,
            "stress_score": round(score, 1),
        })
        # Keep the log from growing forever during a long session
        if len(st.session_state.log) > 500:
            st.session_state.log = st.session_state.log[-500:]

        color = (0, 200, 0) if level == "LOW" else (0, 165, 255) if level == "MEDIUM" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{emotion} ({confidence*100:.1f}%)", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Stress: {level}", (x, y + h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return frame


# =======================================================================
# PAGE: Dashboard
# =======================================================================
if page == "Dashboard":
    st.title("AI-Driven Emotional Analysis for Stress Monitoring")
    st.caption("Estimated stress monitoring for IT professionals using facial emotion recognition")

    model = get_model()
    if model is None:
        st.error(
            f"No trained model found at `{DEFAULT_MODEL_PATH}`. "
            "Run `python src/train_emotion.py` first."
        )
    else:
        col1, col2, col3, col4 = st.columns(4)
        level, score = st.session_state.estimator.get_level()
        col1.metric("Detected Emotion", st.session_state.last_emotion)
        col2.metric("Confidence", f"{st.session_state.last_confidence*100:.1f}%")
        col3.metric("Estimated Stress Level", level)
        col4.metric("Stress Score", f"{score:.0f} / 100")

        st.markdown("---")
        st.subheader("Recent Emotion History")
        if st.session_state.log:
            df = pd.DataFrame(st.session_state.log[-20:])
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.subheader("Stress Score Trend")
            st.line_chart(pd.DataFrame(st.session_state.log)["stress_score"])
        else:
            st.info("No data yet. Go to **Live Camera** and click Start Monitoring.")

    st.info("**This system provides an AI-based estimate and is not a medical diagnosis.**")


# =======================================================================
# PAGE: Live Camera
# =======================================================================
elif page == "Live Camera":
    st.title("📷 Live Camera")
    st.write("Start your webcam to run real-time face and emotion detection.")

    model = get_model()
    face_detector = get_face_detector()

    if model is None:
        st.error(
            f"No trained model found at `{DEFAULT_MODEL_PATH}`. "
            "Run `python src/train_emotion.py` first."
        )
    else:
        col_a, col_b = st.columns(2)
        start = col_a.button("▶ Start Monitoring")
        stop = col_b.button("⏹ Stop Monitoring")

        if start:
            st.session_state.running = True
        if stop:
            st.session_state.running = False

        frame_placeholder = st.empty()
        status_placeholder = st.empty()

        if st.session_state.running:
            status_placeholder.success("Monitoring running... click 'Stop Monitoring' to end.")
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                st.error("Could not access the webcam. Check camera permissions/connection.")
                st.session_state.running = False
            else:
                # Runs while the checkbox-equivalent 'running' flag stays True.
                # Streamlit interrupts and reruns the script when a new
                # widget interaction (like clicking Stop) is received.
                while st.session_state.running:
                    ret, frame = camera.read()
                    if not ret:
                        st.warning("Failed to read from webcam.")
                        break
                    frame = process_frame(frame, model, face_detector)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, channels="RGB")
                    time.sleep(0.03)
                camera.release()
        else:
            status_placeholder.info("Monitoring stopped. Click 'Start Monitoring' to begin.")

    st.caption("Note: this is an AI-based estimate and is not a medical diagnosis.")


# =======================================================================
# PAGE: Emotion Detection
# =======================================================================
elif page == "Emotion Detection":
    st.title("😀 Emotion Detection")
    st.write(
        "This page shows the currently detected emotion and the raw "
        "probability the CNN assigned to each of the 7 emotion classes "
        "for the most recent face detected on the Live Camera page."
    )

    model = get_model()
    if model is None:
        st.error(f"No trained model found at `{DEFAULT_MODEL_PATH}`.")
    else:
        st.metric("Last Detected Emotion", st.session_state.last_emotion)
        st.metric("Confidence", f"{st.session_state.last_confidence*100:.1f}%")

        st.write("Supported emotions:")
        st.write(", ".join(EMOTIONS))

        if st.session_state.log:
            last_entries = pd.DataFrame(st.session_state.log[-50:])
            st.subheader("Recent Detections")
            st.dataframe(last_entries, use_container_width=True, hide_index=True)

            st.subheader("Emotion Frequency (recent history)")
            st.bar_chart(last_entries["emotion"].value_counts())
        else:
            st.info("No detections yet. Start monitoring from the Live Camera page.")


# =======================================================================
# PAGE: Stress Monitoring
# =======================================================================
elif page == "Stress Monitoring":
    st.title("📈 Stress Monitoring")
    st.write(
        "The stress score is calculated from a **rolling window of recent "
        "emotion predictions** (not a single frame). Emotions such as "
        "Angry/Fear/Sad push the score up; Happy/Neutral pull it down."
    )

    level, score = st.session_state.estimator.get_level()
    col1, col2 = st.columns(2)
    col1.metric("Estimated Stress Level", level)
    col2.metric("Stress Score", f"{score:.0f} / 100")

    if level == "LOW":
        st.success("Estimated Stress Level: LOW")
    elif level == "MEDIUM":
        st.warning("Estimated Stress Level: MEDIUM")
    else:
        st.error("Estimated Stress Level: HIGH")

    recent = st.session_state.estimator.get_recent_history()
    if recent:
        st.subheader("Predictions in current rolling window")
        recent_df = pd.DataFrame(recent, columns=["emotion", "confidence"])
        recent_df["confidence"] = (recent_df["confidence"] * 100).round(1)
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    else:
        st.info("No data in the rolling window yet.")

    st.warning("**This system provides an AI-based estimate and is not a medical diagnosis.**")


# =======================================================================
# PAGE: Emotion/Stress History
# =======================================================================
elif page == "Emotion/Stress History":
    st.title("🗂 Emotion / Stress History")

    if st.session_state.log:
        df = pd.DataFrame(st.session_state.log)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.subheader("Stress Score Over Time")
        st.line_chart(df["stress_score"])

        st.subheader("Emotion Distribution")
        st.bar_chart(df["emotion"].value_counts())

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download history as CSV", csv, "emotion_stress_history.csv", "text/csv")

        if st.button("Clear History"):
            st.session_state.log = []
            st.session_state.estimator.reset()
            st.rerun()
    else:
        st.info("No history yet. Start monitoring from the Live Camera page.")


# =======================================================================
# PAGE: Model Information
# =======================================================================
elif page == "Model Information":
    st.title("ℹ️ Model Information")

    model = get_model()
    if model is None:
        st.error(f"No trained model found at `{DEFAULT_MODEL_PATH}`.")
    else:
        st.write(f"**Model file:** `{DEFAULT_MODEL_PATH}`")
        st.write(f"**Number of layers:** {len(model.layers)}")
        st.write(f"**Total parameters:** {model.count_params():,}")
        st.write(f"**Output classes ({len(EMOTIONS)}):** {', '.join(EMOTIONS)}")

        summary_lines = []
        model.summary(print_fn=lambda line: summary_lines.append(line))
        st.text("\n".join(summary_lines))

        st.markdown("---")
        st.subheader("Training Results")
        results_files = {
            "Accuracy Curve": "results/accuracy.png",
            "Loss Curve": "results/loss.png",
            "Confusion Matrix": "results/confusion_matrix.png",
        }
        for label, path in results_files.items():
            if os.path.exists(path):
                st.write(f"**{label}**")
                st.image(path)
            else:
                st.caption(f"{label} not found yet — run training to generate it.")

        report_path = "results/classification_report.txt"
        if os.path.exists(report_path):
            st.subheader("Classification Report")
            with open(report_path) as f:
                st.text(f.read())
