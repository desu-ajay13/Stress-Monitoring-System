"""
stress_estimator.py
--------------------
Implements a simple TEMPORAL stress estimation mechanism.

IMPORTANT: A single emotion prediction (e.g. one "Sad" frame) does NOT mean
a person is stressed. This module keeps a rolling history of recent
emotion predictions and their confidence scores, and converts that
short-term pattern into a demo/research "stress score" and a simple
LOW / MEDIUM / HIGH label.

This is NOT a medical or psychological diagnostic tool. It is a
simplified heuristic built for an educational project.
"""

import os
import sys
from collections import deque

# Make sure this works whether the file is run directly (python src/x.py)
# or imported as part of a package (from src.stress_estimator import ...)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import STRESS_WEIGHTS  # noqa: E402


class StressEstimator:
    def __init__(self, window_size=30):
        """
        window_size: number of recent predictions to keep in the rolling
                     history (e.g. 30 frames ~ a few seconds of webcam feed).
        """
        self.window_size = window_size
        self.history = deque(maxlen=window_size)  # list of (emotion, confidence)

    def update(self, emotion, confidence):
        """Add the latest prediction to the rolling history."""
        self.history.append((emotion, confidence))

    def get_score(self):
        """
        Computes a stress score in the range [0, 100] based on the
        weighted, confidence-scaled emotions currently in the history.

        Method:
        1. Each emotion has a fixed weight in STRESS_WEIGHTS (e.g. Angry/Fear
           push the score up, Happy pulls it down, Neutral is ~0).
        2. Each prediction's contribution is scaled by its confidence,
           so a low-confidence guess counts for less than a high-confidence one.
        3. The average contribution is rescaled from [-1, 1] to [0, 100].
        """
        if len(self.history) == 0:
            return 0.0

        total = 0.0
        for emotion, confidence in self.history:
            weight = STRESS_WEIGHTS.get(emotion, 0.0)
            total += weight * confidence

        avg = total / len(self.history)          # roughly in [-1, 1]
        score = (avg + 1.0) / 2.0 * 100.0         # rescale to [0, 100]
        return max(0.0, min(100.0, score))

    def get_level(self):
        """
        Converts the numeric score into a simple LOW / MEDIUM / HIGH label.
        Thresholds are intentionally simple and clearly documented so they
        are easy to explain in a viva.
        """
        score = self.get_score()
        if score < 35:
            return "LOW", score
        elif score < 65:
            return "MEDIUM", score
        else:
            return "HIGH", score

    def get_recent_history(self):
        """Returns the rolling history as a list, most recent last."""
        return list(self.history)

    def reset(self):
        self.history.clear()
