"""
Hand Tracker module — Tracks thumb tip + index tip on BOTH hands.
Left hand = 2 points, Right hand = 2 points → 4 points total for the quad.
"""

import os
import numpy as np
import mediapipe as mp

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from smoothing import EMAFilter

MODEL_PATH = os.path.join(os.path.dirname(__file__), "assets", "hand_landmarker.task")

# Landmark indices
THUMB_TIP = 4
INDEX_TIP = 8


class HandResult:
    """Result for a single detected hand — thumb tip + index tip."""

    def __init__(self):
        self.thumb_tip: np.ndarray | None = None   # Smoothed (x, y)
        self.index_tip: np.ndarray | None = None   # Smoothed (x, y)
        self.handedness: str = "Unknown"            # "Left" or "Right"
        self.all_landmarks: list[tuple[int, int]] = []


class HandTracker:
    """
    Tracks both hands. Returns thumb tip + index tip per hand.
    When both hands are detected → 4 points total for the thermal quad.
    """

    def __init__(self):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.4,
            min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0

        # EMA smoothers per hand
        self._smoothers: dict[str, dict[str, EMAFilter]] = {}

    def _get_smoothers(self, hand_label: str) -> dict[str, EMAFilter]:
        if hand_label not in self._smoothers:
            self._smoothers[hand_label] = {
                "thumb": EMAFilter(alpha=0.45),
                "index": EMAFilter(alpha=0.45),
            }
        return self._smoothers[hand_label]

    def process(self, frame_rgb: np.ndarray, frame_w: int, frame_h: int) -> list[HandResult]:
        """Process RGB frame, return list of HandResult (up to 2)."""
        rgb = np.ascontiguousarray(frame_rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_timestamp_ms += 33
        results = self.landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

        hand_results = []
        if not results.hand_landmarks:
            return hand_results

        for idx, hand_landmarks in enumerate(results.hand_landmarks):
            hr = HandResult()

            if results.handedness and idx < len(results.handedness):
                hr.handedness = results.handedness[idx][0].category_name
            else:
                hr.handedness = "Right" if idx == 0 else "Left"

            smoothers = self._get_smoothers(hr.handedness)

            # Thumb tip
            thumb_lm = hand_landmarks[THUMB_TIP]
            raw_thumb = np.array([thumb_lm.x * frame_w, thumb_lm.y * frame_h])
            hr.thumb_tip = smoothers["thumb"].update(raw_thumb)

            # Index tip
            index_lm = hand_landmarks[INDEX_TIP]
            raw_index = np.array([index_lm.x * frame_w, index_lm.y * frame_h])
            hr.index_tip = smoothers["index"].update(raw_index)

            # All landmarks for skeleton drawing
            for lm in hand_landmarks:
                hr.all_landmarks.append((int(lm.x * frame_w), int(lm.y * frame_h)))

            hand_results.append(hr)

        return hand_results

    def release(self):
        self.landmarker.close()
