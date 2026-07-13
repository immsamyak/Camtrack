"""
Thermal Quad Effect — Instagram/TikTok Style

Both hands tracked:
  - Left hand → thumb tip + index tip = 2 points
  - Right hand → thumb tip + index tip = 2 points
  - Total = 4 points forming a quadrilateral
  - Thermal heatmap effect shown ONLY inside the quad

Controls:
    Q — Quit
    R — Toggle recording (MP4)
    T — Toggle colormap (INFERNO / JET)
"""

import sys
import time
import cv2
import numpy as np

from hand_tracker import HandTracker
from filters import FilterManager
from video_recorder import VideoRecorder

# ─── Constants ──────────────────────────────────────────────────
PORTRAIT_WIDTH = 1080
PORTRAIT_HEIGHT = 1920
TARGET_FPS = 60
CAMERA_INDEX = 0


def open_camera(index: int = CAMERA_INDEX) -> cv2.VideoCapture:
    """Try multiple backends to open the camera."""
    backends = [
        (cv2.CAP_AVFOUNDATION, "AVFoundation"),
        (cv2.CAP_ANY, "Auto"),
    ]
    for backend_id, name in backends:
        cap = cv2.VideoCapture(index, backend_id)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"[CAM] Opened with {name}")
                return cap
            cap.release()
    cap = cv2.VideoCapture(index)
    return cap



def order_quad_points(pts: list[np.ndarray]) -> np.ndarray:
    """
    Order 4 points into a proper quadrilateral:
    Top-left, Top-right, Bottom-right, Bottom-left.

    This ensures the quad doesn't self-intersect (no bowtie shape).
    """
    pts_arr = np.array(pts, dtype=np.float32)

    # Sort by Y (top to bottom)
    sorted_by_y = pts_arr[np.argsort(pts_arr[:, 1])]

    # Top 2 points: sort by X (left to right)
    top = sorted_by_y[:2]
    top = top[np.argsort(top[:, 0])]

    # Bottom 2 points: sort by X (left to right)
    bottom = sorted_by_y[2:]
    bottom = bottom[np.argsort(bottom[:, 0])]

    # TL, TR, BR, BL
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


def apply_filter_in_quad(
    frame: np.ndarray,
    quad: np.ndarray,
    filter_mgr: FilterManager,
) -> np.ndarray:
    """
    Apply active effect ONLY inside the 4-point quad.
    Normal camera feed stays outside.
    """
    h, w = frame.shape[:2]

    # Generate filtered version of full frame
    filtered_frame = filter_mgr.process(frame.copy())

    # Create mask from quad
    mask = np.zeros((h, w), dtype=np.uint8)
    pts_int = quad.astype(np.int32).reshape((-1, 1, 2))
    cv2.fillConvexPoly(mask, pts_int, 255)

    # Feather edges for smooth blend
    mask_blur = cv2.GaussianBlur(mask, (51, 51), 0)
    alpha = mask_blur.astype(np.float32) / 255.0
    alpha_3 = alpha[:, :, np.newaxis]

    # Blend: filtered inside, normal outside
    result = (alpha_3 * filtered_frame.astype(np.float32) +
              (1.0 - alpha_3) * frame.astype(np.float32))
    return result.astype(np.uint8)





def main():
    print("=" * 60)
    print("  Thermal Quad — Instagram Style")
    print("  Left hand (2 pts) + Right hand (2 pts) = 4-point quad")
    print("  Thermal effect appears INSIDE the quad!")
    print("  Controls: Q=Quit  R=Record  T=Colormap")
    print("=" * 60)

    cap = open_camera(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    tracker = HandTracker()
    filter_mgr = FilterManager()
    recorder = VideoRecorder()

    frame_times = []
    fps_display = 0.0

    win = "Thermal Quad Effect"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    warmup = 30
    frame_count = 0
    
    # Auto-cycle timer
    filter_switch_time = 5.0
    last_switch_t = time.perf_counter()

    print("[INFO] Show BOTH hands with thumb + index visible!")

    try:
        while True:
            t0 = time.perf_counter()

            ret, raw = cap.read()
            if not ret:
                continue

            raw = cv2.flip(raw, 1)
            frame = raw  # No more portrait crop!

            # Hand tracking
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = tracker.process(rgb, w, h)

            # Collect 4 points: 2 from each hand
            quad_active = False
            all_points = []  # Will hold exactly 4 points if both hands detected

            left_hand = None
            right_hand = None

            for hand in hands:
                # MediaPipe mirrors: "Left" in image = user's right hand
                if hand.handedness == "Left":
                    left_hand = hand
                elif hand.handedness == "Right":
                    right_hand = hand

            # Auto-cycle filters
            current_t = time.perf_counter()
            if current_t - last_switch_t > filter_switch_time:
                filter_mgr.set_filter(filter_mgr.current_filter_index + 1)
                last_switch_t = current_t
                print(f"[EFFECT] Switched to: {filter_mgr.get_filter_name()}")

            # If both hands detected, build the 4-point quad
            if left_hand is not None and right_hand is not None:
                all_points = [
                    left_hand.thumb_tip,    # Point 1
                    left_hand.index_tip,    # Point 2
                    right_hand.thumb_tip,   # Point 3
                    right_hand.index_tip,   # Point 4
                ]

                # Make sure all points are valid
                if all(p is not None for p in all_points):
                    # Order into proper quad (no bowtie)
                    quad = order_quad_points(all_points)
                    quad_active = True

                    # Apply active filter ONLY inside the quad
                    frame = apply_filter_in_quad(frame, quad, filter_mgr)

            # Recording
            recorder.write_frame(frame)

            # Display
            cv2.imshow(win, frame)

            # Keyboard
            frame_count += 1
            key = cv2.waitKey(1) & 0xFF
            if frame_count > warmup:
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    rec = recorder.toggle()
                    print(f"[REC] {'Started' if rec else 'Stopped'}")
                elif key == ord('t'):
                    filter_mgr.set_filter(filter_mgr.current_filter_index + 1)
                    last_switch_t = current_t  # reset auto timer
                    print(f"[EFFECT] Toggled to: {filter_mgr.get_filter_name()}")

            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break

            # FPS
            dt = time.perf_counter() - t0
            frame_times.append(dt)
            if len(frame_times) > 30:
                frame_times.pop(0)
            fps_display = 1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
    finally:
        recorder.release()
        tracker.release()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Done!")


if __name__ == "__main__":
    main()
