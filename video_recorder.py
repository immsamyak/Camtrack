"""
Video Recorder module — MP4 export using cv2.VideoWriter.
Supports toggling recording on/off with an on-screen indicator.
"""

import os
# pyrefly: ignore [missing-import]
import cv2
import numpy as np
from datetime import datetime

from config import OUTPUT_DIR, OUTPUT_CODEC, OUTPUT_FPS, PORTRAIT_WIDTH, PORTRAIT_HEIGHT


class VideoRecorder:
    """
    Records frames to an MP4 file.
    Toggle recording with start/stop, auto-generates timestamped filenames.
    """

    def __init__(
        self,
        output_dir: str = OUTPUT_DIR,
        fps: int = OUTPUT_FPS,
        width: int = PORTRAIT_WIDTH,
        height: int = PORTRAIT_HEIGHT,
    ):
        self.output_dir = output_dir
        self.fps = fps
        self.width = width
        self.height = height
        self.writer: cv2.VideoWriter | None = None
        self.is_recording = False
        self.filepath: str | None = None
        self.frame_count = 0

        os.makedirs(output_dir, exist_ok=True)

    def _create_writer(self) -> cv2.VideoWriter:
        """Create a new VideoWriter with timestamped filename."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"reel_{timestamp}.mp4"
        self.filepath = os.path.join(self.output_dir, filename)

        # Try H.264 codecs in order of preference
        codecs = ['avc1', 'h264', 'H264', 'mp4v']
        writer = None

        for codec in codecs:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                writer = cv2.VideoWriter(
                    self.filepath, fourcc, self.fps, (self.width, self.height)
                )
                if writer.isOpened():
                    break
                writer.release()
                writer = None
            except Exception:
                continue

        if writer is None or not writer.isOpened():
            # Last resort fallback
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(
                self.filepath, fourcc, self.fps, (self.width, self.height)
            )

        return writer

    def toggle(self) -> bool:
        """
        Toggle recording on/off.
        
        Returns:
            True if now recording, False if stopped.
        """
        if self.is_recording:
            self.stop()
            return False
        else:
            self.start()
            return True

    def start(self):
        """Start recording."""
        if self.is_recording:
            return
        self.writer = self._create_writer()
        self.is_recording = True
        self.frame_count = 0
        print(f"[REC] Recording started → {self.filepath}")

    def stop(self):
        """Stop recording and finalize the file."""
        if not self.is_recording:
            return
        self.is_recording = False
        if self.writer:
            self.writer.release()
            self.writer = None
        print(f"[REC] Recording stopped — {self.frame_count} frames → {self.filepath}")

    def write_frame(self, frame: np.ndarray):
        """Write a frame if currently recording."""
        if not self.is_recording or self.writer is None:
            return

        # Ensure correct dimensions
        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            frame = cv2.resize(frame, (self.width, self.height))

        self.writer.write(frame)
        self.frame_count += 1

    def draw_indicator(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw recording indicator (red dot + REC text) on the frame.
        Non-destructive — returns a copy if modifying.
        """
        if not self.is_recording:
            return frame

        result = frame.copy()
        h, w = result.shape[:2]

        # Red pulsing dot
        dot_x, dot_y = int(w * 0.06), int(h * 0.03)
        dot_r = int(min(w, h) * 0.012)
        cv2.circle(result, (dot_x, dot_y), dot_r, (0, 0, 255), -1)

        # "REC" text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = min(w, h) * 0.0012
        thickness = max(1, int(min(w, h) * 0.002))
        text_x = dot_x + dot_r + int(w * 0.01)
        cv2.putText(
            result, "REC", (text_x, dot_y + int(dot_r * 0.6)),
            font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA,
        )

        # Frame count
        duration = self.frame_count / max(self.fps, 1)
        time_str = f"{int(duration // 60):02d}:{int(duration % 60):02d}"
        cv2.putText(
            result, time_str, (text_x + int(w * 0.06), dot_y + int(dot_r * 0.6)),
            font, font_scale * 0.8, (0, 0, 255), max(1, thickness - 1), cv2.LINE_AA,
        )

        return result

    def release(self):
        """Release resources."""
        self.stop()
