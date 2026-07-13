"""
Smoothing module — Exponential Moving Average with velocity-adaptive alpha.
Eliminates jitter from raw MediaPipe landmark positions.
"""

import numpy as np
from config import EMA_ALPHA, EMA_ALPHA_MIN, EMA_ALPHA_MAX, VELOCITY_SCALE


class EMAFilter:
    """
    Exponential Moving Average filter for 2D points.
    
    Uses velocity-adaptive smoothing:
    - Slow movement → lower alpha → more smoothing (less jitter)
    - Fast movement → higher alpha → more responsive (less lag)
    """

    def __init__(self, alpha: float = EMA_ALPHA):
        self.base_alpha = alpha
        self.value = None
        self.prev_raw = None

    def reset(self):
        """Reset filter state."""
        self.value = None
        self.prev_raw = None

    def update(self, raw_point: np.ndarray) -> np.ndarray:
        """
        Feed a new raw 2D point and return the smoothed result.
        
        Args:
            raw_point: np.array([x, y]) in pixel coordinates.
            
        Returns:
            Smoothed np.array([x, y]).
        """
        raw_point = np.asarray(raw_point, dtype=np.float64)

        if self.value is None:
            self.value = raw_point.copy()
            self.prev_raw = raw_point.copy()
            return self.value.copy()

        # Compute velocity (pixels/frame)
        velocity = np.linalg.norm(raw_point - self.prev_raw)
        self.prev_raw = raw_point.copy()

        # Adaptive alpha: scale between min and max based on velocity
        t = min(velocity / VELOCITY_SCALE, 1.0)
        alpha = EMA_ALPHA_MIN + t * (EMA_ALPHA_MAX - EMA_ALPHA_MIN)

        # EMA update
        self.value = alpha * raw_point + (1.0 - alpha) * self.value

        return self.value.copy()


class LandmarkSmoother:
    """
    Manages EMA filters for multiple named landmarks.
    Provides a clean interface for the hand tracker.
    """

    def __init__(self, landmark_names: list[str], alpha: float = EMA_ALPHA):
        self.filters: dict[str, EMAFilter] = {
            name: EMAFilter(alpha) for name in landmark_names
        }

    def update(self, name: str, raw_point: np.ndarray) -> np.ndarray:
        """Update a specific landmark and return smoothed position."""
        if name not in self.filters:
            self.filters[name] = EMAFilter()
        return self.filters[name].update(raw_point)

    def reset(self, name: str = None):
        """Reset one or all filters."""
        if name:
            if name in self.filters:
                self.filters[name].reset()
        else:
            for f in self.filters.values():
                f.reset()

    def get(self, name: str) -> np.ndarray | None:
        """Get the last smoothed value for a landmark."""
        if name in self.filters and self.filters[name].value is not None:
            return self.filters[name].value.copy()
        return None


class PinchSmoother:
    """
    Smooths the pinch state (open/closed) with hysteresis
    to prevent flickering between states.
    """

    def __init__(self, threshold_close: float = 50, threshold_open: float = 80):
        self.threshold_close = threshold_close
        self.threshold_open = threshold_open
        self.is_pinched = False
        self._distance_filter = EMAFilter(alpha=0.5)

    def update(self, thumb_pos: np.ndarray, index_pos: np.ndarray) -> tuple[bool, float]:
        """
        Update pinch state based on thumb and index positions.
        
        Returns:
            (is_pinched, smoothed_distance)
        """
        raw_dist = np.linalg.norm(thumb_pos - index_pos)
        smoothed = self._distance_filter.update(np.array([raw_dist, 0.0]))[0]

        if self.is_pinched:
            # Need to exceed the open threshold to "release"
            if smoothed > self.threshold_open:
                self.is_pinched = False
        else:
            # Need to go below close threshold to "pinch"
            if smoothed < self.threshold_close:
                self.is_pinched = True

        return self.is_pinched, smoothed
