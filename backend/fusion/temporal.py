"""
Temporal Consistency Tracker.

Maintains a rolling window of posterior values for each cell and computes
a consistency score. High consistency (stable high probability) boosts the
final alert confidence.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import config as C


class TemporalTracker:
    """Tracks per-cell posterior history and computes temporal confidence."""

    def __init__(
        self,
        width: int = C.GRID_W,
        height: int = C.GRID_H,
        window: int = C.ALERT_STABILITY_WINDOW,
    ) -> None:
        self.width = width
        self.height = height
        self.window = window
        # Store only the global high-prob cell histories to save memory
        self._global_history: deque = deque(maxlen=window)
        # Per-cell EMA of posteriors
        self._ema: np.ndarray = np.zeros((height, width), dtype=np.float32)
        self._ema_alpha: float = 0.25  # exponential smoothing factor

    # ── Update ─────────────────────────────────────────────────────────────

    def update(self, posterior_map: np.ndarray) -> None:
        """
        Feed a new (H, W) posterior map.
        Updates EMA and records the global maximum for alert tracking.
        """
        self._ema = (1.0 - self._ema_alpha) * self._ema + self._ema_alpha * posterior_map.astype(np.float32)
        self._global_history.append(float(np.max(posterior_map)))

    # ── Consistency Score ─────────────────────────────────────────────────

    def temporal_score(self, x: int, y: int) -> float:
        """
        Returns a consistency bonus ∈ [0, 1] for cell (x, y).
        Compares EMA to instantaneous posterior.
        High EMA means the cell has been consistently hot.
        """
        x = int(np.clip(x, 0, self.width - 1))
        y = int(np.clip(y, 0, self.height - 1))
        return float(self._ema[y, x])

    def temporal_map(self) -> np.ndarray:
        """Return the full (H, W) EMA map as a temporal score surface."""
        return self._ema.copy()

    def is_stable(self, threshold: float = C.ALERT_THRESHOLD) -> bool:
        """
        True if the global maximum probability has been above threshold
        for the entire stability window.
        """
        if len(self._global_history) < self.window:
            return False
        return all(v >= threshold for v in self._global_history)

    def stability_ticks(self, threshold: float = C.ALERT_THRESHOLD) -> int:
        """Number of consecutive recent ticks where global max >= threshold."""
        count = 0
        for v in reversed(self._global_history):
            if v >= threshold:
                count += 1
            else:
                break
        return count
