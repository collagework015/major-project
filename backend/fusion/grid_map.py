"""
Log-Odds Occupancy Grid Map for Bayesian fusion.

Each cell stores the log-odds l = log(P(H) / (1 - P(H))).
Sensor evidence is accumulated by simple addition (Bayesian update in log space).
Posterior: P(H | observations) = σ(log_odds)  where σ is sigmoid.
"""
from __future__ import annotations

import math
import numpy as np
import config as C


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


class GridMap:
    """Thread-safe 2-D log-odds grid map."""

    def __init__(self, width: int = C.GRID_W, height: int = C.GRID_H) -> None:
        self.width = width
        self.height = height
        # Initialise with prior log-odds
        self._log_odds: np.ndarray = np.full(
            (height, width), C.LOG_ODDS_PRIOR, dtype=np.float64
        )
        # Track how many times each cell has been observed
        self._observation_count: np.ndarray = np.zeros((height, width), dtype=np.int32)

    # ── Updates ───────────────────────────────────────────────────────────

    def update_cell(self, x: int, y: int, log_likelihood: float) -> None:
        """Add a single log-likelihood observation to cell (x, y)."""
        x = int(np.clip(x, 0, self.width - 1))
        y = int(np.clip(y, 0, self.height - 1))
        self._log_odds[y, x] += log_likelihood
        # Clamp to avoid numerical overflow
        self._log_odds[y, x] = float(np.clip(self._log_odds[y, x], -8.0, 8.0))
        self._observation_count[y, x] += 1

    def update_radius(
        self,
        centre_x: float,
        centre_y: float,
        radius: float,
        log_likelihood: float,
        falloff: float = 1.5,
    ) -> None:
        """
        Apply a radially decaying log-likelihood update centred at (cx, cy).
        Useful for CO₂ and RF sensor updates that affect a neighbourhood.
        """
        x0 = int(max(0, centre_x - radius))
        x1 = int(min(self.width - 1, centre_x + radius))
        y0 = int(max(0, centre_y - radius))
        y1 = int(min(self.height - 1, centre_y + radius))

        for cy in range(y0, y1 + 1):
            for cx in range(x0, x1 + 1):
                d = math.sqrt((cx - centre_x) ** 2 + (cy - centre_y) ** 2)
                if d > radius:
                    continue
                decay = float(np.exp(-(d / radius) * falloff))
                self.update_cell(cx, cy, log_likelihood * decay)

    def merge_from(self, other: "GridMap", weight: float = 0.5) -> None:
        """Merge another drone's map into this one (weighted sum of log-odds)."""
        self._log_odds = np.clip(
            self._log_odds + weight * (other._log_odds - C.LOG_ODDS_PRIOR),
            -8.0, 8.0,
        )

    # ── Accessors ─────────────────────────────────────────────────────────

    def posterior(self, x: int, y: int) -> float:
        x = int(np.clip(x, 0, self.width - 1))
        y = int(np.clip(y, 0, self.height - 1))
        return float(_sigmoid(np.array([self._log_odds[y, x]]))[0])

    def posterior_map(self) -> np.ndarray:
        """Return full (H, W) probability map in [0, 1]."""
        return _sigmoid(self._log_odds).astype(np.float32)

    def log_odds_map(self) -> np.ndarray:
        return self._log_odds.copy()

    def observation_count(self) -> np.ndarray:
        return self._observation_count.copy()

    def coverage_fraction(self) -> float:
        """Fraction of cells observed at least once."""
        return float(np.mean(self._observation_count > 0))

    def best_cell(self) -> tuple[int, int]:
        """Return (x, y) of cell with highest posterior."""
        idx = np.argmax(self._log_odds)
        y, x = np.unravel_index(idx, self._log_odds.shape)
        return int(x), int(y)

    def reset(self) -> None:
        self._log_odds[:] = C.LOG_ODDS_PRIOR
        self._observation_count[:] = 0


