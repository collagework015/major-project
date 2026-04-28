"""
Fusion Engine — combines per-drone sensor readings into a global probability map.

Architecture:
  1. Each drone calls update() with its sensor readings → updates that drone's local GridMap.
  2. merge_all() combines all drone maps into the global map.
  3. get_heatmap() returns the full (H, W) posterior array.
  4. The AI model output is incorporated as an additional log-likelihood term.
  5. Vision Boost: when Drone 2 visually confirms a human, probability += 0.20
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

import config as C
from .grid_map import GridMap
from .likelihoods import Likelihoods
from .temporal import TemporalTracker


class FusionEngine:
    """Manages per-drone GridMaps and the global fused map."""

    def __init__(self, n_drones: int = C.N_DRONES, ai_engine=None) -> None:
        """
        Parameters
        ----------
        n_drones   : number of drones in the swarm
        ai_engine  : optional InferenceEngine instance — if None, AI term is skipped
        """
        self.n_drones = n_drones
        self.ai_engine = ai_engine

        # One local map per drone
        self._local_maps: Dict[int, GridMap] = {i: GridMap() for i in range(n_drones)}
        # Global fused map
        self._global_map: GridMap = GridMap()
        # Temporal consistency tracker
        self.temporal: TemporalTracker = TemporalTracker()

        # Vision confirmation tracking
        self._vision_boost_applied: Dict[tuple, int] = {}  # cell → tick when boost applied

    # ── Per-Drone Update ───────────────────────────────────────────────────

    def update(
        self,
        drone_id: int,
        drone_pos: np.ndarray,
        co2_norm: float,
        rf_norm: float,
        audio_score: float,
        vision_score: float,
    ) -> float:
        """
        Incorporate one set of sensor readings from a single drone.

        Returns the posterior probability at the drone's current cell.
        """
        x, y = int(np.clip(drone_pos[0], 0, C.GRID_W - 1)), int(np.clip(drone_pos[1], 0, C.GRID_H - 1))
        local_map = self._local_maps[drone_id]

        # Query AI if available
        ai_prob = 0.5
        if self.ai_engine is not None:
            temporal_val = self.temporal.temporal_score(x, y)
            ai_prob = self.ai_engine.predict(co2_norm, rf_norm, audio_score, vision_score, temporal_val)

        # Compute combined log-likelihood
        ll = Likelihoods.combine(co2_norm, rf_norm, audio_score, vision_score, ai_prob)

        # Always mark sensor-range neighbourhood as visited (for coverage tracking)
        visit_radius = C.SENSOR_RANGE * 0.6
        x0 = max(0, x - int(visit_radius))
        x1 = min(C.GRID_W - 1, x + int(visit_radius))
        y0 = max(0, y - int(visit_radius))
        y1 = min(C.GRID_H - 1, y + int(visit_radius))
        for cy_v in range(y0, y1 + 1):
            for cx_v in range(x0, x1 + 1):
                local_map._observation_count[cy_v, cx_v] = min(
                    local_map._observation_count[cy_v, cx_v] + 1, 1
                )

        # Update log-odds only at the drone's exact cell
        local_map.update_cell(x, y, ll)
        # Spread positive evidence over a radius
        if ll > 0.1:
            local_map.update_radius(
                centre_x=float(x),
                centre_y=float(y),
                radius=min(C.SENSOR_RANGE * 0.4, 8.0),
                log_likelihood=ll * 0.4,
                falloff=3.0,
            )

        return local_map.posterior(x, y)

    # ── Vision Boost ──────────────────────────────────────────────────────

    def apply_vision_boost(
        self,
        x: int,
        y: int,
        vision_confirmed: bool,
        current_tick: int = 0,
    ) -> None:
        """
        Apply Vision Boost per spec:
          IF vision_detected: probability += 0.20

        This is called when Drone 2 (Verifier) visually confirms a human
        via multi-frame YOLO validation.

        The boost is applied in log-odds space and only once per cell
        (with cooldown to prevent stacking).
        """
        if not vision_confirmed:
            return

        cell = (x, y)
        # Cooldown: don't re-boost within 20 ticks
        last_boost = self._vision_boost_applied.get(cell, -100)
        if current_tick - last_boost < 20:
            return

        # Convert probability boost to log-odds boost
        # P_new = P_old + 0.20 → ΔP ≈ 0.20
        # In log-odds: Δlo ≈ boost / (P * (1-P)) ≈ 1.0 for mid-range P
        # Use a fixed boost in log-odds that gives roughly +0.20 in probability
        boost_ll = 1.5  # ~0.20 probability boost in mid-range

        # Apply to global map cell and neighbourhood
        self._global_map.update_cell(x, y, boost_ll)

        # Also apply weaker boost to surrounding cells (3-cell radius)
        boost_radius = 3
        for dy in range(-boost_radius, boost_radius + 1):
            for dx in range(-boost_radius, boost_radius + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < C.GRID_W and 0 <= ny < C.GRID_H:
                    if dx == 0 and dy == 0:
                        continue
                    dist = math.sqrt(dx * dx + dy * dy)
                    decay = math.exp(-dist / boost_radius)
                    self._global_map.update_cell(nx, ny, boost_ll * decay * 0.3)

        self._vision_boost_applied[cell] = current_tick

    # ── Map Merging ───────────────────────────────────────────────────────

    def merge_all(self) -> None:
        """
        Fuse all drone local maps into the global map.
        Uses element-wise maximum of log-odds (optimistic fusion)
        plus a weighted average to preserve uncertainty.
        """
        maps = [lm.log_odds_map() for lm in self._local_maps.values()]
        # Weighted average of log-odds deviations from prior
        deviations = [m - C.LOG_ODDS_PRIOR for m in maps]
        combined_deviation = np.mean(deviations, axis=0)
        fused_log_odds = np.clip(C.LOG_ODDS_PRIOR + combined_deviation * 1.5, -8.0, 8.0)
        self._global_map._log_odds = fused_log_odds.astype(np.float64)

        # Update temporal tracker
        posterior = self._global_map.posterior_map()
        self.temporal.update(posterior)

    # ── Accessors ─────────────────────────────────────────────────────────

    def get_heatmap(self) -> np.ndarray:
        """Return (H, W) global posterior map in [0, 1]."""
        return self._global_map.posterior_map()

    def get_temporal_map(self) -> np.ndarray:
        return self.temporal.temporal_map()

    def get_local_map(self, drone_id: int) -> GridMap:
        return self._local_maps[drone_id]

    def get_global_map(self) -> GridMap:
        return self._global_map

    def coverage_fraction(self) -> float:
        """Fraction of grid cells observed by at least one drone."""
        counts = sum(lm.observation_count() for lm in self._local_maps.values())
        return float(np.mean(counts > 0))

    def best_target(self) -> tuple[int, int]:
        """(x, y) of the global highest-probability cell."""
        return self._global_map.best_cell()

    def posterior_at(self, x: int, y: int) -> float:
        return self._global_map.posterior(x, y)

    def is_stable_alert(self) -> bool:
        return self.temporal.is_stable(C.ALERT_THRESHOLD)
