"""
Hidden ground-truth layer.

This module holds the "reality" that drones cannot observe directly.
It is only accessed by the synthetic sensor model to generate noisy
readings — drones must NEVER query this module themselves.

Ground truth cell types
-----------------------
  human    – survivor (emits CO₂, sound, mobile signal, body heat)
  fire     – heat source only (CO₂ + thermal, no signal)
  device   – electronic device (mobile signal only)
  empty    – nothing present
"""
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from backend.config import CONFIG


class ObjectType(str, Enum):
    HUMAN = "human"
    FIRE = "fire"
    DEVICE = "device"
    EMPTY = "empty"


@dataclass
class GroundTruthCell:
    x: int
    y: int
    object_type: ObjectType = ObjectType.EMPTY
    intensity: float = 0.0     # 0.0 – 1.0, strength of the source

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "object_type": self.object_type.value,
            "intensity": self.intensity,
        }


class GroundTruth:
    """
    Manages the hidden world state.

    Call `generate_random()` to populate with a realistic scenario,
    or add objects manually via `place_object()`.

    This object is owned by the simulation engine only.
    """

    def __init__(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: Optional[int] = None,
    ):
        self.width = width or CONFIG.grid.width
        self.height = height or CONFIG.grid.height
        self._rng = random.Random(seed)
        self._cells: Dict[Tuple[int, int], GroundTruthCell] = {}

        for y in range(self.height):
            for x in range(self.width):
                self._cells[(x, y)] = GroundTruthCell(x=x, y=y)

    # ------------------------------------------------------------------
    # Placement API
    # ------------------------------------------------------------------

    def place_object(
        self,
        x: int,
        y: int,
        object_type: ObjectType,
        intensity: float = 0.8,
    ) -> None:
        if (x, y) in self._cells:
            self._cells[(x, y)].object_type = object_type
            self._cells[(x, y)].intensity = float(max(0.0, min(1.0, intensity)))

    def generate_random(
        self,
        n_humans: int = 4,
        n_fires: int = 2,
        n_devices: int = 3,
    ) -> None:
        """Scatter objects randomly across the grid."""
        all_positions = list(self._cells.keys())
        occupied: List[Tuple[int, int]] = []

        def _pick() -> Tuple[int, int]:
            while True:
                pos = self._rng.choice(all_positions)
                if pos not in occupied:
                    occupied.append(pos)
                    return pos

        for _ in range(n_humans):
            x, y = _pick()
            self.place_object(x, y, ObjectType.HUMAN, self._rng.uniform(0.6, 1.0))

        for _ in range(n_fires):
            x, y = _pick()
            self.place_object(x, y, ObjectType.FIRE, self._rng.uniform(0.5, 0.9))

        for _ in range(n_devices):
            x, y = _pick()
            self.place_object(x, y, ObjectType.DEVICE, self._rng.uniform(0.4, 0.8))

    # ------------------------------------------------------------------
    # Read API (for sensor model only)
    # ------------------------------------------------------------------

    def get_cell(self, x: int, y: int) -> GroundTruthCell:
        return self._cells.get((x, y), GroundTruthCell(x=x, y=y))

    def human_positions(self) -> List[Tuple[int, int]]:
        return [
            pos
            for pos, cell in self._cells.items()
            if cell.object_type == ObjectType.HUMAN
        ]

    def to_list(self) -> List[dict]:
        """Expose for the dashboard's admin/debug endpoint only."""
        return [c.to_dict() for c in self._cells.values()]
