"""
Grid-based shared map for the drone swarm.

Each cell stores:
  - exploration status (unexplored / explored / danger)
  - human-presence probability (0.0 – 1.0)
  - which drone last updated it and when

Map merging uses a "latest timestamp wins" strategy so that drones
can share partial maps and always converge to the most recent data.
"""
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from backend.config import CONFIG


class CellStatus(str, Enum):
    UNEXPLORED = "unexplored"
    EXPLORED = "explored"
    DANGER = "danger"       # probability above threshold


DANGER_THRESHOLD = 0.65     # probability above which a cell is flagged


@dataclass
class GridCell:
    x: int
    y: int
    status: CellStatus = CellStatus.UNEXPLORED
    probability: float = 0.0
    updated_by: Optional[str] = None   # drone_id
    timestamp: float = field(default_factory=time.time)

    def update(self, probability: float, drone_id: str) -> None:
        """Update this cell with a new probability reading."""
        self.probability = max(0.0, min(1.0, probability))
        self.updated_by = drone_id
        self.timestamp = time.time()
        if self.probability >= DANGER_THRESHOLD:
            self.status = CellStatus.DANGER
        else:
            self.status = CellStatus.EXPLORED

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "status": self.status.value,
            "probability": round(self.probability, 4),
            "updated_by": self.updated_by,
            "timestamp": self.timestamp,
        }


class GridMap:
    """
    2-D probability grid shared across the swarm.

    Coordinate system: (x, y) where x is column, y is row.
    Both indices are zero-based.
    """

    def __init__(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        self.width = width or CONFIG.grid.width
        self.height = height or CONFIG.grid.height
        self._cells: Dict[Tuple[int, int], GridCell] = {}
        self._init_cells()

    def _init_cells(self) -> None:
        for y in range(self.height):
            for x in range(self.width):
                self._cells[(x, y)] = GridCell(x=x, y=y)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def cell(self, x: int, y: int) -> Optional[GridCell]:
        return self._cells.get((x, y))

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def update_cell(self, x: int, y: int, probability: float, drone_id: str) -> None:
        """Apply a sensor reading to a single cell."""
        if not self.in_bounds(x, y):
            return
        self._cells[(x, y)].update(probability, drone_id)

    def mark_explored(self, x: int, y: int, drone_id: str) -> None:
        """Mark a cell as visited (explored) without changing probability."""
        cell = self._cells.get((x, y))
        if cell and cell.status == CellStatus.UNEXPLORED:
            cell.status = CellStatus.EXPLORED
            cell.updated_by = drone_id
            cell.timestamp = time.time()

    # ------------------------------------------------------------------
    # Merging (for map synchronisation between drones)
    # ------------------------------------------------------------------

    def merge(self, updates: List[dict]) -> int:
        """
        Merge a list of cell dicts received from another drone.

        Uses latest-timestamp-wins. Returns count of cells updated.
        """
        merged = 0
        for d in updates:
            x, y = d["x"], d["y"]
            if not self.in_bounds(x, y):
                continue
            local = self._cells[(x, y)]
            if d["timestamp"] > local.timestamp:
                local.status = CellStatus(d["status"])
                local.probability = d["probability"]
                local.updated_by = d.get("updated_by")
                local.timestamp = d["timestamp"]
                merged += 1
        return merged

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_list(self) -> List[dict]:
        """Serialise entire map as a list of cell dicts."""
        return [c.to_dict() for c in self._cells.values()]

    def dirty_cells(self, since: float) -> List[dict]:
        """Return only cells modified after `since` timestamp."""
        return [
            c.to_dict()
            for c in self._cells.values()
            if c.timestamp > since
        ]

    # ------------------------------------------------------------------
    # Exploration helpers (used by drone movement strategy)
    # ------------------------------------------------------------------

    def unexplored_cells(self) -> List[Tuple[int, int]]:
        return [
            (x, y)
            for (x, y), c in self._cells.items()
            if c.status == CellStatus.UNEXPLORED
        ]

    def danger_cells(self) -> List[Tuple[int, int]]:
        return [
            (x, y)
            for (x, y), c in self._cells.items()
            if c.status == CellStatus.DANGER
        ]

    def exploration_progress(self) -> float:
        """Fraction of cells that are not UNEXPLORED."""
        total = self.width * self.height
        explored = sum(
            1 for c in self._cells.values() if c.status != CellStatus.UNEXPLORED
        )
        return explored / total if total else 0.0

    # ------------------------------------------------------------------
    # Coordinate conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def world_to_grid(x: float, y: float) -> Tuple[int, int]:
        cell_size = CONFIG.grid.cell_size
        return int(x / cell_size), int(y / cell_size)

    @staticmethod
    def grid_to_world(gx: int, gy: int) -> Tuple[float, float]:
        cell_size = CONFIG.grid.cell_size
        return (gx + 0.5) * cell_size, (gy + 0.5) * cell_size
