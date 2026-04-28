"""
Individual drone agent.

Main loop (called every tick by SwarmManager):
  1. sense()         – read sensors around current position
  2. update_map()    – write readings to local map
  3. communicate()   – share map updates + alerts via mesh network
  4. move()          – choose next cell using exploration/exploitation strategy

Movement strategy
-----------------
  * Frontier exploration: bias toward unexplored cells nearest to the drone
  * Exploitation: if a high-probability detection is nearby, move toward it
  * Collision avoidance: don't move to a cell occupied by another drone
  * Boundary respect: stay inside the grid
"""
import math
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from backend.config import CONFIG
from backend.detection.sensor_fusion import SensorFusion
from backend.mapping.grid_map import GridMap
from backend.network.mesh_network import MeshNetwork
from backend.network.message import Message, MessageType


class DroneMode(str, Enum):
    EXPLORING = "exploring"
    INVESTIGATING = "investigating"   # heading to high-probability zone
    IDLE = "idle"


@dataclass
class DroneState:
    drone_id: str
    position: Tuple[int, int]         # grid (x, y)
    mode: DroneMode = DroneMode.EXPLORING
    battery: float = 100.0            # percent
    alerts_sent: int = 0
    ticks: int = 0
    last_detection: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "id": self.drone_id,
            "position": list(self.position),
            "mode": self.mode.value,
            "battery": round(self.battery, 1),
            "alerts_sent": self.alerts_sent,
            "ticks": self.ticks,
        }


class DroneAgent:
    """
    A single autonomous drone.

    Parameters
    ----------
    drone_id : str
    start_pos : tuple (grid x, grid y)
    grid_map  : shared GridMap (all drones reference the same object)
    network   : MeshNetwork
    sensor_fusion : SensorFusion (wraps the hidden ground truth)
    seed      : optional RNG seed
    """

    BATTERY_DRAIN_PER_TICK = 0.1    # %
    DETECTION_BROADCAST_THRESHOLD = 0.60
    MAP_SYNC_INTERVAL = 5           # ticks between map broadcast

    def __init__(
        self,
        drone_id: str,
        start_pos: Tuple[int, int],
        grid_map: GridMap,
        network: MeshNetwork,
        sensor_fusion: SensorFusion,
        seed: Optional[int] = None,
    ):
        self._id = drone_id
        self._map = grid_map
        self._net = network
        self._fusion = sensor_fusion
        self._rng = random.Random(seed)
        self._last_sync_time = 0.0
        self._last_map_snapshot_ts = 0.0

        self.state = DroneState(drone_id=drone_id, position=start_pos)

        # Register with network and supply message handler
        network.register_drone(drone_id, start_pos, handler=self._on_message)

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------

    def tick(self, occupied: Set[Tuple[int, int]]) -> None:
        """
        Execute one simulation tick.

        Parameters
        ----------
        occupied : positions currently held by other drones (for avoidance)
        """
        self.state.ticks += 1
        self.state.battery = max(0.0, self.state.battery - self.BATTERY_DRAIN_PER_TICK)

        readings = self._sense()
        self._update_map(readings)
        self._communicate(readings)
        self._move(occupied)

        # Keep network position in sync
        self._net.update_position(self._id, self.state.position)

    # ------------------------------------------------------------------
    # Step 1 – Sense
    # ------------------------------------------------------------------

    def _sense(self):
        x, y = self.state.position
        radius = CONFIG.drone.sensor_radius
        return self._fusion.sense_area(x, y, radius)

    # ------------------------------------------------------------------
    # Step 2 – Update map
    # ------------------------------------------------------------------

    def _update_map(self, readings) -> None:
        for r in readings:
            self._map.update_cell(r.x, r.y, r.probability, self._id)

    # ------------------------------------------------------------------
    # Step 3 – Communicate
    # ------------------------------------------------------------------

    def _communicate(self, readings) -> None:
        now = time.time()

        # Broadcast high-confidence detections immediately
        for r in readings:
            if r.probability >= self.DETECTION_BROADCAST_THRESHOLD:
                alert = Message(
                    type=MessageType.DETECTION_ALERT,
                    source=self._id,
                    payload={
                        "cell": [r.x, r.y],
                        "probability": r.probability,
                        "sensors": r.to_dict(),
                    },
                )
                self._net.send(alert)
                self.state.alerts_sent += 1
                self.state.last_detection = alert.payload

        # Periodic map sync (share dirty cells)
        if self.state.ticks % self.MAP_SYNC_INTERVAL == 0:
            dirty = self._map.dirty_cells(since=self._last_map_snapshot_ts)
            if dirty:
                sync_msg = Message(
                    type=MessageType.MAP_UPDATE,
                    source=self._id,
                    payload={"cells": dirty},
                )
                self._net.send(sync_msg)
                self._last_map_snapshot_ts = now

        # Heartbeat every 10 ticks
        if self.state.ticks % 10 == 0:
            hb = Message(
                type=MessageType.HEARTBEAT,
                source=self._id,
                payload=self.state.to_dict(),
            )
            self._net.send(hb)

    # ------------------------------------------------------------------
    # Step 4 – Move
    # ------------------------------------------------------------------

    def _move(self, occupied: Set[Tuple[int, int]]) -> None:
        if self.state.battery <= 0:
            return

        x, y = self.state.position
        candidates = self._get_neighbours(x, y)
        candidates = [c for c in candidates if c not in occupied]
        if not candidates:
            return

        target = self._choose_target(candidates)
        if target:
            self.state.position = target
            self._map.mark_explored(*target, self._id)
            # Update mode based on what's around
            self._update_mode()

    def _get_neighbours(self, x: int, y: int) -> List[Tuple[int, int]]:
        """4-connected grid neighbours within bounds."""
        moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        result = []
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if self._map.in_bounds(nx, ny):
                result.append((nx, ny))
        return result

    def _choose_target(
        self, candidates: List[Tuple[int, int]]
    ) -> Optional[Tuple[int, int]]:
        """
        Strategy:
          1. If investigating, move toward the target detection cell.
          2. Prefer unexplored cells (frontier exploration).
          3. Fall back to random choice.
        """
        # Exploitation: if there's a high-prob cell in view, head for it
        high_prob = [
            c
            for c in candidates
            if (self._map.cell(*c) and self._map.cell(*c).probability >= 0.55)  # type: ignore[arg-type]
        ]
        if high_prob:
            self.state.mode = DroneMode.INVESTIGATING
            return max(high_prob, key=lambda c: self._map.cell(*c).probability)  # type: ignore[union-attr]

        # Frontier exploration: unexplored neighbours first
        unexplored = [
            c
            for c in candidates
            if self._map.cell(*c) and self._map.cell(*c).status.value == "unexplored"  # type: ignore[union-attr]
        ]
        if unexplored:
            self.state.mode = DroneMode.EXPLORING
            return self._rng.choice(unexplored)

        # Random fallback
        self.state.mode = DroneMode.EXPLORING
        return self._rng.choice(candidates)

    def _update_mode(self) -> None:
        cell = self._map.cell(*self.state.position)
        if cell and cell.probability >= 0.55:
            self.state.mode = DroneMode.INVESTIGATING
        else:
            self.state.mode = DroneMode.EXPLORING

    # ------------------------------------------------------------------
    # Message handler (called by MeshNetwork on message receipt)
    # ------------------------------------------------------------------

    def _on_message(self, message: Message, receiver_id: str) -> None:
        if message.type == MessageType.MAP_UPDATE:
            cells = message.payload.get("cells", [])
            self._map.merge(cells)

        elif message.type == MessageType.DETECTION_ALERT:
            # Optionally bias toward the reported cell
            cell_pos = tuple(message.payload.get("cell", []))
            if cell_pos and len(cell_pos) == 2:
                cx, cy = int(cell_pos[0]), int(cell_pos[1])
                self._map.update_cell(
                    cx, cy,
                    message.payload.get("probability", 0.0),
                    message.source,
                )

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------

    @property
    def drone_id(self) -> str:
        return self._id

    @property
    def position(self) -> Tuple[int, int]:
        return self.state.position
