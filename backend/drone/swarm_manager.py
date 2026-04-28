"""
Swarm Manager – orchestrates all drone agents.

Responsibilities
----------------
  * Spawn drones with names from drone_config.json
  * Drive the tick loop
  * Sync drone positions with AirSim on every tick (real mode)
  * Command AirSim to move drones after each logic step
  * Provide a unified state snapshot for the API layer
"""
import asyncio
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from backend.config import CONFIG
from backend.detection.sensor_fusion import SensorFusion
from backend.drone.drone_agent import DroneAgent
from backend.mapping.grid_map import GridMap
from backend.network.mesh_network import MeshNetwork
from backend.sensors.ground_truth import GroundTruth

if TYPE_CHECKING:
    from backend.airsim_bridge.airsim_client import AirSimBridge


class SwarmManager:
    """
    Central controller for the entire simulation.

    Usage
    -----
        swarm = SwarmManager()
        swarm.initialize(bridge=bridge)   # pass AirSimBridge after connect()
        await swarm.run_loop()
    """

    TICK_INTERVAL = 0.3   # seconds between ticks

    def __init__(self):
        self.grid_map     = GridMap()
        self.network      = MeshNetwork()
        self.ground_truth = GroundTruth(seed=42)
        self.sensor_fusion = SensorFusion(self.ground_truth, seed=42)
        self.drones: Dict[str, DroneAgent] = {}
        self._bridge: Optional["AirSimBridge"] = None
        self._tick_count = 0
        self._running    = False
        self._start_time: float = 0.0

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def initialize(self, bridge: Optional["AirSimBridge"] = None) -> None:
        """
        Populate world, create agents, arm & take off (real AirSim).

        Parameters
        ----------
        bridge : AirSimBridge, optional
            If provided the swarm will sync positions with AirSim every tick.
        """
        self._bridge = bridge
        self.ground_truth.generate_random(n_humans=4, n_fires=2, n_devices=3)

        drone_names    = CONFIG.drone.names
        start_positions = self._compute_start_positions(len(drone_names))

        for i, drone_id in enumerate(drone_names):
            pos = start_positions[i]
            agent = DroneAgent(
                drone_id=drone_id,
                start_pos=pos,
                grid_map=self.grid_map,
                network=self.network,
                sensor_fusion=self.sensor_fusion,
                seed=i * 100,
            )
            self.drones[drone_id] = agent

        # Arm and take off all drones if real AirSim is connected
        if bridge is not None and not CONFIG.airsim.use_mock:
            bridge.arm_and_takeoff_all()

        self._start_time = time.time()

    def _compute_start_positions(self, n: int) -> List[Tuple[int, int]]:
        """Spread drones evenly across the grid."""
        positions = []
        cols = max(1, int(n ** 0.5))
        rows = (n + cols - 1) // cols
        step_x = max(1, CONFIG.grid.width  // (cols + 1))
        step_y = max(1, CONFIG.grid.height // (rows + 1))

        i = 0
        for row in range(rows):
            for col in range(cols):
                if i >= n:
                    break
                x = min(step_x * (col + 1), CONFIG.grid.width  - 1)
                y = min(step_y * (row + 1), CONFIG.grid.height - 1)
                positions.append((x, y))
                i += 1
        return positions

    # ------------------------------------------------------------------
    # Tick loop
    # ------------------------------------------------------------------

    async def run_loop(self) -> None:
        self._running = True
        while self._running:
            self._tick()
            await asyncio.sleep(self.TICK_INTERVAL)

    def _tick(self) -> None:
        self._tick_count += 1

        # 1. Pull real positions from AirSim and update agent state
        if self._bridge is not None and not CONFIG.airsim.use_mock:
            grid_positions = self._bridge.get_grid_positions()
            for did, pos in grid_positions.items():
                if did in self.drones:
                    self.drones[did].state.position = pos
                    self.network.update_position(did, pos)

        # 2. Run drone logic (sense → update_map → communicate → choose move)
        occupied = {d.position for d in self.drones.values()}
        for drone in self.drones.values():
            others = occupied - {drone.position}
            drone.tick(occupied=others)

        # 3. Command AirSim to fly each drone to its newly chosen position
        if self._bridge is not None and not CONFIG.airsim.use_mock:
            for drone in self.drones.values():
                gx, gy = drone.position
                self._bridge.move_to_grid_position(drone.drone_id, gx, gy)

    def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------------
    # State snapshots (for API layer)
    # ------------------------------------------------------------------

    def get_state(self) -> dict:
        return {
            "tick":                 self._tick_count,
            "elapsed":              round(time.time() - self._start_time, 1),
            "exploration_progress": round(self.grid_map.exploration_progress(), 3),
            "drones":               [d.state.to_dict() for d in self.drones.values()],
            "map":                  self.grid_map.to_list(),
            "network":              self.network.get_network_state(),
        }

    def get_drone_state(self, drone_id: str) -> Optional[dict]:
        drone = self.drones.get(drone_id)
        return drone.state.to_dict() if drone else None

    def get_map(self) -> List[dict]:
        return self.grid_map.to_list()

    def get_network(self) -> dict:
        return self.network.get_network_state()

    def get_all_drone_states(self) -> List[dict]:
        return [d.state.to_dict() for d in self.drones.values()]

    def get_drone_detections(self, drone_id: str) -> dict:
        """
        Return person_count and bboxes for a drone based on high-probability
        cells within its current sensor radius.
        """
        drone = self.drones.get(drone_id)
        if drone is None:
            return {"person_count": 0, "bboxes": []}
        x, y = drone.state.position
        radius = CONFIG.drone.sensor_radius
        span = 2 * radius + 1
        bboxes = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                cell = self.grid_map.cell(x + dx, y + dy)
                if cell and cell.probability >= 0.60:
                    img_x = int((dx + radius) / span * 120)
                    img_y = int((dy + radius) / span * 80)
                    half = max(8, 120 // (span * 2))
                    bboxes.append({
                        "x1": max(0, img_x - half),
                        "y1": max(0, img_y - half),
                        "x2": min(120, img_x + half),
                        "y2": min(80, img_y + half),
                        "confidence": round(cell.probability, 3),
                    })
        return {"person_count": len(bboxes), "bboxes": bboxes}

    def get_danger_cells(self) -> List[dict]:
        return [
            self.grid_map.cell(x, y).to_dict()
            for x, y in self.grid_map.danger_cells()
            if self.grid_map.cell(x, y)
        ]
