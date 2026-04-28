"""
AirSim bridge – wraps either the real AirSim Python client or the mock.

Real-AirSim notes
-----------------
* Camera names must match what is declared in settings.json:
    "scene"    → ImageType.Scene (0)
    "infrared" → ImageType.Infrared (5)
* image_data_uint8 from the real client is a numpy array – must call bytes().
* isConnected() does not exist on the real client; we track it ourselves.
* Takeoff must be preceded by enableApiControl + armDisarm.
* moveToPositionAsync is non-blocking; we fire-and-forget on each tick.
"""
import base64
import logging
import time
from typing import Dict, List, Optional, Tuple

from backend.config import CONFIG
from backend.mapping.grid_map import GridMap

logger = logging.getLogger(__name__)

# Throttle repetitive AirSim warnings to avoid log spam when vehicles aren't
# loaded yet (e.g. settings.json not yet copied to the AirSim folder).
_WARN_INTERVAL = 10.0   # seconds between identical warnings
_last_warn: Dict[str, float] = {}


def _warn_throttled(key: str, msg: str, *args) -> None:
    now = time.time()
    if now - _last_warn.get(key, 0) >= _WARN_INTERVAL:
        _last_warn[key] = now
        logger.warning(msg, *args)


class AirSimBridge:
    """
    Single point of contact between the simulation core and AirSim.

    Parameters
    ----------
    drone_ids : list of drone IDs (must match vehicle names in settings.json)
    """

    def __init__(self, drone_ids: List[str]):
        self._drone_ids = drone_ids
        self._client = None
        self._connected = False
        self._is_mock = CONFIG.airsim.use_mock

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> None:
        if self._is_mock:
            from backend.airsim_bridge.mock_client import MockAirSimClient
            self._client = MockAirSimClient(drone_ids=self._drone_ids)
            self._client.confirmConnection()
            self._connected = True
            logger.info("AirSim bridge: using MOCK client")
        else:
            try:
                import airsim  # type: ignore
            except ImportError:
                raise ImportError(
                    "The 'airsim' package is not installed.\n"
                    "  pip install airsim\n"
                    "Or set use_mock=true in drone_config.json."
                )
            self._client = airsim.MultirotorClient(
                ip=CONFIG.airsim.host,
                port=CONFIG.airsim.port,
            )
            self._client.confirmConnection()
            self._connected = True
            logger.info(
                "AirSim bridge: connected to %s:%d",
                CONFIG.airsim.host,
                CONFIG.airsim.port,
            )

    def is_connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------
    # Takeoff (real AirSim only – mock skips silently)
    # ------------------------------------------------------------------

    def arm_and_takeoff_all(self) -> None:
        """
        Enable API control, arm, and take off every drone to CONFIG.drone.altitude.
        Blocks until all drones are airborne.
        Called once at startup.
        """
        if self._is_mock or self._client is None:
            return

        import airsim  # type: ignore
        altitude = -abs(CONFIG.drone.altitude)   # NED: negative = up
        timeout  = CONFIG.airsim.takeoff_timeout

        futures = []
        for did in self._drone_ids:
            try:
                self._client.enableApiControl(True, vehicle_name=did)
                self._client.armDisarm(True, vehicle_name=did)
                f = self._client.takeoffAsync(
                    timeout_sec=timeout, vehicle_name=did
                )
                futures.append((did, f))
                logger.info("Takeoff command sent to %s", did)
            except Exception as exc:
                logger.error("Takeoff failed for %s: %s", did, exc)

        for did, f in futures:
            try:
                f.join()
                logger.info("%s airborne", did)
            except Exception as exc:
                logger.warning("Takeoff join failed for %s: %s", did, exc)

    # ------------------------------------------------------------------
    # Movement command (fire-and-forget, called every tick)
    # ------------------------------------------------------------------

    def move_to_grid_position(
        self, drone_id: str, gx: int, gy: int
    ) -> None:
        """
        Command a drone to fly to the world position corresponding to grid
        cell (gx, gy) at the configured altitude.  Non-blocking.
        """
        if self._is_mock or self._client is None:
            return

        wx, wy = GridMap.grid_to_world(gx, gy)
        wz = -abs(CONFIG.drone.altitude)   # NED

        try:
            self._client.moveToPositionAsync(
                wx, wy, wz,
                velocity=CONFIG.drone.speed,
                timeout_sec=CONFIG.airsim.move_timeout,
                vehicle_name=drone_id,
            )
        except Exception as exc:
            _warn_throttled(f"move_{drone_id}", "moveToPosition failed for %s: %s", drone_id, exc)

    # ------------------------------------------------------------------
    # Position data
    # ------------------------------------------------------------------

    def get_all_positions(self) -> Dict[str, Tuple[float, float, float]]:
        """Return {drone_id: (world_x, world_y, world_z)} for every drone."""
        if self._client is None:
            return {}

        if hasattr(self._client, "get_all_positions"):   # mock fast-path
            return self._client.get_all_positions()

        positions = {}
        for did in self._drone_ids:
            try:
                state = self._client.getMultirotorState(vehicle_name=did)
                pos = state.kinematics_estimated.position
                positions[did] = (pos.x_val, pos.y_val, pos.z_val)
            except Exception as exc:
                _warn_throttled(
                    f"pos_{did}",
                    "get position failed for %s: %s  "
                    "(Is airsim_settings.json copied to Documents/AirSim/settings.json?)",
                    did, exc,
                )
        return positions

    def get_grid_positions(self) -> Dict[str, Tuple[int, int]]:
        """Convert world positions → grid (x, y) for all drones."""
        result = {}
        for did, (wx, wy, _) in self.get_all_positions().items():
            gx, gy = GridMap.world_to_grid(wx, wy)
            gx = max(0, min(gx, CONFIG.grid.width  - 1))
            gy = max(0, min(gy, CONFIG.grid.height - 1))
            result[did] = (gx, gy)
        return result

    # ------------------------------------------------------------------
    # Camera feed
    # ------------------------------------------------------------------

    def get_camera_feed(self, drone_id: str) -> Optional[str]:
        """RGB scene image as base64 JPEG string, or None."""
        return self._capture(drone_id, camera="scene", image_type_id=0)

    def get_thermal_feed(self, drone_id: str) -> Optional[str]:
        """Infrared image as base64 JPEG string, or None."""
        return self._capture(drone_id, camera="infrared", image_type_id=5)

    def _capture(
        self, drone_id: str, camera: str, image_type_id: int
    ) -> Optional[str]:
        if self._client is None:
            return None
        try:
            if self._is_mock:
                # Mock accepts plain dicts
                requests = [{"image_type": image_type_id, "compress": True}]
                responses = self._client.simGetImages(
                    requests, vehicle_name=drone_id
                )
            else:
                import airsim  # type: ignore
                requests = [
                    airsim.ImageRequest(
                        camera,
                        image_type_id,
                        False,   # pixels_as_float
                        True,    # compress → JPEG bytes
                    )
                ]
                responses = self._client.simGetImages(
                    requests, vehicle_name=drone_id
                )

            if not responses:
                return None

            raw = responses[0].image_data_uint8
            # Real AirSim returns a numpy array; mock returns bytes.
            if not isinstance(raw, (bytes, bytearray)):
                raw = bytes(raw)
            if not raw:
                return None
            return base64.b64encode(raw).decode("utf-8")

        except Exception as exc:
            logger.warning("Camera capture (%s/%s) failed: %s", drone_id, camera, exc)
            return None
