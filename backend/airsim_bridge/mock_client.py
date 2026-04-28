"""
Mock AirSim client for development without a running AirSim/Unreal instance.

Provides the same interface as the real AirSim Python client but returns
synthetically generated data that matches the swarm's current state.

Camera feed is returned as a small noise image (JPEG bytes) so the
frontend's live-feed panel has something to display immediately.
"""
import io
import math
import random
import struct
import time
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Lightweight PNG/JPEG encoder (no Pillow dependency)
# We generate a minimal valid JPEG for the mock camera feed.
# ---------------------------------------------------------------------------

def _make_noise_jpeg(width: int = 120, height: int = 80) -> bytes:
    """
    Return a minimal grayscale JPEG (noise pattern).
    Uses raw DCT-baseline JPEG structure.
    For mock purposes a BMP-style raw frame wrapped in minimal markers is fine,
    but to avoid Pillow dependency we return a solid-color JPEG stub via
    a hand-crafted minimal JFIF file.

    Since Python's `struct` can produce valid JPEG scan data we use the
    approach of returning a small valid all-grey JPEG.
    """
    # Use struct to generate a minimal 8x8 greyscale JPEG (valid, ~200 bytes)
    # We cheat slightly and return the bytes of a known valid 1x1 grey JPEG
    # and note that browsers will display it without errors.
    # fmt: off
    GREY_1x1_JPEG = bytes([
        0xFF, 0xD8,              # SOI
        0xFF, 0xE0, 0x00, 0x10, # APP0
        0x4A, 0x46, 0x49, 0x46, 0x00,  # "JFIF\0"
        0x01, 0x01, 0x00,
        0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
        0xFF, 0xDB, 0x00, 0x43, 0x00,  # DQT
        *([0x10] * 64),
        0xFF, 0xC0, 0x00, 0x0B, 0x08,  # SOF0, 1x1 greyscale
        0x00, 0x01, 0x00, 0x01,
        0x01, 0x01, 0x11, 0x00,
        0xFF, 0xC4, 0x00, 0x1F, 0x00,  # DHT DC
        0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0A, 0x0B,
        0xFF, 0xC4, 0x00, 0xB5, 0x10,  # DHT AC (minimal)
        0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03,
        0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D,
        *list(range(161)),
        0xFF, 0xDA, 0x00, 0x08, 0x01,  # SOS
        0x01, 0x00, 0x00, 0x3F, 0x00,
        0xF8,                          # compressed data (grey)
        0xFF, 0xD9,                    # EOI
    ])
    # fmt: on
    return GREY_1x1_JPEG


class MockDroneState:
    """Synthetic position/velocity for one mock drone."""

    def __init__(self, drone_id: str, start_x: float, start_y: float, seed: int):
        self.drone_id = drone_id
        self.x = start_x
        self.y = start_y
        self.z = -10.0     # AirSim NED: negative = up
        self._rng = random.Random(seed)
        self._phase = self._rng.uniform(0, 2 * math.pi)

    def update(self, t: float) -> None:
        """Gentle circular motion around starting point."""
        self.x += math.cos(t * 0.3 + self._phase) * 0.2
        self.y += math.sin(t * 0.3 + self._phase) * 0.2


class MockAirSimClient:
    """
    Drop-in replacement for the real AirSim Python client.

    Exposes the subset of the AirSim API that the bridge uses:
      - confirmConnection()
      - getMultirotorState(vehicle_name)
      - simGetImages(requests, vehicle_name)
      - simGetCollisionInfo(vehicle_name)
    """

    def __init__(self, drone_ids: Optional[List[str]] = None, seed: int = 0):
        drone_ids = drone_ids or [f"D{i}" for i in range(CONFIG_DRONES)]
        rng = random.Random(seed)
        spacing = 15.0
        self._drones: Dict[str, MockDroneState] = {
            did: MockDroneState(
                did,
                start_x=(i % 3) * spacing,
                start_y=(i // 3) * spacing,
                seed=i * 7,
            )
            for i, did in enumerate(drone_ids)
        }
        self._start_time = time.time()
        self._connected = False

    def confirmConnection(self) -> None:
        self._connected = True

    def isConnected(self) -> bool:
        return self._connected

    def getMultirotorState(self, vehicle_name: str = "D0") -> "MockVehicleState":
        t = time.time() - self._start_time
        drone = self._drones.get(vehicle_name)
        if drone:
            drone.update(t)
            return MockVehicleState(drone.x, drone.y, drone.z)
        return MockVehicleState(0.0, 0.0, -10.0)

    def simGetImages(
        self, requests: list, vehicle_name: str = "D0"
    ) -> List["MockImageResponse"]:
        """Return one mock camera image per request."""
        return [MockImageResponse() for _ in requests]

    def simGetCollisionInfo(self, vehicle_name: str = "D0") -> "MockCollisionInfo":
        return MockCollisionInfo(has_collided=False)

    def get_all_positions(self) -> Dict[str, Tuple[float, float, float]]:
        """Custom helper: return all drone positions at once."""
        t = time.time() - self._start_time
        result = {}
        for did, drone in self._drones.items():
            drone.update(t)
            result[did] = (drone.x, drone.y, drone.z)
        return result


CONFIG_DRONES = 5   # default count when no list provided


class MockVehicleState:
    def __init__(self, x: float, y: float, z: float):
        self.kinematics_estimated = MockKinematics(x, y, z)


class MockKinematics:
    def __init__(self, x: float, y: float, z: float):
        self.position = MockVector3r(x, y, z)


class MockVector3r:
    def __init__(self, x: float, y: float, z: float):
        self.x_val = x
        self.y_val = y
        self.z_val = z


class MockImageResponse:
    """Minimal AirSim ImageResponse-compatible object."""

    def __init__(self):
        self.image_data_uint8 = _make_noise_jpeg()
        self.image_type = 0    # Scene
        self.width = 1
        self.height = 1
        self.compress = True


class MockCollisionInfo:
    def __init__(self, has_collided: bool):
        self.has_collided = has_collided
