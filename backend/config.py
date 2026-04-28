"""
Global configuration for the AI Drone Swarm system.

Values are loaded from drone_config.json at the project root.
Edit that file – do not hard-code values here.
"""
import json
import os
from dataclasses import dataclass, field
from typing import List, Tuple

# Locate drone_config.json relative to this file's package root
_HERE = os.path.dirname(os.path.abspath(__file__))
_CONFIG_PATH = os.path.join(_HERE, "..", "drone_config.json")


def _load_json() -> dict:
    path = os.path.normpath(_CONFIG_PATH)
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        raw = f.read()
    # Strip // comments so the file is friendlier to edit
    import re
    raw = re.sub(r"//.*", "", raw)
    return json.loads(raw)


_J = _load_json()


def _get(keys: str, default):
    """Dot-path lookup with fallback, e.g. 'airsim.host'."""
    parts = keys.split(".")
    node = _J
    for p in parts:
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GridConfig:
    width: int      = field(default_factory=lambda: _get("grid.width_cells",  30))
    height: int     = field(default_factory=lambda: _get("grid.height_cells", 30))
    cell_size: float = field(default_factory=lambda: _get("grid.cell_size_m", 5.0))


@dataclass
class SensorWeights:
    co2: float     = 0.25
    thermal: float = 0.30
    sound: float   = 0.20
    signal: float  = 0.25

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.co2, self.thermal, self.sound, self.signal)


@dataclass
class NetworkConfig:
    communication_range: float = field(
        default_factory=lambda: _get("network.communication_range_m", 40.0)
    )
    max_hops: int = field(default_factory=lambda: _get("network.max_hops", 8))
    message_ttl: float = 30.0


@dataclass
class DroneConfig:
    names: List[str] = field(
        default_factory=lambda: _get("drones.names", [f"D{i}" for i in range(5)])
    )
    altitude: float  = field(default_factory=lambda: _get("drones.altitude_m",         10.0))
    speed: float     = field(default_factory=lambda: _get("drones.speed_ms",            5.0))
    sensor_radius: int = field(
        default_factory=lambda: _get("drones.sensor_radius_cells", 2)
    )

    @property
    def num_drones(self) -> int:
        return len(self.names)


@dataclass
class AirSimConfig:
    use_mock: bool   = field(default_factory=lambda: _get("airsim.use_mock",            False))
    host: str        = field(default_factory=lambda: _get("airsim.host",         "127.0.0.1"))
    port: int        = field(default_factory=lambda: _get("airsim.port",               41451))
    takeoff_timeout: float = field(
        default_factory=lambda: _get("airsim.takeoff_timeout_sec", 15.0)
    )
    move_timeout: float = field(
        default_factory=lambda: _get("airsim.move_timeout_sec",    10.0)
    )


@dataclass
class ServerConfig:
    host: str          = field(default_factory=lambda: _get("server.host",          "0.0.0.0"))
    port: int          = field(default_factory=lambda: _get("server.port",               8000))
    ws_tick_rate: float = field(
        default_factory=lambda: _get("server.ws_tick_rate_sec", 0.5)
    )


@dataclass
class AppConfig:
    grid:           GridConfig     = field(default_factory=GridConfig)
    sensor_weights: SensorWeights  = field(default_factory=SensorWeights)
    network:        NetworkConfig  = field(default_factory=NetworkConfig)
    drone:          DroneConfig    = field(default_factory=DroneConfig)
    airsim:         AirSimConfig   = field(default_factory=AirSimConfig)
    server:         ServerConfig   = field(default_factory=ServerConfig)


# Singleton used everywhere
CONFIG = AppConfig()
