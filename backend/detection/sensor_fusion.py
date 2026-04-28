"""
Multi-sensor fusion for human detection.

Individual sensors
------------------
  CO2     – rises near humans / fire; decays with distance
  Thermal – elevated near humans (body heat) and fire
  Sound   – random noise + random spikes near humans (voice events)
  Signal  – mobile signal strength from trapped person's device

Fusion
------
  probability = w1*co2_norm + w2*thermal_norm + w3*sound_norm + w4*signal_norm

Each raw sensor value is normalised to [0, 1] before weighting so that
the resulting probability is always in [0, 1].

The sensor model is physically motivated but simplified:
  * Intensity falls off with squared distance (inverse-square)
  * Gaussian noise is added to every reading
  * An independent random-spike term models voice events for sound
"""
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from backend.config import CONFIG
from backend.sensors.ground_truth import GroundTruth, ObjectType


# ---------------------------------------------------------------------------
# Sensor reading output type
# ---------------------------------------------------------------------------

@dataclass
class SensorReading:
    """All sensor values and the fused probability for a single grid cell."""
    x: int
    y: int
    co2: float            # raw ppm-equivalent
    thermal: float        # raw temperature-equivalent (°C above ambient)
    sound: float          # raw dB-equivalent
    signal: float         # raw RSSI-equivalent (0 – 1)
    probability: float    # fused [0, 1]

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "co2": round(self.co2, 3),
            "thermal": round(self.thermal, 3),
            "sound": round(self.sound, 3),
            "signal": round(self.signal, 3),
            "probability": round(self.probability, 4),
        }


# ---------------------------------------------------------------------------
# Individual sensor simulators
# ---------------------------------------------------------------------------

class CO2Sensor:
    """
    CO₂ sensor model.

    Baseline atmospheric CO₂ ≈ 400 ppm.
    A human at distance d contributes: intensity * 200 / (1 + d^2)
    Fire contributes at 60 % of that.
    """
    BASELINE = 400.0        # ppm
    NOISE_STD = 8.0
    HUMAN_FACTOR = 200.0
    FIRE_FACTOR = 120.0
    MAX_RANGE = 8           # cells

    def __init__(self, rng: random.Random):
        self._rng = rng

    def read(
        self, sensor_x: int, sensor_y: int, ground_truth: GroundTruth
    ) -> float:
        reading = self.BASELINE
        for dx in range(-self.MAX_RANGE, self.MAX_RANGE + 1):
            for dy in range(-self.MAX_RANGE, self.MAX_RANGE + 1):
                tx, ty = sensor_x + dx, sensor_y + dy
                cell = ground_truth.get_cell(tx, ty)
                if cell.object_type == ObjectType.EMPTY:
                    continue
                dist = math.hypot(dx, dy)
                dist_factor = 1.0 / (1.0 + dist ** 2)
                if cell.object_type == ObjectType.HUMAN:
                    reading += cell.intensity * self.HUMAN_FACTOR * dist_factor
                elif cell.object_type == ObjectType.FIRE:
                    reading += cell.intensity * self.FIRE_FACTOR * dist_factor
        reading += self._rng.gauss(0, self.NOISE_STD)
        return max(self.BASELINE, reading)


class ThermalSensor:
    """
    Thermal / temperature sensor model.

    Ambient temperature ≈ 20 °C.
    A human at distance d contributes: intensity * 8 / (1 + d^2)
    Fire contributes far more strongly.
    """
    AMBIENT = 20.0
    NOISE_STD = 0.5
    HUMAN_FACTOR = 8.0
    FIRE_FACTOR = 40.0
    MAX_RANGE = 6

    def __init__(self, rng: random.Random):
        self._rng = rng

    def read(
        self, sensor_x: int, sensor_y: int, ground_truth: GroundTruth
    ) -> float:
        reading = self.AMBIENT
        for dx in range(-self.MAX_RANGE, self.MAX_RANGE + 1):
            for dy in range(-self.MAX_RANGE, self.MAX_RANGE + 1):
                tx, ty = sensor_x + dx, sensor_y + dy
                cell = ground_truth.get_cell(tx, ty)
                if cell.object_type == ObjectType.EMPTY:
                    continue
                dist = math.hypot(dx, dy)
                dist_factor = 1.0 / (1.0 + dist ** 2)
                if cell.object_type == ObjectType.HUMAN:
                    reading += cell.intensity * self.HUMAN_FACTOR * dist_factor
                elif cell.object_type == ObjectType.FIRE:
                    reading += cell.intensity * self.FIRE_FACTOR * dist_factor
        reading += self._rng.gauss(0, self.NOISE_STD)
        return max(self.AMBIENT, reading)


class SoundSensor:
    """
    Acoustic / voice-activity sensor.

    Ambient noise ≈ 30 dB.
    Random voice events near humans add occasional spikes.
    """
    AMBIENT = 30.0
    NOISE_STD = 3.0
    VOICE_SPIKE = 20.0          # dB added during a voice event
    VOICE_PROBABILITY = 0.15    # chance per tick that voice occurs
    MAX_RANGE = 5

    def __init__(self, rng: random.Random):
        self._rng = rng

    def read(
        self, sensor_x: int, sensor_y: int, ground_truth: GroundTruth
    ) -> float:
        reading = self.AMBIENT + self._rng.gauss(0, self.NOISE_STD)
        for dx in range(-self.MAX_RANGE, self.MAX_RANGE + 1):
            for dy in range(-self.MAX_RANGE, self.MAX_RANGE + 1):
                tx, ty = sensor_x + dx, sensor_y + dy
                cell = ground_truth.get_cell(tx, ty)
                if cell.object_type != ObjectType.HUMAN:
                    continue
                dist = math.hypot(dx, dy) or 0.1
                # voice event occurs stochastically
                if self._rng.random() < self.VOICE_PROBABILITY:
                    dist_factor = 1.0 / (1.0 + dist ** 2)
                    reading += cell.intensity * self.VOICE_SPIKE * dist_factor
        return max(self.AMBIENT, reading)


class MobileSignalSensor:
    """
    Simulates the RF signal from a trapped person's mobile device.

    The device emits at a fixed strength; signal is attenuated by
    distance and random multipath fading.  Only devices and humans
    with phones are considered sources.
    """
    NOISE_FLOOR = 0.02
    NOISE_STD = 0.01
    SOURCE_STRENGTH = 1.0
    MAX_RANGE = 10

    def __init__(self, rng: random.Random):
        self._rng = rng

    def read(
        self, sensor_x: int, sensor_y: int, ground_truth: GroundTruth
    ) -> float:
        reading = self.NOISE_FLOOR + abs(self._rng.gauss(0, self.NOISE_STD))
        for dx in range(-self.MAX_RANGE, self.MAX_RANGE + 1):
            for dy in range(-self.MAX_RANGE, self.MAX_RANGE + 1):
                tx, ty = sensor_x + dx, sensor_y + dy
                cell = ground_truth.get_cell(tx, ty)
                if cell.object_type not in (ObjectType.HUMAN, ObjectType.DEVICE):
                    continue
                dist = math.hypot(dx, dy) or 0.1
                # Free-space path loss ∝ 1/distance^2
                # Add Rayleigh fading: multiply by |N(0,1)|
                fading = abs(self._rng.gauss(1.0, 0.3))
                contribution = (
                    cell.intensity
                    * self.SOURCE_STRENGTH
                    * fading
                    / (1.0 + dist ** 2)
                )
                reading += contribution
        return max(0.0, min(1.0, reading))


# ---------------------------------------------------------------------------
# Fusion engine
# ---------------------------------------------------------------------------

# Normalisation ranges derived from the individual sensor models
_CO2_MIN, _CO2_MAX = 400.0, 700.0        # ppm
_THERMAL_MIN, _THERMAL_MAX = 20.0, 70.0  # °C
_SOUND_MIN, _SOUND_MAX = 20.0, 80.0      # dB
_SIGNAL_MIN, _SIGNAL_MAX = 0.0, 1.0      # already normalised


def _normalise(value: float, vmin: float, vmax: float) -> float:
    return max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))


class SensorFusion:
    """
    Combines all four sensors into a single probability per cell.

    Parameters
    ----------
    ground_truth : GroundTruth
        The hidden world state.  Only this class should access it.
    seed : int, optional
        Random seed for reproducible noise.
    """

    def __init__(self, ground_truth: GroundTruth, seed: Optional[int] = None):
        self._gt = ground_truth
        rng = random.Random(seed)
        self._co2 = CO2Sensor(rng)
        self._thermal = ThermalSensor(rng)
        self._sound = SoundSensor(rng)
        self._signal = MobileSignalSensor(rng)
        self._weights = CONFIG.sensor_weights

    def sense(self, x: int, y: int) -> SensorReading:
        """
        Generate a full sensor reading for the cell at (x, y).

        This is the ONLY method drones call to get detection data.
        """
        co2_raw = self._co2.read(x, y, self._gt)
        thermal_raw = self._thermal.read(x, y, self._gt)
        sound_raw = self._sound.read(x, y, self._gt)
        signal_raw = self._signal.read(x, y, self._gt)

        co2_n = _normalise(co2_raw, _CO2_MIN, _CO2_MAX)
        thermal_n = _normalise(thermal_raw, _THERMAL_MIN, _THERMAL_MAX)
        sound_n = _normalise(sound_raw, _SOUND_MIN, _SOUND_MAX)
        signal_n = _normalise(signal_raw, _SIGNAL_MIN, _SIGNAL_MAX)

        w = self._weights
        probability = (
            w.co2 * co2_n
            + w.thermal * thermal_n
            + w.sound * sound_n
            + w.signal * signal_n
        )

        return SensorReading(
            x=x,
            y=y,
            co2=co2_raw,
            thermal=thermal_raw,
            sound=sound_raw,
            signal=signal_raw,
            probability=max(0.0, min(1.0, probability)),
        )

    def sense_area(
        self, center_x: int, center_y: int, radius: int
    ) -> List[SensorReading]:
        """Sense all cells within a Manhattan-distance radius."""
        readings = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                readings.append(self.sense(center_x + dx, center_y + dy))
        return readings
