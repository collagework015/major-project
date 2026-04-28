"""
Sensor-specific likelihood functions for Bayesian fusion.

Each function takes a normalised sensor reading ∈ [0, 1] and returns a
log-likelihood: log(P(reading | human present) / P(reading | no human)).

Positive values are evidence *for* human presence.
Negative values are evidence *against* human presence.
"""
from __future__ import annotations

import numpy as np
import config as C


class Likelihoods:
    """Stateless sensor likelihood computations."""

    # ── CO₂ ───────────────────────────────────────────────────────────────

    @staticmethod
    def co2(normalised: float) -> float:
        """
        CO₂ is always measured — use asymmetric LL.
        Above ambient (0.40 norm) → positive evidence.
        Near ambient → small negative (slightly below baseline).
        """
        n = float(np.clip(normalised, 0.0, 1.0))
        if n > 0.40:
            return C.LL_CO2_HIGH * ((n - 0.40) / 0.60)
        else:
            # Weak negative: near-ambient CO₂ is only mild absence evidence
            return C.LL_CO2_LOW * 0.3 * (1.0 - n / 0.40)

    # ── RF ────────────────────────────────────────────────────────────────

    @staticmethod
    def rf(normalised: float) -> float:
        """
        RF signal detected → positive evidence.
        No signal (0) → neutral (no RF device nearby is ambiguous — 30% have none).
        """
        n = float(np.clip(normalised, 0.0, 1.0))
        if n < 0.05:
            return 0.0   # no signal → neutral
        return C.LL_RF_HIGH * n + C.LL_RF_LOW * (1.0 - n)

    # ── Audio ─────────────────────────────────────────────────────────────

    @staticmethod
    def audio(score: float) -> float:
        """
        Audio event detected → strong positive evidence.
        No event → neutral (humans may not be vocalising this tick).
        """
        s = float(np.clip(score, 0.0, 1.0))
        if s < 0.05:
            return 0.0   # silence is neutral (60% chance human didn't vocalise this tick)
        return C.LL_AUDIO_HIGH * s

    # ── Vision ────────────────────────────────────────────────────────────

    @staticmethod
    def vision(score: float) -> float:
        """
        Visual detection is the strongest signal.
        Low score → weak negative (within FOV, nothing seen).
        Zero score → neutral (not in FOV at all).
        """
        s = float(np.clip(score, 0.0, 1.0))
        if s < 0.03:
            return 0.0   # out of FOV / no data → neutral
        if s > 0.35:
            return C.LL_VISION_HIGH * s
        # Weak detection in range → small negative (maybe not human)
        return C.LL_VISION_LOW * 0.2 * (1.0 - s / 0.35)

    # ── AI Model ──────────────────────────────────────────────────────────

    @staticmethod
    def ai_model(probability: float) -> float:
        """
        Convert AI model output [0, 1] to a log-likelihood contribution.
        log(p / (1 - p)) scaled by LL_AI_SCALE.
        """
        p = float(np.clip(probability, 0.001, 0.999))
        log_odds = np.log(p / (1.0 - p))
        return float(log_odds * C.LL_AI_SCALE)

    # ── Combined ─────────────────────────────────────────────────────────

    @classmethod
    def combine(
        cls,
        co2_norm: float,
        rf_norm: float,
        audio_score: float,
        vision_score: float,
        ai_prob: float = 0.5,
    ) -> float:
        """Sum all log-likelihoods (Naïve Bayes independence assumption)."""
        return (
            cls.co2(co2_norm)
            + cls.rf(rf_norm)
            + cls.audio(audio_score)
            + cls.vision(vision_score)
            + cls.ai_model(ai_prob)
        )
