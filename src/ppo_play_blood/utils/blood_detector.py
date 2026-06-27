"""Health-point detection from captured blood-bar images.

Both health bars (self & enemy) are read the same way: a horizontal scan
of a single row of pixels.  Each pixel's B-channel value in a certain
range contributes 2 HP (or 1 HP for an exact value).

The enemy bar is *inverted*: the health-coloured pixels indicate missing
HP rather than remaining HP, so ``max_health - raw_count`` gives the
true boss HP.
"""

from __future__ import annotations

import numpy as np

from ppo_play_blood.config import BloodDetectionConfig


class BloodDetector:
    """Reads HP values from captured blood-bar images."""

    def __init__(self, cfg: BloodDetectionConfig):
        self.cfg = cfg

    def detect_self(self, bar_bgr: np.ndarray) -> int:
        """Read remaining HP from the player's health bar."""
        return self._count_pixels(bar_bgr)

    def detect_enemy(self, bar_bgr: np.ndarray) -> int:
        """Read remaining HP from the enemy's health bar (inverted)."""
        raw = self._count_pixels(bar_bgr)
        return self.cfg.max_health - raw

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _count_pixels(self, bar_bgr: np.ndarray) -> int:
        """Count HP indicated by pixels on the configured scan row."""
        hp = 0
        lo, hi = self.cfg.double_hp_range
        single = self.cfg.single_hp_value
        row = bar_bgr[self.cfg.scan_row]

        for pixel in row:
            b = int(pixel[self.cfg.channel])
            if lo <= b <= hi:
                hp += 2
            elif b == single:
                hp += 1
        return hp
