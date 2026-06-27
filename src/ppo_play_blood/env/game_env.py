"""Game environment — Gymnasium-like wrapper around the running game.

The "environment" is the actual game process on the same machine.
We observe it through screen captures and interact via simulated key presses.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pyautogui

from ppo_play_blood.config import Config, EnvConfig, RewardConfig, BloodDetectionConfig
from ppo_play_blood.env.screen import capture_region
from ppo_play_blood.utils.blood_detector import BloodDetector
from ppo_play_blood.env import keyboard

log = logging.getLogger(__name__)


@dataclass
class StepResult:
    """Outcome of one environment step."""
    next_state: np.ndarray          # grayscale game screen (H×W)
    reward: float
    done: bool
    emergence_break: bool           # True ⇒ pause training
    info: dict[str, Any]


class GameEnv:
    """Lightweight wrapper around a running game.

    Call sequence per episode::

        state = env.reset()
        while not done:
            action = agent.act(state)
            result = env.step(action)
            # ... store & train ...
            state = result.next_state
    """

    def __init__(self, cfg: Config):
        self.env_cfg: EnvConfig = cfg.env
        self.reward_cfg: RewardConfig = cfg.reward
        self.blood_detector = BloodDetector(cfg.blood)

        # Internal state
        self._self_hp: int = 0
        self._enemy_hp: int = 0
        self._stop: bool = False          # prevent multi-frame self-hit penalty
        self._emergence_count: int = 0    # consecutive deaths / kills

    # ── Public interface ────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        """Capture the initial game state and return a grayscale screen.

        Must be called at the start of every episode.
        """
        screen = self._grab_game()
        self._self_hp = self._read_self_hp()
        self._enemy_hp = self._read_enemy_hp()
        self._stop = False
        self._emergence_count = 0
        log.info("Reset —  self HP: %d  enemy HP: %d", self._self_hp, self._enemy_hp)
        return screen

    def step(self, action: int) -> StepResult:
        """Take one step.

        Args:
            action: action index to execute.

        Returns:
            StepResult with next state, reward, and termination flags.
        """
        t0 = time.perf_counter()

        # Execute action ─────────────────────────────────────────
        self._take_action(action)

        # Capture result ─────────────────────────────────────────
        next_screen = self._grab_game()
        next_self_hp = self._read_self_hp()
        next_enemy_hp = self._read_enemy_hp()

        # Compute reward ─────────────────────────────────────────
        reward, done, emergence = self._compute_reward(
            next_self_hp, next_enemy_hp,
        )

        # Update internal bookkeeping ────────────────────────────
        self._self_hp = next_self_hp
        self._enemy_hp = next_enemy_hp

        elapsed = time.perf_counter() - t0
        info = {"self_hp": next_self_hp, "enemy_hp": next_enemy_hp, "step_s": elapsed}

        log.debug(
            "Step  action=%d  self=%d  enemy=%d  reward=%.1f  done=%d  t=%.3fs",
            action, next_self_hp, next_enemy_hp, reward, done, elapsed,
        )

        return StepResult(next_screen, reward, done, emergence, info)

    @staticmethod
    def restart_game():
        """The character died — press the sequence to revive and re-enter."""
        log.info("死亡复活中 ...")
        time.sleep(12)
        pyautogui.press("Y")
        time.sleep(0.2)
        pyautogui.press("J")
        time.sleep(0.5)
        pyautogui.press("J")
        time.sleep(10)
        keyboard.execute(1)  # attack to start
        log.info("复活完成")

    # ── Private helpers ─────────────────────────────────────────────

    def _take_action(self, action: int):
        keyboard.execute(action)
        if self.env_cfg.action_cooldown > 0:
            time.sleep(self.env_cfg.action_cooldown)

    def _grab_game(self) -> np.ndarray:
        """Return the game region as grayscale (H×W)."""
        return cv2.cvtColor(
            capture_region(self.env_cfg.game_region),
            cv2.COLOR_BGR2GRAY,
        )

    def _read_self_hp(self) -> int:
        img = capture_region(self.env_cfg.self_blood_region)
        # Retry once on blank frame (occasional capture glitch)
        if img.shape[0] > 10 and img[10, 30, 0] == 0:
            cv2.waitKey(100)
            img = capture_region(self.env_cfg.self_blood_region)
        return self.blood_detector.detect_self(img)

    def _read_enemy_hp(self) -> int:
        img = capture_region(self.env_cfg.enemy_blood_region)
        return self.blood_detector.detect_enemy(img)

    def _compute_reward(self, next_self_hp: int,
                        next_enemy_hp: int) -> tuple[float, bool, bool]:
        """Return (reward, done, emergence_break)."""
        r = self.reward_cfg

        # Player death ───────────────────────────────────────────
        if next_self_hp < 3:
            self._emergence_count += 1
            if self._emergence_count > r.emergence_break_limit:
                return r.self_death, True, True   # emergency pause
            return r.self_death, True, False

        # Enemy death ────────────────────────────────────────────
        if next_enemy_hp - self._enemy_hp > r.boss_kill_threshold:
            self._emergence_count += 1
            if self._emergence_count > r.emergence_break_limit:
                return r.boss_kill, False, True   # emergency pause
            return r.boss_kill, False, False

        # Normal combat ──────────────────────────────────────────
        self._emergence_count = 0
        reward = 0.0

        # Self hit (prevent multi-frame trigger)
        if self._self_hp - next_self_hp >= r.self_hit_threshold:
            if not self._stop:
                reward += r.self_hit
                self._stop = True
        else:
            self._stop = False

        # Enemy damaged
        if self._enemy_hp - next_enemy_hp >= r.boss_hit_threshold:
            reward += r.boss_hit

        return reward, False, False
