"""Application configuration — all tunables in one place."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch


@dataclass(frozen=True)
class ScreenRegion:
    """A rectangular region on screen, in (left, top, width, height)."""
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class BloodDetectionConfig:
    """How to read health from a captured blood bar image (BGR format)."""
    scan_row: int = 10
    channel: int = 0                            # B=0, G=1, R=2
    double_hp_range: tuple[int, int] = (106, 108)
    single_hp_value: int = 105
    max_health: int = 200


@dataclass(frozen=True)
class EnvConfig:
    """Game-environment settings."""
    game_region: ScreenRegion = field(default_factory=lambda: ScreenRegion(60, 125, 600, 500))
    self_blood_region: ScreenRegion = field(default_factory=lambda: ScreenRegion(80, 130, 260, 27))
    enemy_blood_region: ScreenRegion = field(default_factory=lambda: ScreenRegion(370, 130, 260, 27))

    input_width: int = 96
    input_height: int = 88

    action_cooldown: float = 0.0


@dataclass(frozen=True)
class PPOConfig:
    """PPO hyper-parameters."""
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    n_steps: int = 256            # steps collected before each update
    n_epochs: int = 4             # optimisation epochs per update
    batch_size: int = 32          # mini-batch size
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


@dataclass(frozen=True)
class RewardConfig:
    """Reward & safety settings."""
    self_death: float = -10.0
    boss_kill: float = 20.0
    self_hit: float = -6.0
    boss_hit: float = 4.0

    self_hit_threshold: int = 7
    boss_hit_threshold: int = 3
    boss_kill_threshold: int = 15

    emergence_break_limit: int = 2


@dataclass(frozen=True)
class TrainingConfig:
    """Top-level training loop settings."""
    episodes: int = 3000
    save_interval: int = 5       # save every N *updates* (not episodes)
    model_path: str = "model/model_gpu"


# ---------------------------------------------------------------------------
# Combined config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """Aggregate configuration for the entire application."""

    device: Literal["auto", "cuda", "cpu"] = "auto"
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    blood: BloodDetectionConfig = field(default_factory=BloodDetectionConfig)

    # ── computed helpers ──────────────────────────────────────────────

    def resolve_device(self) -> torch.device:
        if self.device == "cuda":
            return torch.device("cuda")
        if self.device == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def input_shape(self) -> tuple[int, int, int]:
        """Return (channels, height, width) for the network."""
        return 1, self.env.input_height, self.env.input_width
