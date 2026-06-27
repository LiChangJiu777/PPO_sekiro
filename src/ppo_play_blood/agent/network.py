"""Actor-Critic network: shared CNN backbone with policy and value heads."""

import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    """Shared CNN feature extractor + Actor (policy) + Critic (value).

    Input:  (batch, 1, H, W)  grayscale game screen.
    Output: logits (batch, n_actions),  values (batch,).

    Architecture:
        Conv(1→32, 5×5) → ReLU → MaxPool(2×2)
        Conv(32→64, 5×5) → ReLU → MaxPool(2×2)
        Flatten → Linear(→512) → ReLU → Linear(→256) → ReLU
          ├── Linear(256→n_actions)    ← Actor (logits)
          └── Linear(256→1)            ← Critic (value)
    """

    def __init__(self, input_shape: tuple[int, int, int], n_actions: int):
        super().__init__()
        _c, h, w = input_shape

        # ── Shared CNN ────────────────────────────────────────────
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        conv_out = (w // 4) * (h // 4) * 64

        self.shared = nn.Sequential(
            nn.Linear(conv_out, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )

        # ── Heads ─────────────────────────────────────────────────
        self.actor = nn.Linear(256, n_actions)
        self.critic = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(x)
        x = x.flatten(1)
        x = self.shared(x)

        logits = self.actor(x)
        values = self.critic(x).squeeze(-1)   # (batch,) not (batch, 1)
        return logits, values
