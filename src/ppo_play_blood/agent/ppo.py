"""PPO agent — on-policy actor-critic with GAE and clipped surrogate objective."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from ppo_play_blood.agent.network import ActorCritic
from ppo_play_blood.config import PPOConfig

log = logging.getLogger(__name__)


@dataclass
class Transition:
    """One step of experience stored in the trajectory buffer."""
    state: torch.Tensor      # (1, 1, H, W) on CPU
    action: int
    log_prob: torch.Tensor   # scalar tensor on CPU
    reward: float
    done: bool
    value: torch.Tensor      # scalar tensor on CPU


@dataclass
class TrainMetrics:
    """Loss values returned from a PPO update."""
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_frac: float


class PPOAgent:
    """PPO agent with trajectory buffer and GAE."""

    def __init__(self, cfg: PPOConfig, device: torch.device,
                 input_shape: tuple[int, int, int], n_actions: int,
                 model_path: str):
        self.cfg = cfg
        self.device = device
        self.n_actions = n_actions
        self.model_path = model_path

        self.net = ActorCritic(input_shape, n_actions).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.learning_rate)

        # Trajectory buffer (cleared after each update)
        self.trajectory: list[Transition] = []

    # ── Public API ──────────────────────────────────────────────────

    def act(self, state: torch.Tensor, training: bool = True) -> tuple:
        """Sample an action from the current policy.

        Args:
            state: (1, 1, H, W) tensor on the correct device.
            training: If True, sample stochastically; else take argmax.

        Returns:
            (action_index, log_prob_tensor, value_tensor)
            log_prob/value are ``None`` when ``training=False``.
        """
        with torch.no_grad():
            logits, value = self.net(state)

        if training:
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob.cpu(), value.squeeze(-1).cpu()

        # Evaluation: greedy
        action = logits.argmax(dim=1)
        return action.item(), None, None

    def store(self, state: torch.Tensor, action: int,
              log_prob: torch.Tensor, reward: float,
              done: bool, value: torch.Tensor):
        """Store one transition into the trajectory buffer."""
        self.trajectory.append(Transition(
            state=state.cpu(),
            action=action,
            log_prob=log_prob.detach(),
            reward=reward,
            done=done,
            value=value.detach(),
        ))

    def learn(self, next_state: torch.Tensor) -> TrainMetrics | None:
        """Run PPO update on the collected trajectory.

        Args:
            next_state: (1, 1, H, W) tensor — the state *after* the last
                        step in the trajectory (used for GAE bootstrapping
                        when the last step is non-terminal).

        Returns:
            TrainMetrics if enough data, else None.
        """
        buf = self.trajectory
        if len(buf) < self.cfg.batch_size:
            return None

        cfg = self.cfg
        device = self.device

        # ── Unpack ─────────────────────────────────────────────────
        states = torch.stack([t.state for t in buf])
        actions = torch.tensor([t.action for t in buf])
        old_log_probs = torch.stack([t.log_prob for t in buf])
        rewards = [t.reward for t in buf]
        dones = [t.done for t in buf]
        values = [t.value.item() for t in buf]

        # ── Compute last-value bootstrap ───────────────────────────
        last_done = buf[-1].done
        if last_done:
            last_value = 0.0
        else:
            with torch.no_grad():
                _, v = self.net(next_state)
                last_value = v.squeeze(-1).cpu().item()

        # ── GAE ────────────────────────────────────────────────────
        advantages = []
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_val = last_value if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + cfg.gamma * next_val * (1 - dones[t]) - values[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = torch.tensor(
            [adv + v for adv, v in zip(advantages, values)],
            dtype=torch.float, device=device,
        )
        advantages = torch.tensor(advantages, dtype=torch.float, device=device)
        # Normalise advantages (standard trick for stability)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ── K epochs of mini-batch updates ────────────────────────
        n = len(buf)
        indices = np.arange(n)
        n_minibatches = max(1, n // cfg.batch_size)

        total_policy = total_value = total_entropy = 0.0
        total_kl = total_clip = 0.0

        for _ in range(cfg.n_epochs):
            np.random.shuffle(indices)

            for start in range(0, n, cfg.batch_size):
                end = start + cfg.batch_size
                idx = indices[start:end]

                s = states[idx].to(device)
                a = actions[idx].to(device)
                old_lp = old_log_probs[idx].to(device)
                adv = advantages[idx]
                ret = returns[idx]

                # Forward
                logits, vals = self.net(s)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(a)
                entropy = dist.entropy()

                # Ratio: exp(new_log_prob - old_log_prob)
                ratio = torch.exp(new_log_probs - old_lp)

                # Clipped surrogate objective
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(vals, ret)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                loss = policy_loss + cfg.value_coef * value_loss + cfg.entropy_coef * entropy_loss

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                # Stats
                total_policy += policy_loss.item()
                total_value += value_loss.item()
                total_entropy += entropy.mean().item()
                total_kl += (old_lp - new_log_probs).mean().item()
                total_clip += (ratio < 1 - cfg.clip_range).float().mean().item()
                total_clip += (ratio > 1 + cfg.clip_range).float().mean().item()
                total_clip /= 2

        n_updates = cfg.n_epochs * n_minibatches
        # Clear buffer
        self.trajectory.clear()

        return TrainMetrics(
            policy_loss=total_policy / n_updates,
            value_loss=total_value / n_updates,
            entropy=total_entropy / n_updates,
            approx_kl=total_kl / n_updates,
            clip_frac=total_clip / n_updates,
        )

    def save(self):
        """Persist the actor-critic network weights."""
        torch.save(self.net.state_dict(), self.model_path)
        log.info("Model saved → %s", self.model_path)

    def load(self) -> bool:
        """Load previously saved weights.  Returns True on success."""
        try:
            self.net.load_state_dict(
                torch.load(self.model_path, map_location=self.device, weights_only=True)
            )
            log.info("Model loaded ← %s", self.model_path)
            return True
        except FileNotFoundError:
            log.info("No existing model at %s, starting fresh.", self.model_path)
            return False
