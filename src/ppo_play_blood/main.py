"""PPO training loop — entry point for ``python -m ppo_play_blood``."""

from __future__ import annotations

import logging

import numpy as np
import torch

from ppo_play_blood.config import Config
from ppo_play_blood.env import keyboard
from ppo_play_blood.env.game_env import GameEnv
from ppo_play_blood.agent.ppo import PPOAgent

log = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────

def _to_tensor(screen: np.ndarray, device: torch.device,
               height: int, width: int) -> torch.Tensor:
    """Convert (H, W) grayscale frame → (1, 1, H, W) tensor on *device*."""
    return torch.from_numpy(
        screen.reshape(1, 1, height, width)
    ).to(dtype=torch.float, device=device)


# ── entry point ─────────────────────────────────────────────────────

def main():
    cfg = Config()
    device = cfg.resolve_device()

    log.info("─" * 45)
    log.info("  PPO Play Blood")
    log.info("  Device : %s", device)
    log.info("  Actions: %d  (%s)", keyboard.N_ACTIONS,
             ", ".join(a.label for a in keyboard.ACTIONS))
    log.info("  Shape  : %s", cfg.input_shape())
    log.info("  PPO    : steps=%d  epochs=%d  batch=%d  lr=%.0e",
             cfg.ppo.n_steps, cfg.ppo.n_epochs,
             cfg.ppo.batch_size, cfg.ppo.learning_rate)
    log.info("─" * 45)

    # ── Agent ────────────────────────────────────────────────────
    agent = PPOAgent(
        cfg=cfg.ppo,
        device=device,
        input_shape=cfg.input_shape(),
        n_actions=keyboard.N_ACTIONS,
        model_path=cfg.training.model_path,
    )
    agent.load()

    # ── Environment ──────────────────────────────────────────────
    env = GameEnv(cfg)

    # ── Training state ───────────────────────────────────────────
    screen = env.reset()
    state = _to_tensor(screen, device, cfg.env.input_height, cfg.env.input_width)

    episode = 0
    update_count = 0
    ep_reward = 0.0
    ep_steps = 0

    emergency = False

    # ── Main loop ────────────────────────────────────────────────
    while episode < cfg.training.episodes:
        if emergency:
            log.warning("Emergency break triggered — exiting.")
            break

        # ── Collect trajectory ───────────────────────────────────
        for _ in range(cfg.ppo.n_steps):
            action, log_prob, value = agent.act(state, training=True)
            result = env.step(action)

            next_screen = _to_tensor(
                result.next_state, device,
                cfg.env.input_height, cfg.env.input_width,
            )

            agent.store(state, action, log_prob,
                        result.reward, result.done, value)

            state = next_screen
            ep_reward += result.reward
            ep_steps += 1

            if result.emergence_break:
                agent.save()
                emergency = True
                break

            if result.done:
                log.info("Episode %4d  |  reward %6.1f  |  steps %4d",
                         episode, ep_reward, ep_steps)
                episode += 1
                ep_reward = 0.0
                ep_steps = 0

                if episode >= cfg.training.episodes:
                    break

                env.restart_game()
                screen = env.reset()
                state = _to_tensor(screen, device,
                                   cfg.env.input_height, cfg.env.input_width)

        if emergency or episode >= cfg.training.episodes:
            break

        # ── PPO update ───────────────────────────────────────────
        metrics = agent.learn(state)
        if metrics is not None:
            update_count += 1
            log.info(
                "Update %4d  |  p_loss %7.4f  v_loss %7.4f  "
                "entropy %6.4f  kl %.4f  clip %.2f",
                update_count,
                metrics.policy_loss, metrics.value_loss,
                metrics.entropy, metrics.approx_kl, metrics.clip_frac,
            )

            if update_count % cfg.training.save_interval == 0:
                agent.save()

    # ── Done ─────────────────────────────────────────────────────
    agent.save()
    log.info("Training finished.  Episodes: %d  Updates: %d",
             episode, update_count)


if __name__ == "__main__":
    main()
