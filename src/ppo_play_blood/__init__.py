"""
ppo-play-blood — PPO agent learns to play a fighting game via screen capture.
"""

__version__ = "0.1.0"

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
