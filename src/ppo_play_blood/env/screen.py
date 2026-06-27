"""Screen capture utilities — wraps pyautogui + OpenCV."""

import cv2
import numpy as np
import pyautogui

from ppo_play_blood.config import ScreenRegion


def capture_region(region: ScreenRegion) -> np.ndarray:
    """Grab a rectangular region of the screen as a BGR image (H×W×3)."""
    screenshot = pyautogui.screenshot(region=(region.left, region.top,
                                              region.width, region.height))
    frame = np.array(screenshot)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def capture_region_gray(region: ScreenRegion) -> np.ndarray:
    """Grab a rectangular region as a grayscale image (H×W)."""
    return cv2.cvtColor(capture_region(region), cv2.COLOR_BGR2GRAY)
