#!/usr/bin/env python3
"""Blood-bar calibration tool.

Run this while the game is running to discover the correct pixel-value
ranges for health detection.  Press **q** in the preview window to quit.
"""

from __future__ import annotations

import time
from collections import Counter

import cv2
import numpy as np

from ppo_play_blood.config import Config
from ppo_play_blood.env.screen import capture_region


def _sample_row_stats(region_name: str, region):
    """Capture a region once and print the B-channel histogram of row 10."""
    img = capture_region(region)
    if img.shape[0] <= 10:
        print(f"  {region_name}: image too small ({img.shape}), skipping.")
        return

    row = img[10]                     # shape (W, 3)
    b_vals = row[:, 0].astype(int)    # B-channel only

    print(f"\n{'='*50}")
    print(f"  {region_name}  —  region=({region.left}, {region.top}, {region.width}, {region.height})")
    print(f"  Image shape: {img.shape}")
    print(f"  B-channel min={b_vals.min()}  max={b_vals.max()}  mean={b_vals.mean():.1f}")
    print(f"\n  Top-20 B-channel values (count):")
    for val, cnt in Counter(b_vals).most_common(20):
        bar = "█" * min(cnt // 5, 40)
        print(f"    {val:4d}  {bar}  {cnt}")


def live_preview(region, label: str):
    """Show a live OpenCV preview of the region with B-value overlay."""
    print(f"\n[Live preview] {label} — press **q** in the window to stop.\n")
    last = time.time()

    while True:
        img = capture_region(region)
        row = img[10]
        b_vals = row[:, 0].astype(int)

        # Annotate the image with the B-value at column 30
        cv2.putText(img, f"B[10,30]={b_vals[30]:3d}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

        cv2.imshow(label, img)
        elapsed = time.time() - last
        print(f"  B[10,30]={b_vals[30]:3d}  |  unique B values: "
              f"{np.unique(b_vals).size:3d}  |  {elapsed:.3f}s", end="\r")
        last = time.time()

        if cv2.waitKey(5) & 0xFF == ord("q"):
            break

    cv2.destroyWindow(label)


def main():
    cfg = Config()

    print("=" * 50)
    print("  Blood-bar Calibration Tool")
    print("=" * 50)
    print("\nMake sure the game window is open and visible.")
    input("Press Enter when ready …")

    # 1. Snapshot analysis
    print("\n── Snapshot analysis ──\n")
    _sample_row_stats("Self blood bar", cfg.env.self_blood_region)
    _sample_row_stats("Enemy blood bar", cfg.env.enemy_blood_region)

    print(f"\n── Current config ──")
    print(f"  scan_row       = {cfg.blood.scan_row}")
    print(f"  channel        = {cfg.blood.channel}  (0=B, 1=G, 2=R)")
    print(f"  double_hp_range= {cfg.blood.double_hp_range}")
    print(f"  single_hp_value= {cfg.blood.single_hp_value}")
    print(f"  max_health     = {cfg.blood.max_health}")

    # 2. Live preview
    print("\n\n── Live preview (10 seconds each) ──\n")

    print(">>> Self blood bar (press 'q' to skip)")
    live_preview(cfg.env.self_blood_region, "Self HP")

    print("\n>>> Enemy blood bar (press 'q' to skip)")
    live_preview(cfg.env.enemy_blood_region, "Enemy HP")

    print("\n\nDone.  Update config.py if the pixel ranges need adjustment.")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
