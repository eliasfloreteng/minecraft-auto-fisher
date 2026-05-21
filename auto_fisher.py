"""
Minecraft auto-fisher.

Watches the screen for the 'Fishing Bobber splashes' subtitle. When detected,
right-clicks once to reel in and right-clicks again to recast.

Requirements:
    pip install opencv-python mss numpy pyautogui

Usage:
    1. In Minecraft: enable subtitles (Options > Music & Sounds > Show Subtitles).
    2. Hold a fishing rod and aim at water.
    3. Run this script, then alt-tab to Minecraft within 3 seconds.
    4. Press Ctrl+C in the console to stop.
"""

import time
import sys
import os

import cv2
import numpy as np
import mss
import pyautogui

TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "2026-05-21_15.41.55.png")
MATCH_THRESHOLD = 0.75       # how confident the match must be (0..1)
POLL_INTERVAL = 0.05         # seconds between screen checks
COOLDOWN = 2.5               # seconds to wait after a catch before watching again
RECAST_DELAY = 0.8           # seconds between reel-in and recast clicks

pyautogui.FAILSAFE = True    # slam mouse to a corner to abort


def load_template(path: str) -> np.ndarray:
    """Load the subtitle template as grayscale, using alpha channel as a mask
    if present so transparent pixels don't poison the match."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Could not read template image: {path}")

    if img.shape[-1] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = (alpha > 0).astype(np.uint8) * 255
        return gray, mask

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return gray, None


def grab_screen_gray(sct: mss.mss) -> np.ndarray:
    shot = sct.grab(sct.monitors[1])  # primary monitor
    frame = np.array(shot)            # BGRA
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)


def find_template(screen: np.ndarray, template: np.ndarray, mask) -> float:
    if template.shape[0] > screen.shape[0] or template.shape[1] > screen.shape[1]:
        return 0.0
    result = cv2.matchTemplate(screen, template, cv2.TM_CCORR_NORMED, mask=mask)
    _, max_val, _, _ = cv2.minMaxLoc(result)
    return float(max_val)


def reel_and_recast() -> None:
    pyautogui.rightClick()      # reel in
    time.sleep(RECAST_DELAY)
    pyautogui.rightClick()      # cast again


def main() -> None:
    template, mask = load_template(TEMPLATE_PATH)
    print(f"Loaded template {template.shape[1]}x{template.shape[0]} px.")
    print("Switch to Minecraft now — starting in 3 seconds.")
    time.sleep(3)
    print("Watching... press Ctrl+C to stop.")

    with mss.mss() as sct:
        while True:
            screen = grab_screen_gray(sct)
            score = find_template(screen, template, mask)
            if score >= MATCH_THRESHOLD:
                print(f"Splash detected (score={score:.3f}) — reeling in.")
                reel_and_recast()
                time.sleep(COOLDOWN)
            else:
                time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
