"""Keyboard-control bindings — maps action indices → pyautogui key-presses."""

from __future__ import annotations

from dataclasses import dataclass

import pyautogui


@dataclass(frozen=True)
class ActionDef:
    """Description of one discrete action."""
    index: int
    key: str | None       # None = do nothing
    label: str


# Each entry: (key, description)
_RAW_ACTIONS: list[tuple[str | None, str]] = [
    (None,  "无操作"),
    ("J",   "攻击"),
    ("K",   "跳跃"),
    ("S",   "防御"),
    ("L",   "闪避"),
    ("D",   "右移"),
    ("A",   "左移"),
    ("O",   "召唤同伴"),
    ("K",   "跳跃 (重复)"),
    ("U",   "远程攻击"),
]

# Build public lists ──────────────────────────────────────────────────

ACTIONS: list[ActionDef] = [
    ActionDef(i, key, label) for i, (key, label) in enumerate(_RAW_ACTIONS)
]
ACTION_MAP: dict[int, ActionDef] = {a.index: a for a in ACTIONS}
N_ACTIONS = len(ACTIONS)


def execute(action_index: int) -> None:
    """Press the key corresponding to *action_index*."""
    action = ACTION_MAP.get(action_index)
    if action is None or action.key is None:
        return
    pyautogui.press(action.key)
