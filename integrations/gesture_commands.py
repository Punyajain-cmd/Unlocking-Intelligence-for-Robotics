"""Map coarse hand gestures to RoboLang natural-language commands."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GestureCommand:
    gesture: str
    command: str
    notes: str = ""


# Stable mapping used when webcam MediaPipe stack is unavailable.
GESTURE_COMMANDS: dict[str, GestureCommand] = {
    "pointer": GestureCommand(
        "pointer",
        "Move the blue block to the right of the green cube.",
        "Aim / select",
    ),
    "pinch": GestureCommand(
        "pinch",
        "Pick up the red cube.",
        "Grasp",
    ),
    "pinch_hold": GestureCommand(
        "pinch_hold",
        "Pick up the red sphere and place it on the yellow platform.",
        "Pick-and-place",
    ),
    "fist": GestureCommand(
        "fist",
        "Push the cyan cylinder to the left side of the table.",
        "Push",
    ),
    "open": GestureCommand(
        "open",
        "Open the gripper and move home.",
        "Release / reset",
    ),
    "poke": GestureCommand(
        "poke",
        "Stack the orange cube on top of the purple block.",
        "Stack",
    ),
}


def list_gestures() -> list[str]:
    return sorted(GESTURE_COMMANDS)


def command_for_gesture(name: str) -> str:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in GESTURE_COMMANDS:
        known = ", ".join(list_gestures())
        raise KeyError(f"Unknown gesture {name!r}. Known: {known}")
    return GESTURE_COMMANDS[key].command
