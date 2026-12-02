"""integrations package — bridges sibling CV / NLP folders into RoboLang."""
from .gesture_commands import GESTURE_COMMANDS, command_for_gesture, list_gestures
from .sibling_paths import describe, ensure_on_path

__all__ = [
    "GESTURE_COMMANDS",
    "command_for_gesture",
    "list_gestures",
    "describe",
    "ensure_on_path",
]
