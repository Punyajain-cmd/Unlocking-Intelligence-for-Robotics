"""RoboLang package root (flat layout).

Safe for script usage; relative imports only when imported as a package.
"""
try:
    from .vla_model import VLAModel, ActionTokeniser  # type: ignore
except ImportError:
    try:
        from vla_model import VLAModel, ActionTokeniser  # type: ignore
    except ImportError:
        VLAModel = None  # type: ignore
        ActionTokeniser = None  # type: ignore

__all__ = ["VLAModel", "ActionTokeniser"]
