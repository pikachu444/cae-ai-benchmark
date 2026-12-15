"""Discover the built-in examples in deterministic plan order."""
from .examples import EXAMPLES, register_example

__all__ = ["EXAMPLES", "register_example", "pilot_id"]


def pilot_id(code: str, corner: str) -> str:
    # Keep the original 42 kg E10 decks and results at their native paths.
    """Preserve the distinct revised E10 pilot identifiers."""
    return f"E10_rail_{corner}" if code == "E10" else f"{code}_{corner}"
