"""Navigation rules for the game timeline in the Joseki Tree view.

Kept free of any GUI code so the rules can be tested on their own: which turn the slider lands on,
what the W / S / A / D keys do, and how a held key repeats.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

NAV_KEYS = ("w", "s", "a", "d")
NAV_HOLD_DELAY_SEC = 0.25  # how long a navigation key must be held before it starts repeating
NAV_REPEAT_SEC = 0.03  # pace once it repeats (the same for all four keys)
SHIFT_GAME_STEP = 10  # Shift + W / S moves this many turns


def snap_to_joseki_turn(turn: int, eligible: Sequence[int]) -> int:
    """Turn the slider should land on when `turn` is clicked or dragged over.

    Inside the stretch where the pattern fits, a turn where the other colour is to move snaps to the
    neighbouring turn the joseki applies to, so the bare position after the opponent's move is never
    shown. Turns outside the stretch are left alone.
    """
    if not eligible or turn in eligible:
        return turn
    near = min(eligible, key=lambda t: (abs(t - turn), t))
    if abs(near - turn) <= 1 and min(eligible) - 1 <= turn <= max(eligible) + 1:
        return near
    return turn


def viable_turns(status: Dict[int, str]) -> List[int]:
    """Turns where the line works, in game order."""
    return sorted(t for t, v in status.items() if v == "ok")


def next_viable_turn(viable: Iterable[int], shown_turn: int, delta: int) -> Optional[int]:
    """Next (`delta > 0`) or previous viable turn from `shown_turn`, wrapping around at the ends."""
    oks = sorted(viable)
    if not oks:
        return None
    if delta > 0:
        return next((t for t in oks if t > shown_turn), oks[0])
    return next((t for t in reversed(oks) if t < shown_turn), oks[-1])


def nav_action(key: str, shift: bool = False) -> Optional[Tuple[str, int]]:
    """What a navigation key does: `("game", turns)` or `("viable", direction)`.

    W / S step forward / back through the game; A / D jump to the previous / next viable turn.
    """
    if key == "w":
        return ("game", SHIFT_GAME_STEP if shift else 1)
    if key == "s":
        return ("game", -(SHIFT_GAME_STEP if shift else 1))
    if key == "a":
        return ("viable", -1)
    if key == "d":
        return ("viable", 1)
    return None


class NavHold:
    """Tracks one held navigation key so it repeats on our own timer, not the keyboard's.

    The keyboard keeps sending key-down events while a key is held. Those are not steps: only the
    first press of a key is. They are used as a heartbeat, so if a key-up is ever missed (the window
    lost focus, say) the repeat stops by itself once the heartbeat goes quiet.
    """

    STALE_AFTER_SEC = 1.5  # the heartbeat is only checked once a key has been held this long
    HEARTBEAT_GAP_SEC = 0.75  # no key-down for this long means the key is no longer held

    def __init__(self) -> None:
        self.key: Optional[str] = None
        self.started: float = 0.0
        self.last_seen: float = 0.0

    def key_down(self, key: str, now: float) -> bool:
        """Record a key-down event. True when it is a new press (take a step and start repeating)."""
        self.last_seen = now
        if self.key == key:
            return False
        self.key = key
        self.started = now
        return True

    def key_up(self, key: str) -> bool:
        """True when `key` was the held key (stop repeating)."""
        if self.key is not None and key == self.key:
            self.key = None
            return True
        return False

    def release(self) -> None:
        self.key = None

    def should_repeat(self, now: float) -> bool:
        """Called on every repeat tick: False once nothing is held or the key-up was evidently missed."""
        if self.key is None:
            return False
        if now - self.started > self.STALE_AFTER_SEC and now - self.last_seen > self.HEARTBEAT_GAP_SEC:
            self.key = None
            return False
        return True
