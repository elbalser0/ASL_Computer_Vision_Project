"""Caption builder: turns a noisy per-frame prediction stream into caption text.

Append rules (also in docs/INTERFACE.md, and what we report on the slides):
  * Static letter: appended once the SAME letter has been predicted with
    confidence >= min_conf continuously for hold_ms.
  * No repeats from one held pose: after appending X, X is locked until the hand is
    released (no hand / no confident prediction for release_ms) or a different
    letter gets appended. Double letters (HELLO) = sign L, drop/relax, sign L again.
  * Motion letter (J/Z): appended immediately on the gesture event, then static
    output is ignored for motion_cooldown_ms (the hand ends in an I/D-like pose).
  * Word gap: no hand for space_ms after a letter appends one space.
"""
from __future__ import annotations

from dataclasses import dataclass

from .interface import Prediction


@dataclass
class CaptionConfig:
    min_conf: float = 0.70
    hold_ms: int = 600
    release_ms: int = 300
    motion_min_conf: float = 0.60
    motion_cooldown_ms: int = 500
    space_ms: int = 1500
    max_chars: int = 60  # display keeps the tail


class CaptionBuilder:
    def __init__(self, config: CaptionConfig | None = None) -> None:
        self.cfg = config or CaptionConfig()
        self.text = ""
        self._candidate: str | None = None
        self._candidate_since: int | None = None
        self._locked: str | None = None
        self._last_active_ms: int | None = None  # last frame with hand + confident pred
        self._last_hand_ms: int | None = None
        self._motion_block_until = -1
        self._space_done = True

    # ---- per-frame update -------------------------------------------------
    def update(self, pred: Prediction | None, hand_present: bool, now_ms: int) -> str | None:
        """Feed one frame. Returns the string appended this frame ('' never), or None."""
        if hand_present:
            self._last_hand_ms = now_ms

        # Manual (keyboard demo) input: immediate append, no hold.
        if pred is not None and pred.source == "manual":
            self._reset_candidate()
            self._locked = None
            return self._append(pred.letter)

        # Motion events: immediate append.
        if pred is not None and pred.source == "motion":
            if pred.confidence >= self.cfg.motion_min_conf:
                self._reset_candidate()
                self._locked = None
                self._motion_block_until = now_ms + self.cfg.motion_cooldown_ms
                self._last_active_ms = now_ms
                return self._append(pred.letter)
            pred = None

        confident = (
            hand_present
            and pred is not None
            and pred.confidence >= self.cfg.min_conf
            and now_ms >= self._motion_block_until
        )

        if not confident:
            # Release lock after a short gap.
            gap_ref = self._last_active_ms
            if gap_ref is not None and now_ms - gap_ref >= self.cfg.release_ms:
                self._locked = None
                self._reset_candidate()
            # Word gap -> space.
            if (
                not hand_present
                and not self._space_done
                and self._last_hand_ms is not None
                and now_ms - self._last_hand_ms >= self.cfg.space_ms
            ):
                self._space_done = True
                self.text += " "
                return " "
            return None

        assert pred is not None
        self._last_active_ms = now_ms
        letter = pred.letter

        if letter == self._locked:
            self._reset_candidate()
            return None

        if letter != self._candidate:
            self._candidate = letter
            self._candidate_since = now_ms
            return None

        assert self._candidate_since is not None
        if now_ms - self._candidate_since >= self.cfg.hold_ms:
            self._locked = letter
            self._reset_candidate()
            return self._append(letter)
        return None

    # ---- manual controls (keyboard in demo) ------------------------------
    def backspace(self) -> None:
        self.text = self.text[:-1]

    def add_space(self) -> None:
        if self.text and not self.text.endswith(" "):
            self.text += " "
        self._space_done = True

    def clear(self) -> None:
        self.text = ""
        self._locked = None
        self._reset_candidate()
        self._space_done = True

    # ---- display helpers -------------------------------------------------
    def pending(self, now_ms: int) -> tuple[str | None, float]:
        """Letter currently being held and hold progress 0..1 (for the progress bar)."""
        if self._candidate is None or self._candidate_since is None:
            return None, 0.0
        return self._candidate, min(1.0, (now_ms - self._candidate_since) / self.cfg.hold_ms)

    def display_text(self) -> str:
        t = self.text
        return t if len(t) <= self.cfg.max_chars else "..." + t[-(self.cfg.max_chars - 3):]

    # ---- internals ---------------------------------------------------------
    def _append(self, s: str) -> str:
        self.text += s
        self._space_done = False
        return s

    def _reset_candidate(self) -> None:
        self._candidate = None
        self._candidate_since = None
