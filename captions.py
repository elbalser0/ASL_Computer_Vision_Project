from __future__ import annotations      # allow newer type hints

from dataclasses import dataclass       # simple data classes

from interface import Prediction    # model guess class


# Timing and score settings for captions

@dataclass                              # settings you can change
class CaptionConfig:                    # caption rule settings
    min_conf: float = 0.70              # lowest static score
    hold_ms: int = 600                  # hold time to add
    release_ms: int = 300               # pause to unlock letter
    motion_min_conf: float = 0.60       # lowest motion score
    motion_cooldown_ms: int = 500       # ignore static after motion
    space_ms: int = 1500                # no hand adds space
    max_chars: int = 60                 # longest shown caption


# Builds caption text from guesses

class CaptionBuilder:                                                   # turns guesses into text
    def __init__(self, config: CaptionConfig | None = None) -> None:    # set starting state
        self.cfg = config or CaptionConfig()                            # use given settings
        self.text = ""                                                  # caption so far
        self._candidate: str | None = None                              # letter being held
        self._candidate_since: int | None = None                        # when hold started
        self._locked: str | None = None                                 # last added letter
        self._last_active_ms: int | None = None                         # last confident frame time
        self._last_hand_ms: int | None = None                           # last time hand seen
        self._motion_block_until = -1                                   # static blocked until here
        self._space_done = True                                         # space already added
        self._motion_held: str | None = None                            # motion letter already added

    # Main update called every frame

    def update(self, pred: Prediction | None, hand_present: bool, now_ms: int) -> str | None:       # one frame step
        if hand_present:                                                                            # hand is visible
            self._last_hand_ms = now_ms                                                             # remember hand time

        if pred is not None and pred.source == "manual":    # typed from keyboard
            self._reset_candidate()                         # forget held letter
            self._locked = None                             # unlock any letter
            return self._append(pred.letter)                # add right away

        if pred is None or pred.source != "motion":                                 # motion event over
            self._motion_held = None                                                # allow the next one

        if pred is not None and pred.source == "motion":                            # J or Z event
            if pred.confidence >= self.cfg.motion_min_conf:                         # score high enough
                if pred.letter == self._motion_held:                                # same event, still latched
                    self._last_active_ms = now_ms                                   # keep static blocked
                    return None                                                     # do not add it again
                self._motion_held = pred.letter                                     # remember this event
                self._reset_candidate()                                             # forget held letter
                self._locked = None                                                 # unlock any letter
                self._motion_block_until = now_ms + self.cfg.motion_cooldown_ms     # pause static guesses
                self._last_active_ms = now_ms                                       # mark active time
                return self._append(pred.letter)                                    # add right away
            pred = None                                                             # weak motion is ignored

        confident = (                                   # is this frame usable
            hand_present                                # hand must be visible
            and pred is not None                        # need a guess
            and pred.confidence >= self.cfg.min_conf    # score high enough
            and now_ms >= self._motion_block_until      # not in motion pause
        )

        if not confident:                                                           # nothing usable this frame
            gap_ref = self._last_active_ms                                          # last good frame time
            if gap_ref is not None and now_ms - gap_ref >= self.cfg.release_ms:     # long enough pause
                self._locked = None                                                 # allow same letter again
                self._reset_candidate()                                             # forget held letter
            if (                                                                    # check for word gap
                not hand_present                                                    # hand is gone
                and not self._space_done                                            # no space yet
                and self._last_hand_ms is not None                                  # hand was seen before
                and now_ms - self._last_hand_ms >= self.cfg.space_ms                # gone long enough
            ):
                self._space_done = True     # only one space
                self.text += " "            # add the space
                return " "                  # report the space
            return None                     # nothing was added

        assert pred is not None             # guess must exist here
        self._last_active_ms = now_ms       # mark active time
        letter = pred.letter                # current guessed letter

        if letter == self._locked:      # same letter still held
            self._reset_candidate()     # do not repeat
            return None                 # nothing was added

        if letter != self._candidate:           # new letter appears
            self._candidate = letter            # start holding it
            self._candidate_since = now_ms      # start hold timer
            return None                         # wait for hold

        assert self._candidate_since is not None                    # timer must exist
        if now_ms - self._candidate_since >= self.cfg.hold_ms:      # held long enough
            self._locked = letter                                   # block repeats of letter
            self._reset_candidate()                                 # clear hold state
            return self._append(letter)                             # add the letter
        return None                                                 # still holding the letter

    # Keyboard controls used in demo

    def backspace(self) -> None:        # remove last character
        self.text = self.text[:-1]      # drop last character

    def add_space(self) -> None:                            # add space by hand
        if self.text and not self.text.endswith(" "):       # avoid double spaces
            self.text += " "                                # add the space
        self._space_done = True                             # mark space added

    def clear(self) -> None:        # wipe whole caption
        self.text = ""              # empty the text
        self._locked = None         # unlock any letter
        self._reset_candidate()     # forget held letter
        self._space_done = True     # no space needed

    # Helpers for drawing the screen

    def pending(self, now_ms: int) -> tuple[str | None, float]:                                     # hold progress info
        if self._candidate is None or self._candidate_since is None:                                # nothing being held
            return None, 0.0                                                                        # no progress to show
        return self._candidate, min(1.0, (now_ms - self._candidate_since) / self.cfg.hold_ms)       # letter and progress

    def display_text(self) -> str:                                                              # text to show
        t = self.text                                                                           # get the full caption
        return t if len(t) <= self.cfg.max_chars else "..." + t[-(self.cfg.max_chars - 3):]     # keep the end

    # Small internal helper methods here

    def _append(self, s: str) -> str:       # add to caption
        self.text += s                      # add the text
        self._space_done = False            # space allowed later
        return s                            # report what was added

    def _reset_candidate(self) -> None:     # clear hold state
        self._candidate = None              # no held letter
        self._candidate_since = None        # no hold timer
