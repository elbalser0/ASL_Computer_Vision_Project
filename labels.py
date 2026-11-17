# Letter lists shared by whole team

LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")                              # all 26 letters
MOTION_LETTERS: frozenset[str] = frozenset({"J", "Z"})                                      # letters that need motion
STATIC_LETTERS: tuple[str, ...] = tuple(l for l in LETTERS if l not in MOTION_LETTERS)      # other 24 letters

assert len(STATIC_LETTERS) == 24    # make sure count is right

# Number ids used for model training

STATIC_LABEL_TO_ID = {l: i for i, l in enumerate(STATIC_LETTERS)}       # letter to number
STATIC_ID_TO_LABEL = {i: l for l, i in STATIC_LABEL_TO_ID.items()}      # number to letter


# Simple check for a valid letter

def is_valid_letter(letter: str) -> bool:       # check one letter
    return letter in LETTERS                    # true if known letter
