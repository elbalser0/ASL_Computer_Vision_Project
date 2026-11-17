"""Official label set. Everyone imports from here -- never hard-code letters elsewhere."""

LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# J and Z need movement, so they come from the motion path only.
MOTION_LETTERS: frozenset[str] = frozenset({"J", "Z"})
STATIC_LETTERS: tuple[str, ...] = tuple(l for l in LETTERS if l not in MOTION_LETTERS)

assert len(STATIC_LETTERS) == 24

# Integer ids for model training (Daniel/Mason): index in STATIC_LETTERS.
STATIC_LABEL_TO_ID = {l: i for i, l in enumerate(STATIC_LETTERS)}
STATIC_ID_TO_LABEL = {i: l for l, i in STATIC_LABEL_TO_ID.items()}


def is_valid_letter(letter: str) -> bool:
    return letter in LETTERS
