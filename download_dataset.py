import sys
from contextlib import redirect_stdout
from pathlib import Path

import kagglehub


DATASET = "debashishsau/aslamerican-sign-language-aplhabet-dataset"


def main():
    dataset_dir = Path(__file__).resolve().parent / "data" / "asl_alphabet"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Send download messages to stderr so stdout contains only the training path.
    with redirect_stdout(sys.stderr):
        root = Path(
            kagglehub.dataset_download(DATASET, output_dir=str(dataset_dir))
        ).resolve()

    candidates = sorted(
        folder.parent
        for folder in root.rglob("A")
        if folder.is_dir()
        and (folder.parent / "B").is_dir()
        and (folder.parent / "C").is_dir()
    )

    if len(candidates) != 1:
        print(
            f"Expected one folder containing A, B, and C under {root}, "
            f"but found {len(candidates)}.",
            file=sys.stderr,
        )
        for candidate in candidates:
            print(candidate, file=sys.stderr)
        raise SystemExit(1)

    print(candidates[0])


if __name__ == "__main__":
    main()