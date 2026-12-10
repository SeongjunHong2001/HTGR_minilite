"""Run one team's S2 scram-time cases from their prepared input decks."""

import argparse
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
DECKS = Path("scenarios/s2-scram/decks")
OUTPUT = Path("output/s2-scram")
GROUPS = {"A": (42, 72), "B": (47, 67), "C": (52, 62), "D": (57,)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=str.upper, choices=GROUPS)
    parser.add_argument("--dry-run", action="store_true", help="print the run commands and exit")
    args = parser.parse_args()

    for time in GROUPS[args.group]:
        sample = f"scram-{time:03d}s"
        deck = DECKS / f"{sample}.inp"
        if not (REPO / deck).is_file():
            parser.error(f"input deck not found: {deck.as_posix()}")
        command = [
            "-m", "htgr_lite", "s2", "--deck", deck.as_posix(),
            "--dt", "0.1", "--end", "360000", "--save-interval", "10",
            "--output", (OUTPUT / sample).as_posix(),
        ]
        print("python " + " ".join(command), flush=True)
        if not args.dry_run:
            result = subprocess.run([sys.executable, *command], cwd=REPO)
            if result.returncode:
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
