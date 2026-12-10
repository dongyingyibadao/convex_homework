"""Restore the run-833 source from the course archive and verify it against its submission."""

import argparse
import os
from pathlib import Path

from speedrun.prepare import PUBLIC, ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="Local copy of upstream course log 115")
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/anvil-source")
    args = parser.parse_args()
    public = Path(os.environ.get("COURSE_PUBLIC_DIR", str(PUBLIC)))
    print(prepare(args.output, args.log, recipe_dir=Path(__file__).resolve().parent, public=public))


if __name__ == "__main__":
    main()
