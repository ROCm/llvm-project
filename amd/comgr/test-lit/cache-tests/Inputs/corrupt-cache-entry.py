# Part of Comgr, under the Apache License v2.0 with LLVM Exceptions.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Damage a cached unbundle result.")
    parser.add_argument("mode", choices=("bad-size", "truncate"))
    parser.add_argument("entry", type=Path)
    args = parser.parse_args()

    with args.entry.open("r+b") as entry:
        if args.mode == "bad-size":
            entry.seek(8)
            entry.write(b"\xff" * 4)
        else:
            entry.truncate(4)


if __name__ == "__main__":
    main()
