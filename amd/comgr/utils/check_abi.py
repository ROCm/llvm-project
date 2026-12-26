#!/usr/bin/env python3
"""Compare the exported Comgr ABI of two Linux shared libraries with libabigail."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def dump_abi(library: Path, output: Path) -> None:
    subprocess.run(
        ["abidw", "--exported-interfaces-only", "--out-file", output, library],
        check=True,
    )
    # Some versions of abidiff accept stripped inputs even with
    # --fail-no-debug-info. Require a declaration for every exported Comgr API.
    corpus = ET.parse(output)
    exports = {
        symbol.attrib["name"]
        for symbol in corpus.iterfind("elf-function-symbols/elf-symbol")
        if symbol.attrib["name"].startswith("amd_comgr_")
    }
    if not exports:
        raise ValueError(f"{library} has no exported Comgr APIs")
    declarations = {
        fn.attrib["name"]
        for fn in corpus.iter("function-decl")
        if "elf-symbol-id" in fn.attrib
    }
    missing = exports - declarations
    if missing:
        raise ValueError(
            f"{library} lacks debug information for {min(missing)} "
            f"({len(missing)} of {len(exports)} Comgr APIs affected). "
            "Use a RelWithDebInfo build."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        if args.baseline.samefile(args.candidate):
            parser.error("baseline and candidate must be different files")
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.xml"
            candidate = Path(directory) / "candidate.xml"
            dump_abi(args.baseline, baseline)
            dump_abi(args.candidate, candidate)
            return subprocess.run(
                ["abidiff", baseline, candidate], check=False
            ).returncode
    except (OSError, ValueError, ET.ParseError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
