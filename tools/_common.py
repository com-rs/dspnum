"""What the scripts of `tools/` share: the root of the repository, and writing or
checking a generated file.

The scripts run as `python tools/<script>.py`, which puts `tools/` on the import path
(`from _common import ROOT`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TextIO

ROOT = Path(__file__).resolve().parents[1]


def stale(path: Path, text: str) -> bool:
    """Whether the generated file `path` is missing or differs from `text`."""
    return not path.exists() or path.read_text(encoding="utf-8") != text


def write(path: Path, text: str, message: str = "written {path}") -> None:
    """Write the generated file and say so (`message` with the relative `{path}`)."""
    path.write_text(text, encoding="utf-8")
    print(message.format(path=path.relative_to(ROOT)))


def write_or_check(
    path: Path,
    text: str,
    check: bool,
    *,
    fix: str,
    written: str = "written {path}",
    up_to_date: bool = False,
    stream: TextIO | None = None,
) -> int:
    """The exit status of a generator: with `check`, 1 (and the command `fix` that
    regenerates it, on `stream`, stderr by default) when `path` is out of date, 0
    otherwise (saying so with `up_to_date`); without, writes `text` to `path`."""
    rel = path.relative_to(ROOT)
    if check:
        if stale(path, text):
            print(f"{rel} is out of date: run {fix}", file=stream or sys.stderr)
            return 1
        if up_to_date:
            print(f"{rel} is up to date")
        return 0
    write(path, text, written)
    return 0


def fail(header: str, items: list) -> int:
    """Print `header` and one indented line per item on stderr; the exit status 1."""
    print(header, *items, sep="\n  ", file=sys.stderr)
    return 1
