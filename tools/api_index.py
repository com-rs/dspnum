#!/usr/bin/env python3
"""The index of the public API: every public item of the Rust crates, with its
signature and the first line of its documentation, in `docs/API.md`.

The index is the inventory to read before adding a function, so that a prototype that
exists is reused instead of written again. `just api-index` regenerates it; CI checks
that it is up to date (`--check`); `--duplicates` lists the names (of functions
and of types) defined in more than one module, the candidates for a shared helper, and `--duplicates --check` fails on such
a name that `docs/api-duplicates.txt` does not accept.

The Rust parser is deliberately simple (line-based): it understands the style of this
repository (one item per `pub` line, `///` documentation above it, the test module
`#[cfg(test)] mod … {` closing the public part of a file), not the whole Rust grammar.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

from _common import ROOT, fail, write_or_check

OUTPUT = ROOT / "docs" / "API.md"
ACCEPTED = ROOT / "docs" / "api-duplicates.txt"
RUST_ITEM = re.compile(
    r"^(?P<indent>\s*)pub\s+"
    r"(?P<kind>(?:const\s+|async\s+|unsafe\s+)?fn|struct|enum|trait|type|const|static)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
RUST_IMPL = re.compile(
    r"^impl(?:<[^>]*>)?\s+(?:(?P<trait>[A-Za-z0-9_:<>, ]+?)\s+for\s+)?(?P<type>[A-Za-z_][A-Za-z0-9_]*)"
)


def rust_items(path: Path) -> list[tuple[str, str, str]]:
    """`(kind, signature, doc)` of the public items of a Rust file, methods prefixed by
    their type (`Fft::forward`); the private items of `impl` blocks of public types
    are left out, and so are an item compiled for the tests only and everything after the
    test module (`#[cfg(test)] mod … {`)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    impl_type: str | None = None
    impl_indent = 0
    doc: list[str] = []
    skip_item = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#[cfg(test)]"):
            # the test module that closes the file ends its public part; a single item
            # compiled for the tests (a helper, `mod tests;`) is left out, and the items
            # after it are read
            following = next(
                (x.strip() for x in lines[i + 1 :] if x.strip() and not x.strip().startswith("#[")),
                "",
            )
            if re.match(r"(pub(\([a-z]+\))?\s+)?mod\s+\w+\s*\{", following):
                break
            skip_item = True
            continue
        if stripped.startswith("///"):
            doc.append(stripped[3:].strip())
            continue
        if stripped.startswith("//!") or stripped.startswith("#["):
            continue
        if skip_item:
            skip_item = False
            doc = []
            continue
        if m := RUST_IMPL.match(line):
            impl_type = m.group("type")
            impl_indent = len(line) - len(line.lstrip())
            doc = []
            continue
        if impl_type and stripped == "}" and len(line) - len(line.lstrip()) == impl_indent:
            impl_type = None
            doc = []
            continue
        m = RUST_ITEM.match(line)
        if not m:
            if stripped and not stripped.startswith("//"):
                doc = []
            continue
        kind, name = m.group("kind"), m.group("name")
        # the signature: the lines up to the body or the semicolon
        sig_lines = []
        for j in range(i, min(i + 12, len(lines))):
            s = lines[j].strip()
            sig_lines.append(s)
            if s.endswith("{") or s.endswith(";") or s.endswith("}"):
                break
        sig = " ".join(sig_lines)
        sig = re.sub(r"\s+", " ", sig)
        sig = re.sub(r"\s*\{$", "", sig).rstrip(";").strip()
        sig = re.sub(r"^pub\s+", "", sig)
        sig = re.sub(r"\s*where .*$", "", sig)
        if len(sig) > 160:  # a long constant or array: the name is what matters
            sig = sig[:157].rstrip() + "…"
        if kind.endswith("fn") and impl_type:
            sig = sig.replace(f"fn {name}", f"fn {impl_type}::{name}", 1)
            name = f"{impl_type}::{name}"
        first = doc[0] if doc else ""
        out.append((kind.split()[-1], sig, first))
        doc = []
    return out


def collect() -> dict[str, dict[str, list[tuple[str, str, str]]]]:
    """`{crate: {file: items}}`, in path order."""
    index: dict[str, dict[str, list[tuple[str, str, str]]]] = defaultdict(dict)
    for crate in sorted((ROOT / "crates").iterdir()):
        src = crate / "src"
        if not src.is_dir():
            continue
        for f in sorted(src.rglob("*.rs")):
            if f.parent.name == "bin":
                continue
            items = rust_items(f)
            if items:
                index[crate.name][str(f.relative_to(crate))] = items
    return index


def render(index) -> str:
    lines = [
        "# Index of the public API",
        "",
        "Generated by `tools/api_index.py` (`just api-index`); CI checks that it is up to date.",
        "One line per public item: its signature and the first line of its documentation.",
        "**Read it before adding a function**: a prototype that exists is reused, or moved",
        "one layer down, instead of written again (`docs/ARCHITECTURE.md`, placement).",
        "",
    ]
    total = 0
    for crate, files in index.items():
        n = sum(len(v) for v in files.values())
        total += n
        lines += [f"## {crate} ({n} items)", ""]
        for path, items in files.items():
            lines += [f"### `{path}`", ""]
            for _kind, sig, doc in items:
                sig = sig.replace("`", "")
                lines.append(f"- `{sig}`" + (f" — {doc}" if doc else ""))
            lines.append("")
    lines.insert(6, f"{total} items.")
    lines.insert(7, "")
    return "\n".join(lines) + "\n"


# The names of a function that are an interface, not a copy, whatever the module
COMMON_VERBS = {
    "new", "default", "fmt", "from", "len", "is_empty", "__init__", "build", "parse",
    "apply", "name", "iter", "get", "set", "clone", "with", "into",
}  # fmt: skip
# The kinds of item compared: the functions, and the types (structs, enums, traits and
# aliases).
FUNCTIONS = {"fn"}
TYPES = {"struct", "enum", "trait", "type"}
ITEM_NAME = re.compile(r"(?:(?:async\s+)?fn|struct|enum|trait|type)\s+([A-Za-z0-9_:]+)")


def duplicates(index) -> list[tuple[str, list[str]]]:
    """Names defined in more than one module, with the places: the functions (methods
    by their last component), and the types (structs, enums, traits, aliases); a type
    never meets a function (`Window` and `window`)."""
    where: dict[str, list[str]] = defaultdict(list)
    types: dict[str, list[str]] = defaultdict(list)
    for crate, files in index.items():
        for path, items in files.items():
            for kind, sig, _ in items:
                m = ITEM_NAME.match(sig)
                if not m:
                    continue
                if kind in FUNCTIONS:
                    name = m.group(1).split("::")[-1]
                    if name not in COMMON_VERBS:
                        where[name].append(f"{crate}:{path}")
                elif kind in TYPES:
                    types[m.group(1)].append(f"{crate}:{path}")
    found = [(n, p) for n, p in where.items() if len(set(p)) > 1]
    found += [(n, p) for n, p in types.items() if len(set(p)) > 1]
    return sorted(found)


def accepted_duplicates() -> dict[str, int]:
    """`{name: modules}` of docs/api-duplicates.txt: one name per line, then the number
    of modules that may define it, then `#` and the reason."""
    accepted: dict[str, int] = {}
    for number, line in enumerate(ACCEPTED.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split("#")[0].split()
        if not fields:
            continue
        if len(fields) != 2 or not fields[1].isdigit() or int(fields[1]) < 2:
            raise SystemExit(f"{ACCEPTED.name}:{number}: expected `name modules  # reason`")
        accepted[fields[0]] = int(fields[1])
    return accepted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="fail when docs/API.md is out of date")
    ap.add_argument(
        "--duplicates", action="store_true", help="list the names defined in several modules"
    )
    a = ap.parse_args()
    index = collect()
    if a.duplicates:
        found = duplicates(index)
        if not a.check:
            for name, places in found:
                print(f"{name}: {', '.join(sorted(set(places)))}")
            return 0
        accepted = accepted_duplicates()
        counts = {n: len(set(p)) for n, p in found}
        new = [f"{n}: {', '.join(sorted(set(p)))}" for n, p in found if n not in accepted]
        more = [
            f"{n} ({counts[n]} modules, {accepted[n]} accepted): {', '.join(sorted(set(p)))}"
            for n, p in found
            if n in accepted and counts[n] > accepted[n]
        ]
        fewer = sorted(
            f"{n}: {counts.get(n, 1)} (listed {k})"
            for n, k in accepted.items()
            if counts.get(n, 1) < k
        )
        status = 0
        if new or more:
            status = fail(
                "names defined in several modules that docs/api-duplicates.txt does not accept "
                "(factor them, or add them, or raise their count, with the reason they are "
                "not copies):",
                new + more,
            )
        if fewer:
            status = fail(
                "names of docs/api-duplicates.txt defined in fewer modules than listed (lower "
                "the count, or remove the name when it is defined once):",
                fewer,
            )
        return status
    return write_or_check(OUTPUT, render(index), a.check, fix="`just api-index`")


if __name__ == "__main__":
    sys.exit(main())
