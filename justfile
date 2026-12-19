# Development tasks of dspnum (https://github.com/casey/just).

# Windows runners of CI run the recipes with the bash of Git
set windows-shell := ["bash", "-cu"]

# The tests (doctests included)
test:
    cargo test

# The checks of CI, in its order: run them before declaring a task done (CI also runs
# `just deny` and the MSRV build). CI runs the three parts as they are, so that a check
# cannot differ between the two.
[doc('The checks of CI, in its order: run them before declaring a task done')]
check: check-rust check-tests check-tools

# Formatting, lints and the documentation (CI: job rust)
check-rust:
    cargo fmt --all --check
    cargo clippy --workspace --all-targets -- -D warnings
    RUSTDOCFLAGS="--html-in-header {{justfile_directory()}}/docs/katex-header.html -D warnings" cargo doc --workspace --no-deps
    for c in crates/*/; do cmp docs/katex-header.html "$c/katex-header.html" || exit 1; done

# The tests on every system (CI: job test)
check-tests:
    cargo test

# The scripts of tools/ and every generated file up to date (CI: job tools); a
# generated file out of date is rewritten by `just regen`
[doc('The scripts of tools/ and every generated file up to date (CI: job tools)')]
check-tools:
    python3 tools/published_files.py --check
    uvx ruff check tools
    uvx ruff format --check tools
    python3 tools/api_index.py --check
    python3 tools/api_index.py --duplicates --check
    python3 tools/correspondence.py --check

# Rewrite every generated file
regen: api-index correspondence

# The versions of NumPy and SciPy that the oracle files of tests/oracle/ are recorded with
numpy := "2.5.5"
scipy := "1.18.1"
# and of scikit-learn, the reference of the sparse solvers (ADR 0003)
sklearn := "1.10.0"

# Record the outputs of NumPy and SciPy into tests/oracle/ (every module, or those named);
# uv installs the pinned versions apart from any project environment
[doc('Record the outputs of NumPy and SciPy into tests/oracle/')]
oracle *modules:
    uv run --no-project --python 3.12 --with numpy=={{numpy}} --with scipy=={{scipy}} --with scikit-learn=={{sklearn}} python tools/record_oracle.py {{modules}}

# Regenerate docs/CORRESPONDENCE.md, every public function of dspnum and its NumPy or
# SciPy equivalent, from tests/oracle/correspondence.toml
[doc('Regenerate docs/CORRESPONDENCE.md from tests/oracle/correspondence.toml')]
correspondence:
    python3 tools/correspondence.py

# Regenerate docs/API.md, the index of every public item (read it before adding one)
api-index:
    python3 tools/api_index.py

# The names defined in several modules: candidates for a shared helper
api-duplicates:
    python3 tools/api_index.py --duplicates

# Refresh the KaTeX header shipped by every crate (docs.rs builds crates in isolation)
katex:
    for c in crates/*/; do cp docs/katex-header.html "$c/katex-header.html"; done

# The three crates packaged and verified in the order of their dependencies, as
# `cargo publish --workspace` uploads them (dspnum-core, dspnum-math, dspnum-signal);
# nothing is uploaded. Run it, then `just check`, before a release.
[doc('Package and verify the three crates, without uploading them')]
publish-dry-run:
    cargo publish --workspace --dry-run

# Licences and advisories of the dependencies (needs cargo-deny)
deny:
    cargo deny check
