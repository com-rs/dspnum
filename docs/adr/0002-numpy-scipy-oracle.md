# 0002 — Tested against NumPy and SciPy, recorded once

Status: accepted (2026-12-18)

## Context

dspnum plays for the Rust libraries the part NumPy and SciPy play for the Python ones,
so they are its natural reference: a user who knows `scipy.signal.welch` must find the
same numbers in `dspnum_signal::spectrum::welch`, or the stated reason they differ.
Before this decision some SciPy values were copied by hand into unit tests, with the
version in a comment, and nothing said which functions had been compared at all.

Running NumPy in CI would make every Rust check depend on a Python environment and on
the version of SciPy of the day.

## Decision

- A development script, `tools/record_oracle.py`, records the outputs of NumPy and
  SciPy once into `tests/oracle/<module>.json`: the call, the inputs, the outputs, the
  versions and the command that rewrites the file (`just oracle`, which installs the
  versions pinned in the `justfile` with `uv`, apart from any environment).
- The unpublished crate `dspnum-oracle` (`tests/`) reads them and compares, with a
  tolerance written in each test, `|got − want| ≤ atol + rtol |want|`, and modulo the
  conventions when they differ (the phases of the columns of QR, the order of roots and
  eigenvalues, the starting point of an m-sequence). It depends on `serde_json`, which
  no published crate does.
- `tests/oracle/correspondence.toml` maps every public function to its NumPy or SciPy
  equivalent and its test, or gives the reason there is none; `just check` fails on a
  function missing from it, or on a test that does not exist, and
  `docs/CORRESPONDENCE.md` is generated from it.
- A value of NumPy or SciPy is never copied into a unit test.

## Consequences

- CI reads JSON files and never installs NumPy; a new version of SciPy is taken by
  changing the pin, rerunning `just oracle` and reading the diff.
- The differences of convention found by the comparison are documented, not hidden by
  a tolerance: a window of one sample (SciPy returns `[1]`, dspnum the formula) and the
  primitive polynomial of the m-sequences (SciPy's default at order 8 is another one;
  the oracle gives SciPy the taps of dspnum).
- Python stays a development tool: no package of dspnum.
