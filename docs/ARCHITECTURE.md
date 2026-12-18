# Architecture of dspnum

## Layers

Dependencies point downward only:

| Layer | Crate | Depends on |
| --- | --- | --- |
| 0 | `dspnum-core`: the vocabulary (`C64`, `Signal`, units, generator, error) | `num-complex`, `ndarray`, `thiserror` |
| 1 | `dspnum-math`: numerical methods | `dspnum-core`, `rustfft` |
| 2 | `dspnum-signal`: signal processing | `dspnum-core`, `dspnum-math` |

No other dependency enters without an ADR (`docs/adr/`). A heavy backend of linear
algebra would come behind an optional feature, off by default, with the same
signatures.

## Placement

- **Scope:** a block that means neither a link nor a sensor, and that a library built
  on dspnum needs now. A block of a link goes to comnum, a block of active sensing to
  sennum; a block nobody needs yet goes nowhere.
- **Inside dspnum:** a type or a function every crate needs → `dspnum-core`; a
  numerical method with no meaning of a signal (a transform, a decomposition, a
  special function, a statistic) → `dspnum-math`; an operation on a sampled signal →
  `dspnum-signal`.
- **Before adding a function**, read `docs/API.md`, the generated index of every public
  item: reuse what exists. `python3 tools/api_index.py --duplicates --check` fails on a
  name defined in several modules that `docs/api-duplicates.txt` does not accept.

## Stability

A version of dspnum fixes the types that the libraries above exchange (a `Signal`
built by one goes into a block of the other). Minor versions are rare; a removal is
announced one version ahead (`#[deprecated]`); the CI compares the public API with the
base branch of every pull request (`cargo semver-checks`).

## Numerical rules

- **Reproducibility:** no global or thread-local generator; every random function takes
  a `&mut SimRng` (xoshiro256\*\*), and a result never depends on the thread count.
- **Order of operations:** the kernels that produce published results keep it: no
  `mul_add`, no `f64::midpoint` (the lint exceptions of the workspace record why).
- **Errors:** every fallible function returns `dspnum_core::Result`, one error type for
  the whole family, so that `?` composes across crates.

## Documentation

Every item states its model as a formula (LaTeX in the rustdoc, `$…$` and `$$…$$`,
rendered by KaTeX: every crate ships `katex-header.html`, the copy of
`docs/katex-header.html`), its conventions (units, signs, normalisations) and, when it
reproduces another library or a paper, the reference (authors, venue, year, equation or
figure).

## Tests

- **Unit tests** sit in the file they test (`#[cfg(test)] mod tests`), doctests in the
  documentation of the item.
- **Against NumPy and SciPy:** dspnum is the foundation of NumPy and SciPy in Rust, and
  is tested against them. A development script records their outputs once into
  `tests/oracle/<module>.json` (the call, the inputs, the outputs, the versions, the
  command); a Rust test reads them with written tolerances; a correspondence table maps
  every public function to its NumPy or SciPy equivalent, or says why there is none.
  Python is a development tool only (ADR 0002).

### Where a test goes

- `tests/oracle/<module>.json`: the outputs of NumPy and SciPy, written by
  `tools/record_oracle.py` (`just oracle [module…]`, with the versions pinned in the
  `justfile`), never edited by hand. CI never installs NumPy: it reads the files.
- `tests/src/<module>.rs`: the comparisons, in the unpublished crate `dspnum-oracle`;
  each test names in its body the tolerance it holds and, when the conventions differ
  (phases of QR, order of roots, shift of an m-sequence), compares modulo the
  convention.
- `tests/oracle/correspondence.toml`: every public function and the test that compares
  it, or the reason there is none; `just correspondence` writes
  [CORRESPONDENCE.md](CORRESPONDENCE.md), and `just check` fails on a function
  missing from it or a test that does not exist.
- A value of NumPy or SciPy is never copied into a unit test: it goes into the oracle.
  The unit tests keep the properties (symmetries, limits, identities) and the
  references NumPy and SciPy do not have (mpmath, the tables of a paper).
