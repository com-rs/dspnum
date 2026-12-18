# dspnum

The numerical foundation (NumPy and SciPy in Rust, for a family of libraries) under
comnum and sennum: three crates, `dspnum-core` (layer 0), `dspnum-math` (1),
`dspnum-signal` (2). The architecture, placement, stability and testing rules are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); the decisions in [docs/adr/](docs/adr/).

## The rules to keep in mind

- **Scope:** a block that means neither a link nor a sensor, and that comnum or sennum
  needs now. dspnum is not a SciPy in Rust: nothing enters ahead of a use.
- **Stability:** a version of dspnum fixes the types the libraries above exchange; a
  removal is announced one version ahead.
- **Dependencies point downward only** (core → math → signal); no new dependency, inside
  or outside the workspace, without an ADR. `ndarray`, `num-complex`, `rustfft`,
  `thiserror` only.
- **Reproducibility:** random functions take `&mut SimRng` (xoshiro256\*\*); results do
  not depend on the thread count; kernels keep their order of operations (no `mul_add`,
  no `f64::midpoint`).
- **Tested against NumPy and SciPy:** every public function has its NumPy/SciPy
  equivalent in the correspondence table, or the reason there is none; recorded outputs
  live in `tests/oracle/` (`just oracle` records them, ADR 0002). Python is a development
  tool only (no package); never copy a value of SciPy into a unit test.

## Before adding a function

1. Read [docs/API.md](docs/API.md), the generated index of every public item.
2. Say what is reused.
3. Place it (crate and module, by the rules of `docs/ARCHITECTURE.md`).
4. Name the reference (NumPy/SciPy function, paper, standard): add its case to
   `tools/record_oracle.py`, its test to `tests/src/`, its line to
   `tests/oracle/correspondence.toml`.
5. `just api-index`; `just check` fails on a duplicated name not accepted in
   `docs/api-duplicates.txt`.

## Before declaring a task done

Run `just check`, the checks of CI in its order:

- `cargo fmt --all --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo doc --workspace --no-deps` with the KaTeX header and `-D warnings`
- every crate ships the same `katex-header.html` as `docs/katex-header.html`
- `cargo test`
- `python3 tools/published_files.py --check` (no PDF, nothing of `references/`)
- `uvx ruff check tools` and `uvx ruff format --check tools`
- `python3 tools/api_index.py --check` and `--duplicates --check`
- `python3 tools/correspondence.py --check` (every public function is in
  `tests/oracle/correspondence.toml`, with a test of `tests/src/` that exists or a reason)

A generated file out of date is rewritten by `just regen`.

## Notes

- Every formula is LaTeX in the rustdoc (`$…$`, `$$…$$`, braced subscripts).
- comnum re-exports dspnum at its own paths: renaming or moving a public item of dspnum
  breaks comnum and sennum.
