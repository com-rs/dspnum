# 0003 — scikit-learn as the oracle of the sparse solvers

Status: accepted (2026-12-19)

## Context

`dspnum_math::sparse` solves the LASSO (proximal gradient, coordinate descent, ADMM, the
LARS homotopy) and orthogonal matching pursuit, for the detection of sparse integer
vectors (the cycle slips of a phase demodulator, the folds of a modulo converter) in the
libraries above. NumPy and SciPy have no LASSO; the reference implementations that users
know are those of `sklearn.linear_model`: `Lasso` (coordinate descent), `LassoLars` and
`lars_path(method="lasso")`, `orthogonal_mp`.

`dspnum_math::ils`, integer least squares on a finite alphabet, has no counterpart in
any of the three libraries.

## Decision

- `tools/record_oracle.py` records the module `sparse` with scikit-learn, pinned in the
  `justfile` next to NumPy and SciPy (`sklearn := "1.10.0"`) and installed by `uv` for
  `just oracle` only; `tests/oracle/sparse.json` stores its version. Only this module
  imports it.
- scikit-learn divides the data term by the number of rows: the oracle converts its
  `alpha` to the weight $\lambda = m \, \alpha$ of dspnum, and fits without intercept.
- Every iterative solver is compared with the minimizer of `Lasso` at a tight tolerance,
  since they solve the same convex problem; the LARS path is compared breakpoint by
  breakpoint.
- `ils` is checked in its unit tests against the exhaustive search, and recorded in
  `correspondence.toml` with that reason.

## Consequences

- CI still reads JSON files only; scikit-learn is a development tool like NumPy and
  SciPy, never a dependency of a crate.
- A new version of scikit-learn is taken by changing the pin and rerunning
  `just oracle sparse`.
