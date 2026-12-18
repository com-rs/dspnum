# 0001 — dspnum, the foundation of comnum and sennum, in a repository of its own

Status: accepted (2026-12-18)

## Context

The foundation of comnum (the error type, the generator, the units, the FFT plans, the
linear algebra, the special functions, the statistics, the windows, the spectra, the
filters, the resampling) has no meaning of a link, and sennum, a library of active
sensing, uses it alone for every generic block of sensing. Kept in comnum, it made
sennum compile the crates of mapping, tied the two release trains, and its rule of
placement ("what a link could use") sent to comnum blocks that are not about links
(ADR 0004 of sennum weighs the alternatives).

## Decision

The foundation is three crates published from this repository, extracted from comnum
0.4.0 with the history of every file (`git filter-repo`): `dspnum-core`, `dspnum-math`,
`dspnum-signal`, with their own version. comnum depends on them and re-exports every
moved module at its current path.

Two guards:

- **Scope:** dspnum holds what a library of the family needs and no field owns; it is
  not a SciPy in Rust, and a block enters it when a library above needs it, never ahead
  of a use.
- **Stability:** like NumPy, the foundation changes slowly. Its minor versions are rare
  and announce their removals one version ahead, because a version of dspnum fixes the
  types that comnum and sennum exchange.

The decisions of comnum that bear on the moved code are carried over unchanged:

- its ADR 0002: the generator is xoshiro256\*\* seeded through SplitMix64, `SimRng` an
  alias of `Rng`, streams keyed by `(seed, experiment, condition, trial)`;
- its ADR 0003: one error type shared by every crate, so that `?` composes;
- its ADR 0005: the exceptions to the `pedantic` lints of numerical code, among them no
  `mul_add` and no `f64::midpoint` in kernels that produce published results.

## What was cut on the way

- `units`: `EbN0` and `EsN0`, the units of a link, stay in comnum.
- `signal` of `comnum-core`: only `Signal` moved, holding its samples itself instead of
  in the link container `Symbols`; `Bits`, `Llr`, `Symbols`, `Labels`, `DualPol` and the
  constants of the log-likelihood ratios stay in comnum.
- `signal` of `comnum-dsp`: the cyclic prefix and the WDM grid stay in comnum.
- the root of `comnum-math`: `effective_length` and `nm2hz` (optics) stay in comnum,
  with the modules of coding and decision (`bits`, `gf2`, `gf2m`, `bigint`, `nearest`,
  `viterbi`, `log_domain`) and the split-step solver `nlse`.
- `comnum-dsp/src/interpolation.rs` stays in comnum: it uses the channel estimation of
  `comnum_dsp::estimation`.
- Added from elsewhere in comnum: `dspnum_math::detection` (from `comnum-metrics`),
  `dspnum_math::stats::ls_gain` (from `comnum_metrics::errors`),
  `dspnum_signal::phase::unwrap` (from `comnum_dsp::sync::carrier`).
- Made public: `dspnum_math::fft::{FftF32, plan_f32}`, the single-precision plans that
  the split-step solver of comnum uses.

## Consequences

- No result of comnum changes: the kernels moved byte for byte, apart from the paths of
  their imports and their documentation.
- Release order: dspnum, then the comnum that depends on it, then sennum.
- Development across repositories goes through a `[patch.crates-io]` section pointing
  at a local checkout, never committed on `main`.
