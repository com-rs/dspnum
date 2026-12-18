# Changelog

## 0.1.1 — 2026-12-18

- `dspnum-math::fft`: each length is planned by a planner of its own, so that the bits
  of a transform depend on its length and on the processor only. The planner shared by
  the lengths of a thread let `rustfft`'s AVX planner (x86) build a length on the
  transforms it held already, so that two threads with different histories computed the
  same transform with different last bits (a link of comnum gave an EVM of 6.86e-3 in
  one thread and 6.89e-3 in another, on Linux only). Results computed on aarch64 do not
  change.

## 0.1.0

Extracted from comnum 0.4.0, with the history of every file; no result changes.

- `dspnum-core`: `C64`, `Signal`, `Db`, `Hertz`, `Seconds` and the decibel
  conversions, the generator (`Rng`, `SimRng`, `stream`, `batch_rng`), the error type.
- `dspnum-math`: `fft`, `linalg`, `polynomial`, `special`, `quadrature`, `stats` (with
  `ls_gain`, from `comnum_metrics::errors`), `search`, `sequences`, `geometry`,
  `detection` (from `comnum-metrics`), the physical constants and the root functions
  (`cis`, `sinc`, `diric`, `power`, `energy`, `papr_db`, `entropy`); `fft::FftF32` and
  `fft::plan_f32` become public.
- `dspnum-signal`: `window`, `spectrum`, `filter`, `resample`, `signal` (without the
  cyclic prefix and the WDM grid), `phase::unwrap` (from `comnum_dsp::sync::carrier`).
- Tested against NumPy 2.5.5 and SciPy 1.18.1: the outputs recorded in `tests/oracle/`
  and read by the unpublished crate `dspnum-oracle`; `docs/CORRESPONDENCE.md` maps every
  public function to its equivalent or gives the reason there is none (ADR 0002). The
  SciPy values copied into the unit tests moved there.
