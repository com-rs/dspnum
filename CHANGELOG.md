# Changelog

## 0.1.3 — 2026-12-22

Corrections, found by comparing dspnum with NumPy, SciPy and mpmath on random and hard
inputs; the inputs that failed are now in `tests/oracle/`.

- `dspnum-signal::filter::Iir::bessel`: the orders 1 to 11 only. The orders 13 to 32 gave
  a filter that let everything through, without an error, and the order 12 an error of
  convergence; they are now a `Config` error. The filters of orders 1 to 11 do not change.
- `dspnum-math::polynomial::roots`: an iteration that overflows returned NaN as if it had
  converged. When the iteration fails, the roots are now those of the companion matrix
  (multiple roots, badly scaled polynomials). The roots it found before do not change.
- `dspnum-math::linalg::nnls`: no endless loop on dependent columns of very different
  scales, and the test of the gradient follows the scale of the columns (a matrix of
  about 1e-12 gave a wrong solution).
- `dspnum-math::linalg::lstsq` (and the solves of `nnls`): by QR instead of the normal
  equations, so the error grows with the condition number and not with its square (2e-10
  instead of 1e-2 for a condition number of 1e7). Dependent columns are an error. The
  last digits of the solutions change.
- `dspnum-math::special::erfcinv` (and `qfuncinv`): Halley's method instead of a
  bisection, 45 times faster, with a relative error of 1e-15 near 1 also; NaN of a NaN
  (it was -27). The last digits change.
- `dspnum-signal::filter`: the direct convolution (up to 32 taps) is 2.5 times faster on a
  complex signal and 5 times on a real one (`fir_filter`, `fir_filter_real`, `Fir`), with
  the same results bit for bit.

## 0.1.2 — 2026-12-19

- `dspnum-math::sparse`: the LASSO, $\frac{1}{2}\|Ax - b\|^{2} + \lambda\|x\|_{1}$, by
  ISTA, FISTA (with the adaptive restart), coordinate descent, ADMM and the LARS homotopy
  (`lasso_lars_path`, `lasso_lars`), orthogonal matching pursuit (`omp`), the duality gap,
  $\lambda_{\max}$ and the operator norm; the proximal solvers take a `LinearOperator`
  (a matrix or two closures, `FnOperator`, for a fast transform). Tested against
  scikit-learn 1.10.0 (ADR 0003).
- `dspnum-math::ils`: integer least squares on a finite real alphabet: SIC, the
  Schnorr–Euchner sphere decoder with an optional node cap and radius, K-best, and the
  reductions of a tall matrix (QR) and of a quadratic form (Cholesky).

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
