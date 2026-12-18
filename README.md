# dspnum

The numerical foundation of a family of Rust libraries for engineering simulation:
the complex signal and its units, FFT plans, small complex linear algebra, special
functions, quadrature and statistics, windows, spectral estimation, filters and
resampling. It plays for them the part NumPy and SciPy play for the Python libraries
of a field: owned by no field, it holds what they share.

| Crate | Content |
| --- | --- |
| [`dspnum-core`](crates/dspnum-core) | `C64`, the multi-stream `Signal`, the unit newtypes (`Db`, `Hertz`, `Seconds`) and the decibel conversions, the seeded generator (xoshiro256\*\*, one stream per trial), the error type |
| [`dspnum-math`](crates/dspnum-math) | FFT plans with the NumPy conventions, QR, Cholesky, SVD and eigenvalues of small complex matrices, polynomial roots, special functions (erf, Q, Fresnel, Bessel, gamma, E1), quadrature (Simpson, Gauss–Hermite, Gauss–Legendre), statistics (moments, correlation, quantiles, least-squares line and gain), searches, sequences (LFSR, Gold, Kasami, Zadoff–Chu), the ROC of a detector, physical constants |
| [`dspnum-signal`](crates/dspnum-signal) | windows (cosine sums, Dolph–Chebyshev), Welch's method, cross-spectral density and coherence, pulse shapes, FIR and IIR filters, resampling, phase unwrapping, normalisations and frequency shift |

Libraries built on it:

- [comnum](https://github.com/com-rs/comnum), link-level simulation of digital
  communication systems, re-exports these crates at its own paths;
- sennum, active sensing (φ-OTDR, radar).

## What it holds, and what it refuses

- **A block that means neither a link nor a sensor** belongs here, and only once a
  library above needs it: dspnum is not a SciPy in Rust.
- **The foundation changes slowly.** A version of dspnum fixes the types that the
  libraries above exchange, so its minor versions are rare and announce a removal one
  version ahead.
- **A light graph of dependencies:** `ndarray`, `num-complex`, `rustfft`, `thiserror`.
- **No Python package.** The Python packages of the libraries above link these crates
  into their own extensions.
- **Reproducible results:** no global generator, every random function takes a
  `&mut SimRng`, and the kernels keep their order of operations, so that a published
  result does not change with a refactoring.

## Origin

dspnum was extracted from comnum 0.4.0 with the history of every file it holds
(`git log --follow` of a kernel goes back to its first commit in comnum); no result
changed in the move.

## Licence

MIT or Apache-2.0, at your option ([`LICENSE-MIT`](LICENSE-MIT),
[`LICENSE-APACHE`](LICENSE-APACHE)).
