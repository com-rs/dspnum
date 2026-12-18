//! Elementary operations on signals: normalisations, frequency shift, envelope map.
//!
//! [`pnorm`] (unit mean power), [`anorm`] (unit peak amplitude), [`freq_shift`]
//! (`x e^{j2πΔf t}`) and its in-place kernel [`rotate`], and [`map_envelope`] (a
//! memoryless nonlinearity of the envelope: amplifiers, clipping, companding).
//!
//! # Examples
//! ```
//! use dspnum_signal::signal::pnorm;
//! use dspnum_math::{power, C64};
//! let x = pnorm(&[C64::new(3.0, 0.0), C64::new(0.0, 4.0)]);
//! assert!((power(&x) - 1.0).abs() < 1e-12);
//! ```

use dspnum_math::{C64, cis, power};
use std::f64::consts::PI;

/// Scale to unit mean power.
pub fn pnorm(x: &[C64]) -> Vec<C64> {
    let p = power(x).sqrt();
    if p == 0.0 {
        return x.to_vec();
    }
    x.iter().map(|v| v / p).collect()
}

/// Scale to unit peak amplitude.
pub fn anorm(x: &[C64]) -> Vec<C64> {
    let m = x.iter().map(|v| v.norm()).fold(0.0, f64::max);
    if m == 0.0 {
        return x.to_vec();
    }
    x.iter().map(|v| v / m).collect()
}

/// Frequency shift `x[n] e^{j2πΔf n/fs}`.
pub fn freq_shift(x: &[C64], offset_hz: f64, fs: f64) -> Vec<C64> {
    let mut y = x.to_vec();
    rotate(&mut y, 2.0 * PI * offset_hz / fs, 0.0);
    y
}

/// Rotate in place by a linear phase, `x[n] ← x[n] e^{jω(n - n_0)}`: a frequency shift
/// of `ω` rad/sample whose phase is zero at the sample `n_0` (not necessarily an
/// integer: `(N - 1)/2` centres it on the block).
///
/// # Examples
/// ```
/// use dspnum_signal::signal::rotate;
/// use dspnum_math::C64;
/// let mut x = vec![C64::new(1.0, 0.0); 3];
/// rotate(&mut x, std::f64::consts::FRAC_PI_2, 1.0);
/// assert!((x[0] - C64::new(0.0, -1.0)).norm() < 1e-15 && x[1] == C64::new(1.0, 0.0));
/// ```
pub fn rotate(x: &mut [C64], omega: f64, n0: f64) {
    for (n, v) in x.iter_mut().enumerate() {
        *v *= cis(omega * (n as f64 - n0));
    }
}

/// Apply a memoryless nonlinearity of the envelope in place: every nonzero sample `v`
/// becomes `v · g(|v|)`, `g(r)` the complex gain at the envelope `r` (the AM/AM
/// conversion over `r`, times `e^{j AM/PM}`); zero samples stay zero.
///
/// # Examples
/// ```
/// use dspnum_signal::signal::map_envelope;
/// use dspnum_math::C64;
/// // an ideal limiter at 1, keeping the phase
/// let mut x = vec![C64::new(3.0, 4.0), C64::new(0.3, 0.0), C64::new(0.0, 0.0)];
/// map_envelope(&mut x, |r| C64::new(r.min(1.0) / r, 0.0));
/// assert!((x[0] - C64::new(0.6, 0.8)).norm() < 1e-15 && x[1] == C64::new(0.3, 0.0));
/// assert_eq!(x[2], C64::new(0.0, 0.0));
/// ```
pub fn map_envelope(x: &mut [C64], g: impl Fn(f64) -> C64) {
    for v in x {
        let r = v.norm();
        if r > 0.0 {
            *v *= g(r);
        }
    }
}
