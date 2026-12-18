//! The unwrapping of a phase sequence.
//!
//! [`unwrap`] removes the jumps of a wrapped phase as `numpy.unwrap` does: every
//! difference $d_{n} = \varphi_{n} - \varphi_{n-1}$ is folded into
//! $[-P/2, P/2)$ by a multiple of the period $P$, and the folds accumulate,
//!
//! $$
//! \hat{\varphi}_{n} = \varphi_{n} + \sum_{k=1}^{n} \left(\tilde{d}_{k} - d_{k}\right), \qquad
//! \tilde{d}_{k} = \left((d_{k} + P/2) \bmod P\right) - P/2,
//! $$
//!
//! with $\tilde{d}_{k} = +P/2$ kept for an exact jump of $+P/2$ (the convention of NumPy).
//!
//! # Examples
//! ```
//! use dspnum_signal::phase::unwrap;
//! use std::f64::consts::PI;
//! let u = unwrap(&[0.0, 3.0, -3.0, -0.5], 2.0 * PI);
//! assert!((u[2] - (-3.0 + 2.0 * PI)).abs() < 1e-12);
//! ```

/// Unwrap a phase sequence with the given period (`numpy.unwrap(period=…)`): jumps
/// larger than half a period are folded by multiples of the period.
pub fn unwrap(phi: &[f64], period: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(phi.len());
    let mut offset = 0.0;
    for (i, &p) in phi.iter().enumerate() {
        if i > 0 {
            let d = p - phi[i - 1];
            let dd = (d + period / 2.0).rem_euclid(period) - period / 2.0;
            // numpy keeps +period/2 for an exact jump of +period/2
            let dd = if dd == -period / 2.0 && d > 0.0 { period / 2.0 } else { dd };
            offset += dd - d;
        }
        out.push(p + offset);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn unwrap_matches_numpy() {
        let p = vec![0.0, 3.0, -3.0, -0.5];
        let u = unwrap(&p, 2.0 * PI);
        assert!((u[2] - (-3.0 + 2.0 * PI)).abs() < 1e-12);
        assert!((u[3] - (-0.5 + 2.0 * PI)).abs() < 1e-12);
    }
}
