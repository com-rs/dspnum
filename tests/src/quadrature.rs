//! `dspnum_math::quadrature` against `scipy.integrate` and `numpy.polynomial`.

use crate::{Oracle, assert_close, assert_close1, int, real, reals};
use dspnum_math::quadrature::{
    gauss_chebyshev, gauss_hermite, gauss_legendre, simpson, trapezoid_uniform, try_simpson,
};

#[test]
fn the_newton_cotes_rules_are_those_of_scipy() {
    let o = Oracle::load("quadrature");
    let c = o.case("trapezoid_uniform");
    assert_close1(&c.name, trapezoid_uniform(&reals(c.input("v")), real(c.input("h"))), real(c.output()), 1e-14, 1e-15);
    let c = o.case("simpson");
    let f = |t: f64| (3.0 * t).cos() * (t / 2.0).exp();
    let (a, b, n) = (real(c.input("a")), real(c.input("b")), int(c.input("n")));
    assert_close1(&c.name, simpson(f, a, b, n), real(c.output()), 1e-14, 1e-15);
    let t: Result<f64, ()> = try_simpson(|t| Ok(f(t)), a, b, n);
    assert_close1(&c.name, t.unwrap(), real(c.output()), 1e-14, 1e-15);
}

/// The nodes of dspnum may come in another order than those of NumPy (increasing):
/// both are sorted, with their weights.
/// A Gauss rule: the nodes and the weights of `n` points.
type Rule = fn(usize) -> (Vec<f64>, Vec<f64>);

#[test]
fn the_gauss_rules_are_those_of_numpy() {
    let o = Oracle::load("quadrature");
    let rules: [(&str, Rule); 3] =
        [("gauss_hermite_", gauss_hermite), ("gauss_legendre_", gauss_legendre), ("gauss_chebyshev_", gauss_chebyshev)];
    for (prefix, rule) in rules {
        for name in o.names(prefix) {
            let c = o.case(&name);
            let (t, w) = rule(int(c.input("n")));
            let mut pairs: Vec<(f64, f64)> = t.into_iter().zip(w).collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (t, w): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
            let mut want: Vec<(f64, f64)> = reals(c.out("t")).into_iter().zip(reals(c.out("w"))).collect();
            want.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (wt, ww): (Vec<f64>, Vec<f64>) = want.into_iter().unzip();
            assert_close(&format!("{} nodes", c.name), &t, &wt, 1e-13, 1e-14);
            // the smallest weights of `leggauss` (one Newton step from the eigenvalues
            // of the Jacobi matrix) are within about 1e-12 of their value
            assert_close(&format!("{} weights", c.name), &w, &ww, 1e-11, 1e-300);
        }
    }
}
