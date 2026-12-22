//! `dspnum_math::special` against `scipy.special` and `scipy.stats`.

use crate::{Oracle, assert_close, assert_close1, int, real, reals};
use dspnum_math::special::{
    bessel_i0e, bessel_j0, bessel_k, beta_inc, beta_inv, erf, erfc, erfcinv, expint_e1, fresnel, gamma_p, hermite_h,
    ln_bessel_k, ln_binomial_pmf, ln_gamma, normal_pdf, qfunc, qfuncinv,
};

/// `f` of every input `x` of the case against its output.
fn one(name: &str, key: &str, f: impl Fn(f64) -> f64, rtol: f64, atol: f64) {
    let c = Oracle::load("special").case(name);
    let got: Vec<f64> = reals(c.input(key)).into_iter().map(f).collect();
    assert_close(&c.name, &got, &reals(c.output()), rtol, atol);
}

/// `f` of the pairs of inputs `a`, `b` of the case against its output.
fn two(name: &str, keys: [&str; 2], f: impl Fn(f64, f64) -> f64, rtol: f64, atol: f64) {
    let c = Oracle::load("special").case(name);
    let got: Vec<f64> =
        reals(c.input(keys[0])).into_iter().zip(reals(c.input(keys[1]))).map(|(a, b)| f(a, b)).collect();
    assert_close(&c.name, &got, &reals(c.output()), rtol, atol);
}

#[test]
fn the_error_functions_are_those_of_scipy() {
    one("erf", "x", erf, 1e-15, 1e-16);
    one("erfc", "x", erfc, 1e-14, 0.0);
    one("erfcinv", "y", erfcinv, 1e-14, 1e-15);
    // no absolute tolerance: the relative accuracy holds where the inverse vanishes
    one("erfcinv_hard", "y", erfcinv, 1e-14, 0.0);
    assert!(erfcinv(f64::NAN).is_nan() && qfuncinv(f64::NAN).is_nan());
    assert_eq!((erfcinv(0.0), erfcinv(1.0), erfcinv(2.0)), (f64::INFINITY, 0.0, f64::NEG_INFINITY));
    // the smallest number: SciPy gives an infinity, the inverse is 27.2
    assert!((erfcinv(5e-324) - 27.2).abs() < 0.1, "{}", erfcinv(5e-324));
}

#[test]
fn the_gaussian_tail_is_scipy_norm() {
    // Q(x) = erfc(x/√2)/2 on both sides: the rounding of x/√2, ε = 2^-53, moves the
    // value by about x² ε relatively (676 ε at x = 26), so the tolerance grows with x²
    let c = Oracle::load("special").case("qfunc");
    for (x, want) in reals(c.input("x")).into_iter().zip(reals(c.output())) {
        let rtol = 1e-14 + 4.0 * f64::EPSILON / 2.0 * x * x;
        assert_close1(&format!("{} at {x}", c.name), qfunc(x), want, rtol, 0.0);
    }
    one("qfuncinv", "p", qfuncinv, 1e-14, 1e-15);
    one("normal_pdf", "x", normal_pdf, 1e-15, 0.0);
}

#[test]
fn fresnel_is_scipy_fresnel() {
    let c = Oracle::load("special").case("fresnel");
    let (fc, fs): (Vec<f64>, Vec<f64>) = reals(c.input("x")).into_iter().map(fresnel).unzip();
    assert_close(&format!("{} C", c.name), &fc, &reals(c.out("c")), 1e-14, 1e-15);
    assert_close(&format!("{} S", c.name), &fs, &reals(c.out("s")), 1e-14, 1e-15);
}

#[test]
fn the_bessel_functions_are_those_of_scipy() {
    one("bessel_j0", "x", bessel_j0, 1e-13, 1e-15);
    one("bessel_i0e", "x", bessel_i0e, 1e-14, 0.0);
    two("bessel_k", ["nu", "x"], bessel_k, 1e-12, 0.0);
    two("ln_bessel_k", ["nu", "x"], ln_bessel_k, 1e-12, 1e-13);
}

#[test]
fn the_gamma_and_beta_functions_are_those_of_scipy() {
    one("ln_gamma", "x", ln_gamma, 1e-14, 1e-15);
    two("gamma_p", ["a", "x"], gamma_p, 1e-12, 1e-300);
    one("expint_e1", "x", expint_e1, 1e-14, 0.0);
    let c = Oracle::load("special").case("beta_inc");
    let (a, b, x) = (reals(c.input("a")), reals(c.input("b")), reals(c.input("x")));
    let got: Vec<f64> = (0..a.len()).map(|i| beta_inc(a[i], b[i], x[i])).collect();
    assert_close(&c.name, &got, &reals(c.output()), 1e-12, 1e-300);
    let c = Oracle::load("special").case("beta_inv");
    let q = reals(c.input("q"));
    let got: Vec<f64> = (0..a.len()).map(|i| beta_inv(q[i], a[i], b[i])).collect();
    assert_close(&c.name, &got, &reals(c.output()), 1e-13, 0.0);
}

#[test]
fn ln_binomial_pmf_is_scipy_binom_logpmf() {
    let c = Oracle::load("special").case("ln_binomial_pmf");
    let got = ln_binomial_pmf(int(c.input("n")), real(c.input("p")));
    assert_close(&c.name, &got, &reals(c.output()), 1e-13, 1e-13);
}

#[test]
fn hermite_h_is_scipy_eval_hermite() {
    let c = Oracle::load("special").case("hermite_h");
    let ns = reals(c.input("n"));
    let xs = reals(c.input("x"));
    let got: Vec<f64> = ns.iter().zip(&xs).map(|(n, x)| hermite_h(*n as usize, *x)).collect();
    assert_close(&c.name, &got, &reals(c.output()), 1e-13, 1e-12);
}
