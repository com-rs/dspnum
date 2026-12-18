//! `dspnum_math::stats` against NumPy and `scipy.stats`.

use crate::{Oracle, assert_close, assert_close_c, assert_close1, complex, complexes, real, reals};
use dspnum_math::stats::{Correlation, Line, Moments, ls_gain, quantile, quantiles};

fn moments(name: &str, m: &Moments, c: &crate::Case<'_>) {
    let n = &c.name;
    assert_close_c(&format!("{n} m20"), &[m.m20], &[complex(c.out("m20"))], 1e-13, 1e-15);
    assert_close1(&format!("{n} m21"), m.m21, real(c.out("m21")), 1e-13, 0.0);
    assert_close_c(&format!("{n} m40"), &[m.m40], &[complex(c.out("m40"))], 1e-13, 1e-15);
    assert_close_c(&format!("{n} m41"), &[m.m41], &[complex(c.out("m41"))], 1e-13, 1e-15);
    assert_close1(&format!("{n} m42"), m.m42, real(c.out("m42")), 1e-13, 0.0);
    let _ = name;
}

#[test]
fn the_moments_are_the_numpy_means() {
    let o = Oracle::load("stats");
    let c = o.case("moments_sample");
    moments("sample", &Moments::sample(&complexes(c.input("x"))), &c);
    let c = o.case("moments_distribution");
    moments("distribution", &Moments::of_distribution(&complexes(c.input("x")), &reals(c.input("p"))), &c);
}

#[test]
fn the_correlation_is_that_of_numpy() {
    let c = Oracle::load("stats").case("correlation");
    let r = Correlation::between(&complexes(c.input("a")), &complexes(c.input("b")));
    assert_close_c(&format!("{} cross", c.name), &[r.cross], &[complex(c.out("cross"))], 1e-13, 0.0);
    assert_close1(&format!("{} energy_a", c.name), r.energy_a, real(c.out("energy_a")), 1e-13, 0.0);
    assert_close1(&format!("{} energy_b", c.name), r.energy_b, real(c.out("energy_b")), 1e-13, 0.0);
    assert_close1(&format!("{} rho", c.name), r.rho(), real(c.out("rho")), 1e-13, 0.0);
    assert_close1(&format!("{} rho²", c.name), r.rho_squared(), real(c.out("rho")).powi(2), 1e-13, 0.0);
}

#[test]
fn the_quantiles_are_those_of_numpy() {
    let c = Oracle::load("stats").case("quantiles");
    let (v, ps) = (reals(c.input("v")), reals(c.input("ps")));
    let want = reals(c.output());
    assert_close(&c.name, &quantiles(&v, &ps).unwrap(), &want, 1e-15, 1e-15);
    for (p, w) in ps.iter().zip(&want) {
        assert_close1(&c.name, quantile(&v, *p).unwrap(), *w, 1e-15, 1e-15);
    }
}

#[test]
fn the_line_is_scipy_linregress() {
    let c = Oracle::load("stats").case("line");
    let l = Line::fit(&reals(c.input("x")), &reals(c.input("y")));
    assert_close1(&format!("{} slope", c.name), l.slope, real(c.out("slope")), 1e-13, 0.0);
    assert_close1(&format!("{} x_mean", c.name), l.x_mean, real(c.out("x_mean")), 1e-14, 0.0);
    assert_close1(&format!("{} y_mean", c.name), l.y_mean, real(c.out("y_mean")), 1e-14, 1e-15);
    assert_close1(&format!("{} at", c.name), l.at(real(c.input("at"))), real(c.out("value_at")), 1e-13, 1e-14);
}

#[test]
fn ls_gain_is_numpy_lstsq() {
    let c = Oracle::load("stats").case("ls_gain");
    let g = ls_gain(&complexes(c.input("z")), &complexes(c.input("x"))).unwrap();
    assert_close_c(&c.name, &[g], &[complex(c.output())], 1e-13, 0.0);
}
