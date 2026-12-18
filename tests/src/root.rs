//! The functions at the root of `dspnum-math` against NumPy and SciPy.

use crate::{Oracle, assert_close, assert_close_c, assert_close1, cmatrix, complexes, int, real, reals};
use dspnum_core::signal::Signal;
use dspnum_core::units::Hertz;
use dspnum_math::{C64, cis, diric, energy, entropy, power, sinc};

#[test]
fn cis_is_numpy_exp() {
    let c = Oracle::load("root").case("cis");
    let got: Vec<C64> = reals(c.input("theta")).into_iter().map(cis).collect();
    assert_close_c(&c.name, &got, &complexes(c.output()), 1e-15, 0.0);
}

#[test]
fn sinc_is_numpy_sinc() {
    let c = Oracle::load("root").case("sinc");
    let got: Vec<f64> = reals(c.input("x")).into_iter().map(sinc).collect();
    assert_close(&c.name, &got, &reals(c.output()), 1e-14, 1e-16);
}

#[test]
fn power_and_energy_are_the_numpy_means_and_sums() {
    let o = Oracle::load("root");
    let c = o.case("power");
    assert_close1(&c.name, power(&complexes(c.input("x"))), real(c.output()), 1e-14, 0.0);
    let c = o.case("energy");
    assert_close1(&c.name, energy(&complexes(c.input("x"))), real(c.output()), 1e-14, 0.0);
}

#[test]
fn the_power_of_the_streams_is_the_numpy_mean_by_row() {
    let c = Oracle::load("root").case("signal_power");
    let s = Signal::new(cmatrix(c.input("x")), Hertz(1.0));
    assert_close(&c.name, &s.power(), &reals(c.output()), 1e-14, 0.0);
}

#[test]
fn diric_is_scipy_diric() {
    let o = Oracle::load("root");
    for name in ["diric_odd", "diric_even"] {
        let c = o.case(name);
        let n = int(c.input("n"));
        let got: Vec<f64> = reals(c.input("x")).into_iter().map(|x| diric(x, n)).collect();
        assert_close(&c.name, &got, &reals(c.output()), 1e-12, 1e-14);
    }
}

#[test]
fn entropy_is_scipy_entropy_in_bits() {
    let c = Oracle::load("root").case("entropy");
    assert_close1(&c.name, entropy(&reals(c.input("p"))), real(c.output()), 1e-14, 0.0);
}
