//! `dspnum_signal::filter` against `numpy.convolve` and `scipy.signal`.

use crate::{Oracle, assert_close, assert_close_c, complexes, int, real, reals};
use dspnum_math::C64;
use dspnum_signal::filter::{
    Fir, Iir, convolve_full, fir_filter, fir_filter_complex, fir_filter_real, moving_average, normalize_energy,
    response_at, upfirdn,
};

#[test]
fn the_convolutions_are_numpy_convolve() {
    let o = Oracle::load("filter");
    for name in o.names("convolve_full_") {
        let c = o.case(&name);
        let got = convolve_full(&complexes(c.input("h")), &complexes(c.input("x")));
        assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 1e-13);
    }
    for name in o.names("fir_filter_") {
        let c = o.case(&name);
        let want = complexes(c.output());
        if name.starts_with("fir_filter_complex_") {
            let h = complexes(c.input("h"));
            let x = complexes(c.input("x"));
            assert_close_c(&c.name, &fir_filter_complex(&h, &x), &want, 1e-13, 1e-13);
            assert_close_c(&format!("{} Fir", c.name), &Fir::complex(&h).filter(&x), &want, 1e-13, 1e-13);
        } else if name.starts_with("fir_filter_real_") {
            let got = fir_filter_real(&reals(c.input("h")), &reals(c.input("x")));
            assert_close(&c.name, &got, &reals(c.output()), 1e-13, 1e-13);
        } else {
            let h = reals(c.input("h"));
            let x = complexes(c.input("x"));
            assert_close_c(&c.name, &fir_filter(&h, &x), &want, 1e-13, 1e-13);
            let fir = Fir::new(&h);
            assert_close_c(&format!("{} Fir", c.name), &fir.filter(&x), &want, 1e-13, 1e-13);
            let mut out = Vec::new();
            fir.filter_into(&x, &mut out);
            assert_close_c(&format!("{} Fir::filter_into", c.name), &out, &want, 1e-13, 1e-13);
        }
    }
}

#[test]
fn upfirdn_is_scipy_upfirdn_with_the_same_alignment() {
    let o = Oracle::load("filter");
    for name in o.names("upfirdn_") {
        let c = o.case(&name);
        let got = upfirdn(&reals(c.input("h")), &complexes(c.input("x")), int(c.input("up")), int(c.input("down")));
        assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 1e-13);
    }
}

#[test]
fn response_at_is_scipy_freqz() {
    let c = Oracle::load("filter").case("response_at");
    let h = complexes(c.input("h"));
    let n = real(c.input("n"));
    let got: Vec<C64> = reals(c.input("k")).into_iter().map(|k| response_at(&h, k, n)).collect();
    assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 1e-13);
}

#[test]
fn moving_average_and_normalize_energy_are_those_of_numpy() {
    let o = Oracle::load("filter");
    for name in o.names("moving_average_") {
        let c = o.case(&name);
        let got = moving_average(&complexes(c.input("x")), int(c.input("n")));
        assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 1e-14);
    }
    let c = o.case("normalize_energy");
    let mut h = reals(c.input("h"));
    normalize_energy(&mut h);
    assert_close(&c.name, &h, &reals(c.output()), 1e-15, 0.0);
}

/// Both design the digital filter by the bilinear transform of the analogue prototype
/// with the cut-off prewarped; the sections are not grouped alike, so the responses and
/// the outputs are compared, not the coefficients.
///
/// The relative tolerance grows as the square of the order: the poles come from the
/// roots of a polynomial of that order (the Bessel polynomial) or from its trigonometric
/// values, so a last-place difference of `sin`, `cos` or `exp` between the mathematical
/// libraries of the platforms (glibc, Apple, Windows) is amplified with the order. At
/// order 8 an error of 2.5e-14 on the gain of the Bessel filter was seen on Linux, where
/// macOS gave less than 1e-14.
#[test]
fn the_iir_filters_are_those_of_scipy() {
    let o = Oracle::load("filter");
    for (prefix, design) in [
        ("butterworth_", Iir::butterworth as fn(usize, f64, f64) -> dspnum_core::Result<Iir>),
        ("bessel_", Iir::bessel),
    ] {
        for name in o.names(prefix) {
            let c = o.case(&name);
            let iir = design(int(c.input("order")), real(c.input("fc")), real(c.input("fs"))).unwrap();
            let order = int(c.input("order"));
            assert_eq!(iir.order(), order, "{}", c.name);
            // the coefficients of the Bessel polynomial of order 11 reach 1e13
            let rtol = if order > 8 { 1e-10 } else { 1e-14 * (order * order) as f64 };
            let gain: Vec<f64> = reals(c.input("f")).into_iter().map(|f| iir.gain_at(f)).collect();
            assert_close(&format!("{} gain", c.name), &gain, &reals(c.out("gain")), rtol, 1e-15);
            let y = iir.filter(&complexes(c.input("x")));
            assert_close_c(&format!("{} output", c.name), &y, &complexes(c.out("y")), rtol.max(1e-13), 1e-14);
        }
    }
}
