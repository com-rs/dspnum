//! `dspnum_math::fft` against `numpy.fft`.

use crate::{Oracle, assert_close, assert_close_c, complexes, int, real, reals};
use dspnum_math::fft::{
    angular_frequencies, fft, fft_unitary_in_place, fftfreq, fftshift, filter, ifft, ifft_unitary_in_place, plan,
    plan_f32,
};
use num_complex::Complex32 as C32;

/// The cases of a prefix: the input `x` and the output.
fn cases(prefix: &str, f: impl Fn(&[dspnum_math::C64]) -> Vec<dspnum_math::C64>, rtol: f64) {
    let o = Oracle::load("fft");
    for name in o.names(prefix) {
        let c = o.case(&name);
        let x = complexes(c.input("x"));
        let want = complexes(c.output());
        let scale = want.iter().map(|v| v.norm()).fold(0.0, f64::max);
        assert_close_c(&c.name, &f(&x), &want, 0.0, rtol * scale.max(1.0));
    }
}

#[test]
fn fft_and_ifft_are_those_of_numpy() {
    cases("forward_", |x| if x.is_empty() { vec![] } else { fft(x) }, 1e-14);
    cases("inverse_", ifft, 1e-14);
}

#[test]
fn the_plans_are_numpy_fft_and_ifft() {
    cases(
        "forward_",
        |x| {
            let mut y = x.to_vec();
            plan(x.len()).forward(&mut y);
            y
        },
        1e-14,
    );
    cases(
        "inverse_",
        |x| {
            let mut y = x.to_vec();
            plan(x.len()).inverse(&mut y);
            y
        },
        1e-14,
    );
}

#[test]
fn the_unitary_transforms_are_numpy_ortho() {
    cases(
        "unitary_forward_",
        |x| {
            let mut y = x.to_vec();
            fft_unitary_in_place(&mut y);
            y
        },
        1e-14,
    );
    cases(
        "unitary_inverse_",
        |x| {
            let mut y = x.to_vec();
            ifft_unitary_in_place(&mut y);
            y
        },
        1e-14,
    );
}

#[test]
fn the_single_precision_plans_are_numpy_on_complex64() {
    let o = Oracle::load("fft");
    for (name, forward) in [("fft_f32", true), ("ifft_f32_unnormalized", false)] {
        let c = o.case(name);
        let mut y: Vec<C32> = complexes(c.input("x")).iter().map(|v| C32::new(v.re as f32, v.im as f32)).collect();
        let p = plan_f32(y.len());
        if forward {
            p.forward(&mut y);
        } else {
            p.inverse_unnormalized(&mut y);
        }
        let got: Vec<dspnum_math::C64> =
            y.iter().map(|v| dspnum_math::C64::new(f64::from(v.re), f64::from(v.im))).collect();
        // single precision: a few ulps of 2^-24 times the scale of the sum
        assert_close_c(&c.name, &got, &complexes(c.output()), 0.0, 1e-4);
    }
}

#[test]
fn fftshift_fftfreq_and_the_angular_frequencies_are_those_of_numpy() {
    let o = Oracle::load("fft");
    for name in o.names("fftshift_") {
        let c = o.case(&name);
        assert_eq!(fftshift(&complexes(c.input("x"))), complexes(c.output()), "{}", c.name);
    }
    for name in o.names("fftfreq_") {
        let c = o.case(&name);
        assert_close(&c.name, &fftfreq(int(c.input("n")), real(c.input("d"))), &reals(c.output()), 1e-15, 0.0);
    }
    for name in o.names("angular_") {
        let c = o.case(&name);
        let got = angular_frequencies(int(c.input("n")), real(c.input("fs")));
        assert_close(&c.name, &got, &reals(c.output()), 1e-15, 1e-15);
    }
}

#[test]
fn filter_is_the_inverse_transform_of_the_product() {
    let c = Oracle::load("fft").case("filter");
    let got = filter(&complexes(c.input("x")), complexes(c.input("h")));
    assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 1e-14);
}
