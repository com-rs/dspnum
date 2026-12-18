//! `dspnum_signal::spectrum` against `scipy.signal.welch`, `csd` and `coherence`.

use crate::{Oracle, assert_close, assert_close_c, complexes, int, real, reals};
use dspnum_signal::spectrum::{Detrend, Sides, Welch, coherence, csd, periodogram, psd, welch};
use dspnum_signal::window::{Window, chebyshev};

/// The densities are compared relative to their largest value: the bins far below it
/// carry the rounding of the sums of the largest ones.
fn density(what: &str, got: &[f64], want: &[f64]) {
    let peak = want.iter().fold(0.0, |a: f64, b| a.max(b.abs()));
    assert_close(what, got, want, 1e-12, 1e-13 * peak);
}

#[test]
fn psd_and_periodogram_are_scipy_welch() {
    let o = Oracle::load("spectrum");
    for (name, f) in [("psd", psd as fn(&[_], f64, usize) -> _), ("periodogram", periodogram)] {
        let c = o.case(name);
        let (fr, s) = f(&complexes(c.input("x")), real(c.input("fs")), int(c.input("nfft"))).unwrap();
        assert_close(&format!("{} f", c.name), &fr, &reals(c.out("f")), 1e-15, 1e-14);
        density(&c.name, &s, &reals(c.out("s")));
    }
}

#[test]
fn welch_with_its_options_is_scipy_welch() {
    let o = Oracle::load("spectrum");
    let c = o.case("welch_onesided_linear");
    let n = int(c.input("n"));
    let options = Welch {
        window: chebyshev(n, real(c.input("at"))),
        hop: int(c.input("hop")),
        detrend: Detrend::Linear,
        sides: Sides::One,
    };
    let (fr, s) = welch(&complexes(c.input("x")), real(c.input("fs")), &options).unwrap();
    assert_close(&format!("{} f", c.name), &fr, &reals(c.out("f")), 1e-15, 1e-14);
    density(&c.name, &s, &reals(c.out("s")));
    let c = o.case("welch_mean");
    let options = Welch {
        hop: int(c.input("hop")),
        detrend: Detrend::Mean,
        ..Welch::new(Window::BlackmanHarris, int(c.input("n")))
    };
    let (fr, s) = welch(&complexes(c.input("x")), real(c.input("fs")), &options).unwrap();
    assert_close(&format!("{} f", c.name), &fr, &reals(c.out("f")), 1e-15, 1e-14);
    density(&c.name, &s, &reals(c.out("s")));
}

#[test]
fn csd_and_coherence_are_those_of_scipy() {
    let o = Oracle::load("spectrum");
    let c = o.case("csd");
    let options = Welch::new(Window::Hann, int(c.input("n")));
    let (x, y) = (complexes(c.input("x")), complexes(c.input("y")));
    let (fr, s) = csd(&x, &y, real(c.input("fs")), &options).unwrap();
    assert_close(&format!("{} f", c.name), &fr, &reals(c.out("f")), 1e-15, 1e-14);
    let want = complexes(c.out("s"));
    let peak = want.iter().fold(0.0, |a: f64, b| a.max(b.norm()));
    assert_close_c(&c.name, &s, &want, 1e-12, 1e-13 * peak);
    let c = o.case("coherence");
    let (fr, s) = coherence(&x, &y, real(c.input("fs")), &options).unwrap();
    assert_close(&format!("{} f", c.name), &fr, &reals(c.out("f")), 1e-15, 1e-14);
    assert_close(&c.name, &s, &reals(c.out("c")), 1e-11, 1e-13);
}
