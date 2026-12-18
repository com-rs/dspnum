//! `dspnum_signal::window` against `scipy.signal.windows` and NumPy.

use crate::{Oracle, assert_close, assert_close1, int, real, reals};
use dspnum_signal::window::{Window, chebyshev, coherent_gain, cosine_sum, enbw_bins, hann};

const WINDOWS: [(&str, Window); 6] = [
    ("Hann", Window::Hann),
    ("Hamming", Window::Hamming),
    ("Blackman", Window::Blackman),
    ("BlackmanHarris", Window::BlackmanHarris),
    ("FlatTop", Window::FlatTop),
    ("Rectangular", Window::Rectangular),
];

#[test]
fn the_cosine_sums_are_scipy_get_window() {
    let o = Oracle::load("window");
    for (name, w) in WINDOWS {
        for case in o.names(&format!("periodic_{name}_")) {
            let c = o.case(&case);
            assert_close(&c.name, &w.periodic(int(c.input("n"))), &reals(c.output()), 1e-14, 1e-15);
        }
        for case in o.names(&format!("symmetric_{name}_")) {
            let c = o.case(&case);
            assert_close(&c.name, &w.symmetric(int(c.input("n"))), &reals(c.output()), 1e-14, 1e-15);
        }
    }
    for case in o.names("hann_") {
        let c = o.case(&case);
        assert_close(&c.name, &hann(int(c.input("n"))), &reals(c.output()), 1e-15, 1e-16);
    }
    let c = o.case("cosine_sum");
    let n = int(c.input("n"));
    assert_close(&c.name, &cosine_sum(&reals(c.input("a")), n, n as f64), &reals(c.output()), 1e-14, 1e-15);
}

#[test]
fn chebyshev_is_scipy_chebwin() {
    let o = Oracle::load("window");
    for case in o.names("chebyshev_") {
        let c = o.case(&case);
        let got = chebyshev(int(c.input("n")), real(c.input("at")));
        assert_close(&c.name, &got, &reals(c.output()), 1e-12, 1e-14);
    }
}

#[test]
fn the_gains_are_the_numpy_sums() {
    let o = Oracle::load("window");
    let c = o.case("coherent_gain");
    assert_close1(&c.name, coherent_gain(&reals(c.input("w"))), real(c.output()), 1e-14, 0.0);
    let c = o.case("enbw_bins");
    assert_close1(&c.name, enbw_bins(&reals(c.input("w"))), real(c.output()), 1e-14, 0.0);
}
