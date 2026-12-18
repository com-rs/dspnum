//! `dspnum_signal::resample` against `scipy.signal.resample` and NumPy.

use crate::{Oracle, assert_close_c, complexes, int, real};
use dspnum_signal::resample::{delay_fft, downsample, resample_fft, upsample};

#[test]
fn up_and_down_sampling_are_numpy_slices() {
    let o = Oracle::load("resample");
    let c = o.case("upsample");
    assert_eq!(upsample(&complexes(c.input("x")), int(c.input("factor"))), complexes(c.output()), "{}", c.name);
    let c = o.case("downsample");
    let got = downsample(&complexes(c.input("x")), int(c.input("factor")), int(c.input("offset")));
    assert_eq!(got, complexes(c.output()), "{}", c.name);
}

#[test]
fn delay_fft_is_the_numpy_phase_ramp() {
    let c = Oracle::load("resample").case("delay_fft");
    let got = delay_fft(&complexes(c.input("x")), real(c.input("delay")), real(c.input("fs")));
    assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 1e-14);
}

#[test]
fn resample_fft_is_scipy_resample() {
    let o = Oracle::load("resample");
    for name in o.names("resample_fft_") {
        let c = o.case(&name);
        let got = resample_fft(&complexes(c.input("x")), int(c.input("n_out")));
        assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 1e-14);
    }
}
