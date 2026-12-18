//! `dspnum_signal::signal` against NumPy.

use crate::{Oracle, assert_close_c, complexes, real};
use dspnum_signal::signal::{anorm, freq_shift, pnorm, rotate};

#[test]
fn the_normalisations_and_shifts_are_those_of_numpy() {
    let o = Oracle::load("signal");
    let c = o.case("pnorm");
    assert_close_c(&c.name, &pnorm(&complexes(c.input("x"))), &complexes(c.output()), 1e-14, 0.0);
    let c = o.case("anorm");
    assert_close_c(&c.name, &anorm(&complexes(c.input("x"))), &complexes(c.output()), 1e-15, 0.0);
    let c = o.case("freq_shift");
    let got = freq_shift(&complexes(c.input("x")), real(c.input("f")), real(c.input("fs")));
    assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 0.0);
    let c = o.case("rotate");
    let mut x = complexes(c.input("x"));
    rotate(&mut x, real(c.input("omega")), real(c.input("n0")));
    assert_close_c(&c.name, &x, &complexes(c.output()), 1e-13, 0.0);
}
