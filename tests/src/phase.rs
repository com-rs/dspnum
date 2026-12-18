//! `dspnum_signal::phase` against `numpy.unwrap`.

use crate::{Oracle, assert_close, real, reals};
use dspnum_signal::phase::unwrap;

#[test]
fn unwrap_is_numpy_unwrap() {
    let o = Oracle::load("phase");
    for name in o.names("unwrap") {
        let c = o.case(&name);
        let got = unwrap(&reals(c.input("phi")), real(c.input("period")));
        assert_close(&c.name, &got, &reals(c.output()), 1e-14, 1e-13);
    }
}
