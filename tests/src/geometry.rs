//! `dspnum_math::geometry` against NumPy.

use crate::{Oracle, assert_close, assert_close1, real, reals};
use dspnum_math::geometry::{Vec3, difference, dot, norm, unit};

fn v3(v: &serde_json::Value) -> Vec3 {
    let r = reals(v);
    [r[0], r[1], r[2]]
}

#[test]
fn the_vector_operations_are_those_of_numpy() {
    let o = Oracle::load("geometry");
    let c = o.case("dot");
    assert_close1(&c.name, dot(v3(c.input("a")), v3(c.input("b"))), real(c.output()), 1e-15, 1e-16);
    let c = o.case("norm");
    assert_close1(&c.name, norm(v3(c.input("a"))), real(c.output()), 1e-15, 0.0);
    let c = o.case("difference");
    assert_close(&c.name, &difference(v3(c.input("a")), v3(c.input("b"))), &reals(c.output()), 0.0, 0.0);
    let c = o.case("unit");
    assert_close(&c.name, &unit(v3(c.input("a"))).unwrap(), &reals(c.output()), 1e-15, 1e-16);
}
