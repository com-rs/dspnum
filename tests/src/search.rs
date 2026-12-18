//! `dspnum_math::search` against `scipy.optimize` and NumPy.

use crate::{Oracle, assert_close1, ints, real, reals};
use dspnum_math::search::{argmax, bisect, gcd, golden_max, regula_falsi};

#[test]
fn the_root_finders_find_the_root_of_scipy() {
    let o = Oracle::load("search");
    let c = o.case("bisect");
    let got = bisect(|x| x.cos() - x > 0.0, real(c.input("lo")), real(c.input("hi")), 60);
    assert_close1(&c.name, got, real(c.output()), 1e-15, 1e-15);
    let c = o.case("regula_falsi");
    let got = regula_falsi(|x| x.cos() - x, real(c.input("a")), real(c.input("b")), 1e-15, 0.0, 200);
    assert_close1(&c.name, got, real(c.output()), 1e-14, 1e-15);
}

/// The maximiser of a smooth function is known to about the square root of the
/// precision of its values only (the function is flat there), for both.
#[test]
fn golden_max_finds_the_maximiser_of_scipy() {
    let c = Oracle::load("search").case("golden_max");
    let got = golden_max(|x| x.sin() * (-x / 4.0).exp(), real(c.input("a")), real(c.input("b")), 100);
    assert_close1(&c.name, got, real(c.output()), 0.0, 1e-7);
}

#[test]
fn gcd_and_argmax_are_those_of_numpy() {
    let o = Oracle::load("search");
    let c = o.case("gcd");
    let (a, b, want) = (ints(c.input("a")), ints(c.input("b")), ints(c.output()));
    for i in 0..a.len() {
        assert_eq!(gcd(a[i] as usize, b[i] as usize) as i64, want[i], "{} {i}", c.name);
    }
    let c = o.case("argmax");
    let (i, v) = argmax(reals(c.input("v"))).unwrap();
    assert_eq!((i as i64, v), (c.out("index").as_i64().unwrap(), real(c.out("value"))), "{}", c.name);
}
