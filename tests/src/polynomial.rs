//! `dspnum_math::polynomial` against `numpy.roots` and `numpy.polyval`.

use crate::{Oracle, assert_close_c, complexes, reals};
use dspnum_math::C64;
use dspnum_math::polynomial::{complex_roots, evaluate, roots};

fn sort(mut v: Vec<C64>) -> Vec<C64> {
    v.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
    v
}

/// The roots are compared as sets: sorted by real part, then imaginary part.
#[test]
fn the_roots_are_those_of_numpy() {
    let o = Oracle::load("polynomial");
    let c = o.case("roots");
    let got = sort(roots(&reals(c.input("c"))).unwrap());
    assert_close_c(&c.name, &got, &sort(complexes(c.output())), 1e-12, 1e-12);
    let c = o.case("complex_roots");
    let got = sort(complex_roots(&complexes(c.input("c"))).unwrap());
    assert_close_c(&c.name, &got, &sort(complexes(c.output())), 1e-12, 1e-12);
}

#[test]
fn evaluate_is_numpy_polyval() {
    let c = Oracle::load("polynomial").case("evaluate");
    let p = complexes(c.input("c"));
    let got: Vec<C64> = complexes(c.input("z")).into_iter().map(|z| evaluate(&p, z)).collect();
    assert_close_c(&c.name, &got, &complexes(c.output()), 1e-13, 1e-13);
}
