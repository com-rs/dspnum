//! `dspnum_math::polynomial` against `numpy.roots` and `numpy.polyval`.

use crate::{Oracle, assert_close, assert_close_c, complexes, reals};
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
    // Durand–Kerner fails on both: the companion matrix answers. The roots move with the
    // rounding of the coefficients, by 1e-8 for a double root
    for (name, tol) in [("roots_wilkinson", 1e-7), ("roots_double", 1e-6)] {
        let c = o.case(name);
        let sort_real = |v: Vec<C64>| {
            let mut re: Vec<f64> = v.iter().map(|z| z.re).collect();
            re.sort_by(f64::total_cmp);
            assert!(v.iter().all(|z| z.im.abs() < tol), "{}: {v:?}", c.name);
            re
        };
        let got = sort_real(roots(&reals(c.input("c"))).unwrap());
        assert_close(&c.name, &got, &sort_real(complexes(c.output())), 0.0, tol);
    }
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
