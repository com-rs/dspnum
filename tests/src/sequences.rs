//! `dspnum_math::sequences` against `scipy.signal.max_len_seq`, `scipy.linalg.hadamard`
//! and NumPy.

use crate::{Oracle, assert_close, int, ints};
use dspnum_math::sequences::{aperiodic_correlation, m_sequence, periodic_correlation, walsh_codes};

fn bits(v: &serde_json::Value) -> Vec<u8> {
    ints(v).into_iter().map(|b| b as u8).collect()
}

/// An m-sequence is fixed by its primitive polynomial up to its starting state: SciPy is
/// given the polynomial of dspnum, and the sequence of dspnum is a cyclic shift of
/// SciPy's, or of its reversal when SciPy reads the taps as the reciprocal polynomial.
#[test]
fn the_m_sequences_are_those_of_scipy_up_to_a_shift() {
    let o = Oracle::load("sequences");
    for name in o.names("m_sequence_") {
        let c = o.case(&name);
        let order = int(c.input("order"));
        let got = m_sequence(order).unwrap();
        let want = bits(c.output());
        let n = want.len();
        assert_eq!(got.len(), n, "{}", c.name);
        let rev: Vec<u8> = want.iter().rev().copied().collect();
        let shifted = |w: &[u8]| (0..n).any(|s| (0..n).all(|i| got[i] == w[(i + s) % n]));
        assert!(shifted(&want) || shifted(&rev), "{}: neither a shift of SciPy's nor of its reversal", c.name);
    }
}

#[test]
fn the_walsh_codes_are_the_rows_of_scipy_hadamard() {
    let o = Oracle::load("sequences");
    for name in o.names("walsh_") {
        let c = o.case(&name);
        let got = walsh_codes(int(c.input("n"))).unwrap();
        let want: Vec<Vec<u8>> = c.output().as_array().unwrap().iter().map(bits).collect();
        assert_eq!(got, want, "{}", c.name);
    }
}

#[test]
fn the_correlations_are_those_of_numpy() {
    let o = Oracle::load("sequences");
    let c = o.case("periodic_correlation");
    let (a, b) = (bits(c.input("a")), bits(c.input("b")));
    let as_f = |v: Vec<i32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
    let want = |c: &crate::Case<'_>| ints(c.output()).into_iter().map(|v| v as f64).collect::<Vec<f64>>();
    assert_close(&c.name, &as_f(periodic_correlation(&a, &b).unwrap()), &want(&c), 0.0, 0.0);
    let c = o.case("aperiodic_correlation");
    assert_close(&c.name, &as_f(aperiodic_correlation(&a, &b).unwrap()), &want(&c), 0.0, 0.0);
}
