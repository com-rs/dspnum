//! `dspnum_math::detection` against `scipy.stats`.

use crate::{Oracle, assert_close, assert_close1, real, reals};
use dspnum_math::detection::{Roc, theory_pd};

/// The area under the empirical ROC curve is the Mann–Whitney statistic divided by the
/// number of pairs (Hanley and McNeil, *Radiology* 143(1), 1982).
#[test]
fn the_auc_is_the_mann_whitney_statistic() {
    let c = Oracle::load("detection").case("auc");
    let roc = Roc::from_scores(&reals(c.input("h0")), &reals(c.input("h1"))).unwrap();
    assert_close1(&c.name, roc.auc(), real(c.output()), 1e-14, 0.0);
}

#[test]
fn theory_pd_is_that_of_scipy_norm() {
    let c = Oracle::load("detection").case("theory_pd");
    let got: Vec<f64> =
        reals(c.input("pfa")).into_iter().zip(reals(c.input("d"))).map(|(p, d)| theory_pd(p, d)).collect();
    assert_close(&c.name, &got, &reals(c.output()), 1e-14, 0.0);
}
