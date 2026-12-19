//! `dspnum_math::sparse` against `sklearn.linear_model` (`Lasso`, `LassoLars`, `lars_path`,
//! `orthogonal_mp`) and `numpy.linalg.norm`, on a tall (30 × 12) and a wide (20 × 40)
//! problem with four non-zero coefficients.

use crate::{Oracle, assert_close, assert_close1, int, real, reals, rmatrix};
use dspnum_math::sparse::{
    LassoOptions, lasso_admm, lasso_cd, lasso_dual_gap, lasso_fista, lasso_ista, lasso_lambda_max, lasso_lars,
    lasso_lars_path, omp, operator_norm_sq,
};

const TAGS: [&str; 2] = ["tall", "wide"];

fn tight() -> LassoOptions {
    LassoOptions { tol: 1e-15, max_iter: 2_000_000, ..LassoOptions::default() }
}

#[test]
fn lambda_max_and_the_operator_norm_are_those_of_numpy() {
    let o = Oracle::load("sparse");
    for tag in TAGS {
        let c = o.case(&format!("lambda_max_{tag}"));
        let a = rmatrix(c.input("a"));
        let got = lasso_lambda_max(&a.view(), &reals(c.input("b"))).unwrap();
        assert_close1(&c.name, got, real(c.output()), 1e-14, 0.0);
        let c = o.case(&format!("norm_sq_{tag}"));
        assert_close1(&c.name, operator_norm_sq(&a.view(), 2000), real(c.output()), 1e-10, 0.0);
    }
}

/// Every LASSO solver against `sklearn.linear_model.Lasso` (coordinate descent at the
/// tolerance 1e-14): the same minimizer, and a duality gap that certifies it.
#[test]
fn the_lasso_solvers_are_those_of_scikit_learn() {
    let o = Oracle::load("sparse");
    for tag in TAGS {
        let c = o.case(&format!("lasso_{tag}"));
        let (a, b, lam) = (rmatrix(c.input("a")), reals(c.input("b")), real(c.input("lam")));
        let want = reals(c.output());
        let admm = LassoOptions { rho: 10.0, ..tight() };
        let restart = LassoOptions { restart: true, ..tight() };
        for (name, fit) in [
            ("cd", lasso_cd(&a.view(), &b, lam, &tight()).unwrap()),
            ("ista", lasso_ista(&a.view(), &b, lam, &tight()).unwrap()),
            ("fista", lasso_fista(&a.view(), &b, lam, &tight()).unwrap()),
            ("fista restart", lasso_fista(&a.view(), &b, lam, &restart).unwrap()),
            ("admm", lasso_admm(&a.view(), &b, lam, &admm).unwrap()),
        ] {
            assert!(fit.converged, "{} {name}: gap {}", c.name, fit.gap);
            assert_close(&format!("{} {name}", c.name), &fit.x, &want, 1e-6, 1e-6);
        }
        let x = lasso_lars(&a.view(), &b, lam).unwrap();
        assert_close(&format!("{} lars", c.name), &x, &want, 1e-6, 1e-6);
        assert!(lasso_dual_gap(&a.view(), &b, lam, &want).unwrap() < 1e-9);
    }
}

/// The LASSO path: the same breakpoints and coefficients as `lars_path(method="lasso")`.
#[test]
fn the_lars_path_is_that_of_scikit_learn() {
    let o = Oracle::load("sparse");
    for tag in TAGS {
        let c = o.case(&format!("lars_path_{tag}"));
        let (a, b) = (rmatrix(c.input("a")), reals(c.input("b")));
        let path = lasso_lars_path(&a.view(), &b, 0.0).unwrap();
        let lambdas = reals(c.out("lambdas"));
        let coefs = rmatrix(c.out("coefs"));
        assert_eq!(path.lambdas.len(), lambdas.len(), "{}", c.name);
        assert_close(&c.name, &path.lambdas, &lambdas, 1e-9, 1e-9);
        for (k, x) in path.coefs.iter().enumerate() {
            assert_close(&format!("{} breakpoint {k}", c.name), x, &coefs.row(k).to_vec(), 1e-8, 1e-8);
        }
        let c = o.case(&format!("lasso_lars_{tag}"));
        let x = lasso_lars(&a.view(), &b, real(c.input("lam"))).unwrap();
        assert_close(&c.name, &x, &reals(c.output()), 1e-9, 1e-9);
    }
}

#[test]
fn omp_is_that_of_scikit_learn() {
    let o = Oracle::load("sparse");
    for tag in TAGS {
        let c = o.case(&format!("omp_{tag}"));
        let (a, b) = (rmatrix(c.input("a")), reals(c.input("b")));
        let x = omp(&a.view(), &b, int(c.input("k")), None).unwrap();
        assert_close(&c.name, &x, &reals(c.output()), 1e-10, 1e-10);
    }
}
