//! `dspnum_math::linalg` against `numpy.linalg`, `scipy.linalg` and `scipy.optimize`.

use crate::{Oracle, assert_close, assert_close_c, assert_close1, cmatrix, complexes, int, real, reals, rmatrix};
use dspnum_math::C64;
use dspnum_math::linalg::{
    cholesky, eigenvalues, gram, hermitian, identity, inverse_hpd, log2_det_hpd, lstsq, matmul, matvec, nnls,
    nnls_minimax, qr, solve_cholesky, solve_hpd, solve_tridiagonal, svd,
};
use ndarray::Array2;

fn flat(a: &Array2<C64>) -> Vec<C64> {
    a.iter().copied().collect()
}

fn check(name: &str, got: &Array2<C64>, rtol: f64) {
    let c = Oracle::load("linalg").case(name);
    let want = cmatrix(c.output());
    assert_eq!(got.dim(), want.dim(), "{}", c.name);
    assert_close_c(&c.name, &flat(got), &flat(&want), rtol, rtol);
}

#[test]
fn the_products_are_those_of_numpy() {
    let o = Oracle::load("linalg");
    let c = o.case("hermitian");
    check("hermitian", &hermitian(&cmatrix(c.input("a")).view()), 0.0);
    let c = o.case("matmul");
    check("matmul", &matmul(&cmatrix(c.input("a")).view(), &cmatrix(c.input("b")).view()), 1e-14);
    let c = o.case("matvec");
    let got = matvec(&cmatrix(c.input("a")).view(), &complexes(c.input("v")));
    assert_close_c(&c.name, &got, &complexes(c.output()), 1e-14, 1e-14);
    let c = o.case("gram");
    check("gram", &gram(&cmatrix(c.input("a")).view()), 1e-14);
    let c = o.case("identity");
    check("identity", &identity(int(c.input("n"))), 0.0);
}

#[test]
fn the_hermitian_positive_definite_solvers_are_those_of_numpy_and_scipy() {
    let o = Oracle::load("linalg");
    let c = o.case("cholesky");
    let a = cmatrix(c.input("a"));
    check("cholesky", &cholesky(&a.view()).unwrap(), 1e-13);
    let c = o.case("solve_hpd");
    check("solve_hpd", &solve_hpd(&cmatrix(c.input("a")).view(), &cmatrix(c.input("b")).view()).unwrap(), 1e-13);
    let c = o.case("solve_cholesky");
    check(
        "solve_cholesky",
        &solve_cholesky(&cmatrix(c.input("l")).view(), &cmatrix(c.input("b")).view()).unwrap(),
        1e-13,
    );
    check("inverse_hpd", &inverse_hpd(&a.view()).unwrap(), 1e-13);
    let c = o.case("log2_det_hpd");
    assert_close1(&c.name, log2_det_hpd(&a.view()).unwrap(), real(c.output()), 1e-13, 0.0);
}

/// The factors of a decomposition are unique up to the phase of every column of `Q`
/// (and of the rows of `R`), which NumPy and dspnum choose differently: the moduli of
/// `R` and the product `Q R` are compared.
#[test]
fn qr_is_numpy_qr_up_to_the_phases() {
    let c = Oracle::load("linalg").case("qr");
    let a = cmatrix(c.input("a"));
    let (q, r) = qr(&a.view()).unwrap();
    let want_r = cmatrix(c.out("r"));
    let m = |x: &Array2<C64>| x.iter().map(|v| v.norm()).collect::<Vec<f64>>();
    assert_close(&format!("{} |R|", c.name), &m(&r), &m(&want_r), 1e-12, 1e-13);
    assert_close_c(&format!("{} QR", c.name), &flat(&matmul(&q.view(), &r.view())), &flat(&a), 1e-13, 1e-13);
}

#[test]
fn the_singular_values_are_those_of_numpy() {
    let c = Oracle::load("linalg").case("svd");
    let a = cmatrix(c.input("a"));
    let (u, s, v) = svd(&a.view());
    assert_close(&c.name, &s, &reals(c.output()), 1e-13, 0.0);
    let us = Array2::from_shape_fn(u.dim(), |(i, j)| u[[i, j]] * s[j]);
    let back = matmul(&us.view(), &hermitian(&v.view()).view());
    assert_close_c(&format!("{} UΣVᴴ", c.name), &flat(&back), &flat(&a), 1e-13, 1e-13);
}

/// The eigenvalues come in the order of the deflation in dspnum and of LAPACK in NumPy:
/// both are sorted by real part, then imaginary part.
#[test]
fn the_eigenvalues_are_those_of_numpy() {
    let c = Oracle::load("linalg").case("eigenvalues");
    let sort = |mut v: Vec<C64>| {
        v.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
        v
    };
    let got = sort(eigenvalues(&cmatrix(c.input("a")).view()).unwrap());
    assert_close_c(&c.name, &got, &sort(complexes(c.output())), 1e-12, 1e-12);
}

#[test]
fn solve_tridiagonal_is_scipy_solve_banded() {
    let c = Oracle::load("linalg").case("solve_tridiagonal");
    let got = solve_tridiagonal(
        &reals(c.input("lower")),
        &reals(c.input("diag")),
        &reals(c.input("upper")),
        &complexes(c.input("rhs")),
    );
    assert_close_c(&c.name, &got, &complexes(c.output()), 1e-14, 1e-15);
}

#[test]
fn the_least_squares_solvers_are_those_of_numpy_and_scipy() {
    let o = Oracle::load("linalg");
    let c = o.case("lstsq");
    let got = lstsq(&rmatrix(c.input("a")).view(), &reals(c.input("b"))).unwrap();
    assert_close(&c.name, &got, &reals(c.output()), 1e-12, 1e-13);
    let c = o.case("nnls");
    let (a, b) = (rmatrix(c.input("a")), reals(c.input("b")));
    assert_close(&c.name, &nnls(&a.view(), &b).unwrap(), &reals(c.output()), 1e-12, 1e-13);
    // the normal equations left errors above 1e-5 on the first one, whose
    // condition number is about 4e6
    let c = o.case("lstsq_ill_conditioned");
    let got = lstsq(&rmatrix(c.input("a")).view(), &reals(c.input("b"))).unwrap();
    assert_close(&c.name, &got, &reals(c.output()), 1e-7, 1e-8);
    for name in ["nnls_wide", "nnls_small"] {
        let c = o.case(name);
        let got = nnls(&rmatrix(c.input("a")).view(), &reals(c.input("b"))).unwrap();
        assert_close(&c.name, &got, &reals(c.output()), 1e-12, 0.0);
    }
    // the columns (1, 1) and (2, 2), then more columns than rows
    assert!(lstsq(&ndarray::array![[1.0, 2.0], [1.0, 2.0]].view(), &[1.0, 2.0]).is_err());
    assert!(lstsq(&ndarray::array![[1.0, 2.0]].view(), &[1.0]).is_err());
    // the minimax fit is iterative (200 reweighted solves): its largest residual against
    // the optimum of the linear programme of SciPy
    let c = o.case("nnls_minimax");
    let x = nnls_minimax(&a.view(), &b, 200).unwrap();
    assert!(x.iter().all(|v| *v >= 0.0), "{}", c.name);
    let worst = (0..a.nrows())
        .map(|i| ((0..a.ncols()).map(|j| a[[i, j]] * x[j]).sum::<f64>() - b[i]).abs())
        .fold(0.0, f64::max);
    assert_close1(&c.name, worst, real(c.output()), 1e-12, 0.0);
}
