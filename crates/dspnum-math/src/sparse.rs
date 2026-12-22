//! Sparse least squares: the LASSO and orthogonal matching pursuit.
//!
//! # Model
//!
//! The LASSO (basis pursuit denoising) estimates a sparse real vector $x \in \mathbb{R}^{n}$
//! from $b \in \mathbb{R}^{m}$ by
//!
//! $$
//! \hat{x} = \arg\min_{x} \; P(x), \qquad P(x) = \tfrac{1}{2} \|A x - b\|_{2}^{2} + \lambda \|x\|_{1},
//! $$
//!
//! with $\lambda > 0$. The solution is $0$ for $\lambda \ge \lambda_{\max} = \|A^{T} b\|_{\infty}$
//! ([`lasso_lambda_max`]). scikit-learn writes the same problem with the data term divided
//! by the number of rows: its `alpha` is $\lambda / m$.
//!
//! Every iterative solver stops when the duality gap ([`lasso_dual_gap`]) falls below
//! $\mathrm{tol} \, \|b\|_{2}^{2}$, the rule of scikit-learn. With the residual
//! $r = b - A x$ and the dual point $\nu = r \min(1, \lambda / \|A^{T} r\|_{\infty})$,
//!
//! $$
//! G(x) = P(x) - \Big( \nu^{T} b - \tfrac{1}{2} \|\nu\|_{2}^{2} \Big) \ge P(x) - P(\hat{x}) \ge 0 .
//! $$
//!
//! The solvers:
//!
//! - [`lasso_ista`]: proximal gradient, $x \leftarrow S_{\lambda / L}\big(x - A^{T}(A x - b) / L\big)$,
//!   with $S_{t}(v) = \operatorname{sign}(v) \max(|v| - t, 0)$ ([`soft_threshold`]) and
//!   $L \ge \|A\|_{2}^{2}$ ([`operator_norm_sq`]); $P(x_{k}) - P(\hat{x}) = O(1/k)$;
//! - [`lasso_fista`]: the same step at the extrapolated point $y_{k} = x_{k} + \frac{t_{k-1} - 1}{t_{k}} (x_{k} - x_{k-1})$,
//!   $t_{k} = \frac{1}{2}\big(1 + \sqrt{1 + 4 t_{k-1}^{2}}\big)$, in $O(1/k^{2})$ (ref. 1), with the
//!   optional adaptive restart of (ref. 2) ($t \leftarrow 1$ when $(y_{k} - x_{k+1})^{T} (x_{k+1} - x_{k}) > 0$);
//! - [`lasso_cd`]: cyclic coordinate descent, $x_{j} \leftarrow S_{\lambda / \|a_{j}\|^{2}}\big(x_{j} + a_{j}^{T} r / \|a_{j}\|^{2}\big)$
//!   with the residual updated in place (ref. 3), the solver of `sklearn.linear_model.Lasso`;
//! - [`lasso_admm`]: the alternating direction method of multipliers on $x = z$ (ref. 4),
//!   $x \leftarrow (A^{T} A + \rho I)^{-1} (A^{T} b + \rho (z - u))$, $z \leftarrow S_{\lambda / \rho}(x + u)$,
//!   $u \leftarrow u + x - z$, with the matrix factorized once;
//! - [`lasso_lars_path`] and [`lasso_lars`]: the homotopy of least angle regression with the
//!   LASSO modification (ref. 5), which follows the piecewise linear path $\hat{x}(\lambda)$ exactly,
//!   from $\lambda_{\max}$ down, as `sklearn.linear_model.lars_path(method="lasso")`;
//! - [`omp`]: orthogonal matching pursuit (ref. 6), a greedy alternative to the LASSO: the column
//!   most correlated with the residual enters the support, and the coefficients are the
//!   least-squares fit on the support, as `sklearn.linear_model.orthogonal_mp`.
//!
//! The proximal solvers only need the products $A x$ and $A^{T} y$, through
//! [`LinearOperator`]: a matrix, or a fast transform wrapped in [`FnOperator`]. A complex
//! observation of a real unknown is handled by stacking its real and imaginary parts.
//!
//! # Examples
//! ```
//! use dspnum_math::sparse::{lasso_cd, lasso_fista, LassoOptions};
//! use ndarray::array;
//! let a = array![[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [1.0, 1.0, 0.0], [0.5, 0.0, 1.0]];
//! let b = [2.0, 0.1, 2.1, 1.0];
//! let opts = LassoOptions { tol: 1e-12, max_iter: 100_000, ..LassoOptions::default() };
//! let cd = lasso_cd(&a.view(), &b, 0.5, &opts)?;
//! let fista = lasso_fista(&a.view(), &b, 0.5, &opts)?;
//! assert!(cd.converged && fista.converged);
//! assert!(cd.x.iter().zip(&fista.x).all(|(u, v)| (u - v).abs() < 1e-5));
//! assert_eq!(cd.x[1], 0.0); // the second column is not used
//! # Ok::<(), dspnum_core::Error>(())
//! ```
//!
//! # References
//!
//! 1. A. Beck and M. Teboulle, "A fast iterative shrinkage-thresholding algorithm for linear
//!    inverse problems," *SIAM J. Imaging Sci.* 2(1), 183–202, 2009.
//! 2. B. O'Donoghue and E. Candès, "Adaptive restart for accelerated gradient schemes,"
//!    *Found. Comput. Math.* 15, 715–732, 2015.
//! 3. J. Friedman, T. Hastie and R. Tibshirani, "Regularization paths for generalized linear
//!    models via coordinate descent," *J. Stat. Softw.* 33(1), 2010.
//! 4. S. Boyd, N. Parikh, E. Chu, B. Peleato and J. Eckstein, "Distributed optimization and
//!    statistical learning via the alternating direction method of multipliers,"
//!    *Found. Trends Mach. Learn.* 3(1), 2011 (Sec. 6.4).
//! 5. B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least angle regression,"
//!    *Ann. Statist.* 32(2), 407–499, 2004.
//! 6. Y. C. Pati, R. Rezaiifar and P. S. Krishnaprasad, "Orthogonal matching pursuit,"
//!    *Proc. 27th Asilomar Conf.*, 1993.

use dspnum_core::{Error, Result};
use ndarray::ArrayView2;

/// A real linear operator $A : \mathbb{R}^{n} \to \mathbb{R}^{m}$, known by its products.
pub trait LinearOperator {
    /// The number of rows $m$ and of columns $n$.
    fn shape(&self) -> (usize, usize);
    /// `y` $= A x$ (`x` has $n$ entries, `y` has $m$).
    fn apply(&self, x: &[f64], y: &mut [f64]);
    /// `x` $= A^{T} y$ (`y` has $m$ entries, `x` has $n$).
    fn apply_adjoint(&self, y: &[f64], x: &mut [f64]);
}

impl LinearOperator for ArrayView2<'_, f64> {
    fn shape(&self) -> (usize, usize) {
        self.dim()
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        for (yi, row) in y.iter_mut().zip(self.rows()) {
            *yi = match row.as_slice() {
                Some(r) => dot(r, x),
                None => row.iter().zip(x).map(|(a, v)| a * v).sum(),
            };
        }
    }
    fn apply_adjoint(&self, y: &[f64], x: &mut [f64]) {
        x.fill(0.0);
        for (yi, row) in y.iter().zip(self.rows()) {
            match row.as_slice() {
                Some(r) => axpy(*yi, r, x),
                None => {
                    for (xj, a) in x.iter_mut().zip(row) {
                        *xj += a * yi;
                    }
                }
            }
        }
    }
}

/// A [`LinearOperator`] given by two closures, for a fast transform: `forward(x, y)`
/// writes $A x$ into `y`, `adjoint(y, x)` writes $A^{T} y$ into `x`.
pub struct FnOperator<F, G> {
    rows: usize,
    cols: usize,
    forward: F,
    adjoint: G,
}

impl<F, G> FnOperator<F, G>
where
    F: Fn(&[f64], &mut [f64]),
    G: Fn(&[f64], &mut [f64]),
{
    /// The operator of `rows` × `cols` with the products `forward` and `adjoint`.
    pub fn new(rows: usize, cols: usize, forward: F, adjoint: G) -> Self {
        Self { rows, cols, forward, adjoint }
    }
}

impl<F, G> LinearOperator for FnOperator<F, G>
where
    F: Fn(&[f64], &mut [f64]),
    G: Fn(&[f64], &mut [f64]),
{
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        (self.forward)(x, y);
    }
    fn apply_adjoint(&self, y: &[f64], x: &mut [f64]) {
        (self.adjoint)(y, x);
    }
}

/// The stopping rule and the parameters of the iterative LASSO solvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LassoOptions {
    /// The largest number of iterations (of sweeps for [`lasso_cd`]).
    pub max_iter: usize,
    /// The solvers stop when the duality gap is at most `tol` $\|b\|_{2}^{2}$.
    pub tol: f64,
    /// A bound $L \ge \|A\|_{2}^{2}$ for [`lasso_ista`] and [`lasso_fista`]; `None`
    /// estimates it with [`operator_norm_sq`] (100 power iterations, plus 1 %).
    pub lipschitz: Option<f64>,
    /// The adaptive restart of [`lasso_fista`].
    pub restart: bool,
    /// The penalty $\rho > 0$ of [`lasso_admm`].
    pub rho: f64,
}

impl Default for LassoOptions {
    /// 1000 iterations, `tol` $= 10^{-4}$ (the defaults of scikit-learn), $L$ estimated,
    /// no restart, $\rho = 1$.
    fn default() -> Self {
        Self { max_iter: 1000, tol: 1e-4, lipschitz: None, restart: false, rho: 1.0 }
    }
}

/// The result of an iterative LASSO solver.
#[derive(Clone, Debug, PartialEq)]
pub struct LassoFit {
    /// The estimate $\hat{x}$.
    pub x: Vec<f64>,
    /// The iterations done.
    pub iterations: usize,
    /// The duality gap at $\hat{x}$.
    pub gap: f64,
    /// Whether the gap reached `tol` $\|b\|_{2}^{2}$ within `max_iter` iterations.
    pub converged: bool,
}

/// $S_{t}(v) = \operatorname{sign}(v) \max(|v| - t, 0)$, the proximal operator of $t |\cdot|$.
///
/// # Examples
/// ```
/// use dspnum_math::sparse::soft_threshold;
/// assert_eq!(soft_threshold(3.0, 1.0), 2.0);
/// assert_eq!(soft_threshold(-0.5, 1.0), 0.0);
/// ```
#[must_use]
pub fn soft_threshold(v: f64, t: f64) -> f64 {
    if v > t {
        v - t
    } else if v < -t {
        v + t
    } else {
        0.0
    }
}

/// $\sum_{i} a_{i} b_{i}$ with eight partial sums: a fixed order of operations (no fused
/// multiply-add) that the compiler can vectorize without a chain of dependent additions.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (ca, cb) = (a[..n].chunks_exact(8), b[..n].chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    let mut s = [0.0f64; 8];
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            s[k] += x[k] * y[k];
        }
    }
    let mut t = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (x, y) in ra.iter().zip(rb) {
        t += x * y;
    }
    t
}

/// $y \leftarrow y + \alpha x$.
pub(crate) fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * xi;
    }
}

/// The columns of a matrix, stored contiguously.
struct Columns {
    m: usize,
    data: Vec<f64>,
}

impl Columns {
    fn new(a: &ArrayView2<'_, f64>) -> Self {
        let (m, n) = a.dim();
        let mut data = Vec::with_capacity(m * n);
        for j in 0..n {
            data.extend(a.column(j).iter());
        }
        Self { m, data }
    }
    fn col(&self, j: usize) -> &[f64] {
        &self.data[j * self.m..(j + 1) * self.m]
    }
}

/// A real Cholesky factor $G = L L^{T}$ that grows by one row and column at a time
/// (the active sets of LARS and OMP): row $i$ of $L$ holds its $i + 1$ first entries.
#[derive(Default)]
struct Cholesky {
    rows: Vec<Vec<f64>>,
}

impl Cholesky {
    /// Appends the variable whose products with the current ones are `cross` and whose
    /// squared norm is `diag`; false (and no change) when it is linearly dependent.
    fn push(&mut self, cross: &[f64], diag: f64) -> bool {
        let k = self.rows.len();
        let mut w = Vec::with_capacity(k + 1);
        for i in 0..k {
            let s = dot(&self.rows[i][..i], &w[..i]);
            w.push((cross[i] - s) / self.rows[i][i]);
        }
        let d2 = diag - dot(&w, &w);
        if d2.is_nan() || d2 <= 1e-12 * diag.abs().max(1e-300) {
            return false;
        }
        w.push(d2.sqrt());
        self.rows.push(w);
        true
    }
    /// The solution of $L L^{T} x = b$.
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let k = self.rows.len();
        let mut y = vec![0.0; k];
        for i in 0..k {
            y[i] = (b[i] - dot(&self.rows[i][..i], &y[..i])) / self.rows[i][i];
        }
        for i in (0..k).rev() {
            let s: f64 = (i + 1..k).map(|j| self.rows[j][i] * y[j]).sum();
            y[i] = (y[i] - s) / self.rows[i][i];
        }
        y
    }
    /// The factor of a symmetric positive definite matrix given by its entries.
    fn of(n: usize, g: impl Fn(usize, usize) -> f64) -> Option<Self> {
        let mut c = Self::default();
        for i in 0..n {
            let cross: Vec<f64> = (0..i).map(|j| g(i, j)).collect();
            if !c.push(&cross, g(i, i)) {
                return None;
            }
        }
        Some(c)
    }
}

fn norm_inf(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn check<A: LinearOperator + ?Sized>(name: &str, op: &A, b: &[f64], lambda: f64) -> Result<(usize, usize)> {
    let (m, n) = op.shape();
    if b.len() != m {
        return Err(Error::Shape(format!("{name}: {} values for an operator of {m} rows", b.len())));
    }
    if !(lambda >= 0.0 && lambda.is_finite()) {
        return Err(Error::Config(format!("{name}: the weight λ must be finite and ≥ 0, got {lambda}")));
    }
    Ok((m, n))
}

/// $\lambda_{\max} = \|A^{T} b\|_{\infty}$, the smallest weight for which the LASSO
/// solution is $0$.
///
/// # Errors
/// [`Error::Shape`] when `b` has not as many entries as `op` has rows.
pub fn lasso_lambda_max<A: LinearOperator + ?Sized>(op: &A, b: &[f64]) -> Result<f64> {
    let (_, n) = check("lasso_lambda_max", op, b, 0.0)?;
    let mut g = vec![0.0; n];
    op.apply_adjoint(b, &mut g);
    Ok(norm_inf(&g))
}

/// The duality gap of the LASSO at `x` (see the module), an upper bound on
/// $P(x) - P(\hat{x})$.
///
/// # Errors
/// [`Error::Shape`] for inconsistent sizes, [`Error::Config`] for a negative weight.
pub fn lasso_dual_gap<A: LinearOperator + ?Sized>(op: &A, b: &[f64], lambda: f64, x: &[f64]) -> Result<f64> {
    let (m, n) = check("lasso_dual_gap", op, b, lambda)?;
    if x.len() != n {
        return Err(Error::Shape(format!("lasso_dual_gap: {} values for an operator of {n} columns", x.len())));
    }
    let mut r = vec![0.0; m];
    op.apply(x, &mut r);
    r.iter_mut().zip(b).for_each(|(ri, bi)| *ri = bi - *ri);
    let mut g = vec![0.0; n];
    op.apply_adjoint(&r, &mut g);
    Ok(gap_from(&r, &g, b, x, lambda))
}

/// The gap from the residual $r = b - A x$ and $g = A^{T} r$.
fn gap_from(r: &[f64], g: &[f64], b: &[f64], x: &[f64], lambda: f64) -> f64 {
    let rr = dot(r, r);
    let primal = 0.5 * rr + lambda * x.iter().map(|v| v.abs()).sum::<f64>();
    let gi = norm_inf(g);
    let s = if gi > lambda { lambda / gi } else { 1.0 };
    // ν = s r: ν^T b − ½‖ν‖²
    let dual = s * dot(r, b) - 0.5 * s * s * rr;
    (primal - dual).max(0.0)
}

/// An estimate of $\|A\|_{2}^{2}$, the largest eigenvalue of $A^{T} A$, by `iters` power
/// iterations from a fixed starting vector (a lower bound that converges to it).
#[must_use]
pub fn operator_norm_sq<A: LinearOperator + ?Sized>(op: &A, iters: usize) -> f64 {
    let (m, n) = op.shape();
    if n == 0 || m == 0 {
        return 0.0;
    }
    // a fixed vector with no symmetry, so that it is not orthogonal to the dominant one
    let mut v: Vec<f64> = (0..n).map(|i| 1.0 + (0.618_033_988_749_895 * (i + 1) as f64).fract()).collect();
    let mut y = vec![0.0; m];
    let mut w = vec![0.0; n];
    let mut est = 0.0;
    for _ in 0..iters.max(1) {
        let nv = dot(&v, &v).sqrt();
        if nv == 0.0 {
            return 0.0;
        }
        for x in &mut v {
            *x /= nv;
        }
        op.apply(&v, &mut y);
        op.apply_adjoint(&y, &mut w);
        est = dot(&v, &w);
        std::mem::swap(&mut v, &mut w);
    }
    est
}

fn lipschitz<A: LinearOperator + ?Sized>(op: &A, opts: &LassoOptions) -> Result<f64> {
    let l = opts.lipschitz.unwrap_or_else(|| 1.01 * operator_norm_sq(op, 100));
    if l > 0.0 && l.is_finite() {
        Ok(l)
    } else {
        Err(Error::Config(format!("the Lipschitz constant must be finite and > 0, got {l}")))
    }
}

/// The LASSO by the proximal gradient method (ISTA), see the module.
///
/// # Errors
/// [`Error::Shape`] when `b` has not as many entries as `op` has rows,
/// [`Error::Config`] for a negative or non-finite weight or Lipschitz constant.
pub fn lasso_ista<A: LinearOperator + ?Sized>(op: &A, b: &[f64], lambda: f64, opts: &LassoOptions) -> Result<LassoFit> {
    proximal("lasso_ista", op, b, lambda, opts, false)
}

/// The LASSO by FISTA, with the adaptive restart when `opts.restart`, see the module.
///
/// # Errors
/// As [`lasso_ista`].
pub fn lasso_fista<A: LinearOperator + ?Sized>(
    op: &A,
    b: &[f64],
    lambda: f64,
    opts: &LassoOptions,
) -> Result<LassoFit> {
    proximal("lasso_fista", op, b, lambda, opts, true)
}

fn proximal<A: LinearOperator + ?Sized>(
    name: &str,
    op: &A,
    b: &[f64],
    lambda: f64,
    opts: &LassoOptions,
    accelerated: bool,
) -> Result<LassoFit> {
    let (m, n) = check(name, op, b, lambda)?;
    let l = lipschitz(op, opts)?;
    let target = opts.tol * dot(b, b);
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n]; // the point where the gradient is taken
    let mut x_new = vec![0.0; n];
    let mut r = vec![0.0; m];
    let mut g = vec![0.0; n];
    let mut t = 1.0f64;
    let mut gap = f64::INFINITY;
    for k in 0..opts.max_iter {
        // gradient at y: g = A^T (A y − b) = −A^T r
        op.apply(&y, &mut r);
        r.iter_mut().zip(b).for_each(|(ri, bi)| *ri = bi - *ri);
        op.apply_adjoint(&r, &mut g);
        if !accelerated {
            // y = x: the gap at the current iterate is free
            gap = gap_from(&r, &g, b, &x, lambda);
            if gap <= target {
                return Ok(LassoFit { x, iterations: k, gap, converged: true });
            }
        }
        for j in 0..n {
            x_new[j] = soft_threshold(y[j] + g[j] / l, lambda / l);
        }
        if accelerated {
            let restart = opts.restart && (0..n).map(|j| (y[j] - x_new[j]) * (x_new[j] - x[j])).sum::<f64>() > 0.0;
            let t_new = if restart { 1.0 } else { 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt()) };
            let beta = if restart { 0.0 } else { (t - 1.0) / t_new };
            for j in 0..n {
                y[j] = x_new[j] + beta * (x_new[j] - x[j]);
            }
            t = t_new;
            std::mem::swap(&mut x, &mut x_new);
            if (k + 1) % 10 == 0 || k + 1 == opts.max_iter {
                gap = lasso_dual_gap(op, b, lambda, &x)?;
                if gap <= target {
                    return Ok(LassoFit { x, iterations: k + 1, gap, converged: true });
                }
            }
        } else {
            std::mem::swap(&mut x, &mut x_new);
            y.copy_from_slice(&x);
        }
    }
    gap = if accelerated { gap } else { lasso_dual_gap(op, b, lambda, &x)? };
    Ok(LassoFit { converged: gap <= target, x, iterations: opts.max_iter, gap })
}

/// The LASSO by cyclic coordinate descent (the solver of `sklearn.linear_model.Lasso`),
/// see the module. `a` is $m \times n$ (rows: observations). A zero column keeps a zero
/// coefficient.
///
/// # Errors
/// As [`lasso_ista`].
pub fn lasso_cd(a: &ArrayView2<'_, f64>, b: &[f64], lambda: f64, opts: &LassoOptions) -> Result<LassoFit> {
    let (_, n) = check("lasso_cd", a, b, lambda)?;
    let cols = Columns::new(a);
    let norms: Vec<f64> = (0..n).map(|j| dot(cols.col(j), cols.col(j))).collect();
    let target = opts.tol * dot(b, b);
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let mut g = vec![0.0; n];
    let mut gap = f64::INFINITY;
    for sweep in 0..opts.max_iter {
        // the largest update and the largest coefficient of the sweep: the gap is only
        // computed when the updates become small, as scikit-learn does
        let (mut d_max, mut x_max) = (0.0f64, 0.0f64);
        for j in 0..n {
            if norms[j] == 0.0 {
                continue;
            }
            let old = x[j];
            let rho = dot(cols.col(j), &r) + norms[j] * old;
            let new = soft_threshold(rho, lambda) / norms[j];
            if new != old {
                axpy(old - new, cols.col(j), &mut r);
                x[j] = new;
            }
            d_max = d_max.max((new - old).abs());
            x_max = x_max.max(new.abs());
        }
        if x_max == 0.0 || d_max / x_max < opts.tol || sweep + 1 == opts.max_iter {
            for (j, gj) in g.iter_mut().enumerate() {
                *gj = dot(cols.col(j), &r);
            }
            gap = gap_from(&r, &g, b, &x, lambda);
            if gap <= target {
                return Ok(LassoFit { x, iterations: sweep + 1, gap, converged: true });
            }
        }
    }
    Ok(LassoFit { x, iterations: opts.max_iter, gap, converged: false })
}

/// The LASSO by ADMM with the penalty `opts.rho`, see the module. The system
/// $A^{T} A + \rho I$ is factorized once by Cholesky; when $m < n$, the $m \times m$
/// matrix $A A^{T} + \rho I$ is factorized instead, and the inverse is applied by the
/// matrix inversion lemma.
///
/// # Errors
/// As [`lasso_ista`], and [`Error::Config`] for $\rho \le 0$.
pub fn lasso_admm(a: &ArrayView2<'_, f64>, b: &[f64], lambda: f64, opts: &LassoOptions) -> Result<LassoFit> {
    let (m, n) = check("lasso_admm", a, b, lambda)?;
    let rho = opts.rho;
    if !(rho > 0.0 && rho.is_finite()) {
        return Err(Error::Config(format!("lasso_admm: the penalty ρ must be finite and > 0, got {rho}")));
    }
    let singular = || Error::Numerical("lasso_admm: the system of the x-update is not positive definite".into());
    // x = (A^T A + ρI)^{-1} q, by an n × n factor, or, when m < n, by the identity
    // (A^T A + ρI)^{-1} q = (q − A^T (A A^T + ρI)^{-1} A q) / ρ and an m × m factor
    let wide = m < n;
    let chol = if wide {
        let rows: Vec<Vec<f64>> = (0..m).map(|i| a.row(i).to_vec()).collect();
        Cholesky::of(m, |i, j| dot(&rows[i], &rows[j]) + if i == j { rho } else { 0.0 })
    } else {
        let cols = Columns::new(a);
        Cholesky::of(n, |i, j| dot(cols.col(i), cols.col(j)) + if i == j { rho } else { 0.0 })
    }
    .ok_or_else(singular)?;
    let mut atb = vec![0.0; n];
    a.apply_adjoint(b, &mut atb);
    let target = opts.tol * dot(b, b);
    let (mut z, mut u) = (vec![0.0; n], vec![0.0; n]);
    let (mut q, mut aq, mut corr) = (vec![0.0; n], vec![0.0; m], vec![0.0; n]);
    let mut gap = f64::INFINITY;
    for k in 0..opts.max_iter {
        for j in 0..n {
            q[j] = atb[j] + rho * (z[j] - u[j]);
        }
        let x = if wide {
            a.apply(&q, &mut aq);
            let v = chol.solve(&aq);
            a.apply_adjoint(&v, &mut corr);
            q.iter().zip(&corr).map(|(qi, ci)| (qi - ci) / rho).collect()
        } else {
            chol.solve(&q)
        };
        for j in 0..n {
            z[j] = soft_threshold(x[j] + u[j], lambda / rho);
            u[j] += x[j] - z[j];
        }
        if (k + 1) % 10 == 0 || k + 1 == opts.max_iter {
            gap = lasso_dual_gap(a, b, lambda, &z)?;
            if gap <= target {
                return Ok(LassoFit { x: z, iterations: k + 1, gap, converged: true });
            }
        }
    }
    Ok(LassoFit { x: z, iterations: opts.max_iter, gap, converged: false })
}

/// The breakpoints of the LASSO path, from [`lasso_lars_path`].
#[derive(Clone, Debug, PartialEq)]
pub struct LarsPath {
    /// The weights $\lambda_{0} = \lambda_{\max} > \lambda_{1} > \dots$ of the breakpoints
    /// (scikit-learn returns $\lambda / m$).
    pub lambdas: Vec<f64>,
    /// The solution $\hat{x}(\lambda_{k})$ at every breakpoint; it is linear in $\lambda$
    /// between two of them.
    pub coefs: Vec<Vec<f64>>,
}

/// The whole LASSO path by the LARS homotopy with the LASSO modification (see the
/// module), down to `lambda_min` (or to the least-squares solution when it is $0$).
///
/// At each step, with the active set $\mathcal{A}$ and the signs $s$ of the correlations
/// $c = A^{T}(b - A x)$, all equal to $\pm C$ on $\mathcal{A}$, the coefficients move along
/// $w = (A_{\mathcal{A}}^{T} A_{\mathcal{A}})^{-1} s$, which decreases every active
/// correlation at the same rate, until an inactive correlation reaches $C$ (the column
/// enters) or an active coefficient reaches $0$ (it leaves).
///
/// # Errors
/// [`Error::Shape`] when `b` has not as many entries as `a` has rows,
/// [`Error::Numerical`] when the active columns are linearly dependent.
pub fn lasso_lars_path(a: &ArrayView2<'_, f64>, b: &[f64], lambda_min: f64) -> Result<LarsPath> {
    let (m, n) = check("lasso_lars_path", a, b, lambda_min)?;
    let cols = Columns::new(a);
    let dependent = || Error::Numerical("lasso_lars_path: the active columns are linearly dependent".into());
    let mut x = vec![0.0; n];
    // the correlations c = A^T (b − A x), updated along the path
    let mut c: Vec<f64> = (0..n).map(|j| dot(cols.col(j), b)).collect();
    let Some(j0) = (0..n).max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs())) else {
        return Ok(LarsPath { lambdas: vec![0.0], coefs: vec![x] });
    };
    let mut big_c = c[j0].abs();
    let mut path = LarsPath { lambdas: vec![big_c], coefs: vec![x.clone()] };
    if big_c <= lambda_min || big_c == 0.0 {
        return Ok(path);
    }
    let lambda_min = lambda_min.max(0.0);
    let tiny = 1e-12 * big_c;
    let mut active = vec![j0];
    let mut is_active = vec![false; n];
    is_active[j0] = true;
    let mut chol = Cholesky::default();
    if !chol.push(&[], dot(cols.col(j0), cols.col(j0))) {
        return Err(dependent());
    }
    let mut u = vec![0.0; m];
    let mut aj = vec![0.0; n];
    for _ in 0..8 * (n + m).max(1) {
        let s: Vec<f64> = active.iter().map(|&j| c[j].signum()).collect();
        let w = chol.solve(&s);
        // u = A_A w, a_j = a_j^T u: every active correlation decreases at the rate 1
        u.fill(0.0);
        for (p, &j) in active.iter().enumerate() {
            axpy(w[p], cols.col(j), &mut u);
        }
        for (j, v) in aj.iter_mut().enumerate() {
            *v = dot(cols.col(j), &u);
        }
        let mut gamma = big_c - lambda_min;
        let mut enter = None;
        if active.len() < m.min(n) {
            for j in (0..n).filter(|&j| !is_active[j]) {
                for cand in [(big_c - c[j]) / (1.0 - aj[j]), (big_c + c[j]) / (1.0 + aj[j])] {
                    if cand > tiny && cand < gamma {
                        gamma = cand;
                        enter = Some(j);
                    }
                }
            }
        }
        let mut leave = None;
        for (p, &j) in active.iter().enumerate() {
            let cand = -x[j] / w[p];
            if cand > tiny && cand < gamma {
                gamma = cand;
                leave = Some(p);
                enter = None;
            }
        }
        for (p, &j) in active.iter().enumerate() {
            x[j] += gamma * w[p];
        }
        axpy(-gamma, &aj, &mut c);
        big_c -= gamma;
        if let Some(p) = leave {
            let j = active.remove(p);
            x[j] = 0.0;
            is_active[j] = false;
            // a removal is rare: the factor is rebuilt
            chol = Cholesky::of(active.len(), |p, q| dot(cols.col(active[p]), cols.col(active[q])))
                .ok_or_else(dependent)?;
        } else if let Some(j) = enter {
            let cross: Vec<f64> = active.iter().map(|&i| dot(cols.col(i), cols.col(j))).collect();
            if !chol.push(&cross, dot(cols.col(j), cols.col(j))) {
                return Err(dependent());
            }
            active.push(j);
            is_active[j] = true;
        }
        path.lambdas.push(big_c.max(0.0));
        path.coefs.push(x.clone());
        if big_c <= lambda_min + tiny || active.is_empty() {
            break;
        }
    }
    Ok(path)
}

/// The LASSO solution at `lambda` from the exact path of [`lasso_lars_path`] (linear
/// interpolation between the two breakpoints around `lambda`), as
/// `sklearn.linear_model.LassoLars`.
///
/// # Errors
/// As [`lasso_lars_path`].
pub fn lasso_lars(a: &ArrayView2<'_, f64>, b: &[f64], lambda: f64) -> Result<Vec<f64>> {
    let path = lasso_lars_path(a, b, lambda)?;
    let last = path.lambdas.len() - 1;
    if lambda >= path.lambdas[0] {
        return Ok(path.coefs[0].clone());
    }
    for k in 1..=last {
        if path.lambdas[k] <= lambda {
            let (l0, l1) = (path.lambdas[k - 1], path.lambdas[k]);
            let f = if l0 > l1 { (l0 - lambda) / (l0 - l1) } else { 1.0 };
            return Ok(path.coefs[k - 1].iter().zip(&path.coefs[k]).map(|(u, v)| u + f * (v - u)).collect());
        }
    }
    Ok(path.coefs[last].clone())
}

/// Orthogonal matching pursuit (see the module): at most `n_nonzero` columns enter the
/// support, and the search stops earlier when the squared residual is at most `tol`
/// (when given), as `sklearn.linear_model.orthogonal_mp`.
///
/// # Errors
/// [`Error::Shape`] when `b` has not as many entries as `a` has rows,
/// [`Error::Numerical`] when the selected columns are linearly dependent.
pub fn omp(a: &ArrayView2<'_, f64>, b: &[f64], n_nonzero: usize, tol: Option<f64>) -> Result<Vec<f64>> {
    let (m, n) = check("omp", a, b, 0.0)?;
    let cols = Columns::new(a);
    let mut x = vec![0.0; n];
    let mut support: Vec<usize> = Vec::new();
    let mut in_support = vec![false; n];
    let mut chol = Cholesky::default();
    let mut atb_s: Vec<f64> = Vec::new();
    let mut r = b.to_vec();
    while support.len() < n_nonzero.min(n).min(m) {
        if tol.is_some_and(|t| dot(&r, &r) <= t) {
            break;
        }
        let mut best = None;
        let mut best_c = 0.0f64;
        for j in (0..n).filter(|&j| !in_support[j]) {
            let cj = dot(cols.col(j), &r).abs();
            if cj > best_c {
                best_c = cj;
                best = Some(j);
            }
        }
        let Some(j) = best else {
            break;
        };
        let cross: Vec<f64> = support.iter().map(|&i| dot(cols.col(i), cols.col(j))).collect();
        if !chol.push(&cross, dot(cols.col(j), cols.col(j))) {
            return Err(Error::Numerical("omp: the selected columns are linearly dependent".into()));
        }
        support.push(j);
        in_support[j] = true;
        atb_s.push(dot(cols.col(j), b));
        let z = chol.solve(&atb_s);
        r.copy_from_slice(b);
        for (p, &i) in support.iter().enumerate() {
            x[i] = z[p];
            axpy(-z[p], cols.col(i), &mut r);
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    fn problem() -> (Array2<f64>, Vec<f64>) {
        // a fixed, well-conditioned 8 × 5 problem whose solution has two zeros at λ = 1
        let a = Array2::from_shape_fn((8, 5), |(i, j)| {
            ((i * 7 + j * 3) as f64 * 0.37).sin() + if i == j { 1.0 } else { 0.0 }
        });
        let x0 = [2.0, 0.0, -1.5, 0.0, 0.7];
        let mut b = vec![0.0; 8];
        a.view().apply(&x0, &mut b);
        b.iter_mut().enumerate().for_each(|(i, v)| *v += 0.05 * ((i as f64) * 1.3).cos());
        (a, b)
    }

    fn tight() -> LassoOptions {
        LassoOptions { tol: 1e-14, max_iter: 200_000, ..LassoOptions::default() }
    }

    #[test]
    fn every_solver_reaches_the_same_minimum() {
        let (a, b) = problem();
        let lambda = 1.0;
        let reference = lasso_cd(&a.view(), &b, lambda, &tight()).unwrap();
        assert!(reference.converged);
        let lars = lasso_lars(&a.view(), &b, lambda).unwrap();
        let restart = LassoOptions { restart: true, ..tight() };
        let fits = [
            lasso_ista(&a.view(), &b, lambda, &tight()).unwrap().x,
            lasso_fista(&a.view(), &b, lambda, &tight()).unwrap().x,
            lasso_fista(&a.view(), &b, lambda, &restart).unwrap().x,
            lasso_admm(&a.view(), &b, lambda, &tight()).unwrap().x,
            lars,
        ];
        for x in &fits {
            for (u, v) in x.iter().zip(&reference.x) {
                assert!((u - v).abs() < 1e-6, "{x:?} against {:?}", reference.x);
            }
        }
    }

    #[test]
    fn the_solution_satisfies_the_optimality_conditions() {
        // A^T (b − A x) = λ sign(x) on the support, |·| ≤ λ elsewhere
        let (a, b) = problem();
        let lambda = 0.8;
        let x = lasso_lars(&a.view(), &b, lambda).unwrap();
        let mut r = vec![0.0; b.len()];
        a.view().apply(&x, &mut r);
        r.iter_mut().zip(&b).for_each(|(ri, bi)| *ri = bi - *ri);
        let mut g = vec![0.0; x.len()];
        a.view().apply_adjoint(&r, &mut g);
        for (xj, gj) in x.iter().zip(&g) {
            if *xj == 0.0 {
                assert!(gj.abs() <= lambda + 1e-10);
            } else {
                assert!((gj - lambda * xj.signum()).abs() < 1e-10);
            }
        }
        assert!(lasso_dual_gap(&a.view(), &b, lambda, &x).unwrap() < 1e-10);
    }

    #[test]
    fn above_lambda_max_the_solution_is_zero() {
        let (a, b) = problem();
        let lmax = lasso_lambda_max(&a.view(), &b).unwrap();
        assert!(lasso_cd(&a.view(), &b, lmax, &tight()).unwrap().x.iter().all(|v| *v == 0.0));
        assert!(lasso_lars(&a.view(), &b, 1.5 * lmax).unwrap().iter().all(|v| *v == 0.0));
        let path = lasso_lars_path(&a.view(), &b, 0.0).unwrap();
        assert!((path.lambdas[0] - lmax).abs() < 1e-12 * lmax);
    }

    #[test]
    fn a_function_operator_gives_the_matrix_result() {
        let (a, b) = problem();
        let av = a.view();
        let op = FnOperator::new(
            8,
            5,
            |x: &[f64], y: &mut [f64]| av.apply(x, y),
            |y: &[f64], x: &mut [f64]| av.apply_adjoint(y, x),
        );
        let f1 = lasso_fista(&op, &b, 1.0, &tight()).unwrap();
        let f2 = lasso_fista(&a.view(), &b, 1.0, &tight()).unwrap();
        assert_eq!(f1.x, f2.x);
        assert!((operator_norm_sq(&op, 200) - operator_norm_sq(&av, 200)).abs() < 1e-12);
    }

    #[test]
    fn omp_recovers_an_exactly_sparse_vector() {
        let a = array![[1.0, 0.2, 0.0], [0.0, 1.0, 0.3], [0.1, 0.0, 1.0], [0.5, 0.5, 0.5]];
        let x0 = [0.0, 2.0, -1.0];
        let mut b = vec![0.0; 4];
        a.view().apply(&x0, &mut b);
        let x = omp(&a.view(), &b, 2, None).unwrap();
        assert!(x.iter().zip(&x0).all(|(u, v)| (u - v).abs() < 1e-12));
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let (a, b) = problem();
        assert!(lasso_cd(&a.view(), &b[..3], 1.0, &tight()).is_err());
        assert!(lasso_ista(&a.view(), &b, -1.0, &tight()).is_err());
        let bad = LassoOptions { rho: 0.0, ..tight() };
        assert!(lasso_admm(&a.view(), &b, 1.0, &bad).is_err());
    }
}
