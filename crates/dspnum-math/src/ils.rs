//! Integer least squares on a finite real alphabet: successive interference cancellation,
//! sphere decoding and the K-best search.
//!
//! # Model
//!
//! Given an upper triangular $R \in \mathbb{R}^{n \times n}$ with a positive diagonal,
//! $y \in \mathbb{R}^{n}$ and a finite alphabet $\mathcal{A} \subset \mathbb{R}$, the
//! problem is the closest point of the skewed lattice $\{R x : x \in \mathcal{A}^{n}\}$,
//!
//! $$
//! \hat{x} = \arg\min_{x \in \mathcal{A}^{n}} \|y - R x\|_{2}^{2}
//!         = \arg\min_{x \in \mathcal{A}^{n}} \sum_{i=1}^{n} R_{ii}^{2} \big(c_{i}(x_{i+1}, \dots, x_{n}) - x_{i}\big)^{2},
//! \qquad c_{i} = \frac{y_{i} - \sum_{j > i} R_{ij} x_{j}}{R_{ii}},
//! $$
//!
//! where the $i$-th term only depends on $x_{i}, \dots, x_{n}$: the unknowns are decided from
//! the last to the first, along a tree of depth $n$ whose partial costs never decrease.
//!
//! - [`ils_sic`]: successive interference cancellation (Babai's nearest plane), $x_{i}$ the
//!   point of $\mathcal{A}$ closest to $c_{i}$, from $i = n$ down; $O(n^{2})$, not optimal;
//! - [`ils_sphere`]: the Schnorr–Euchner sphere decoder (ref. 1), (ref. 2): a depth-first search that
//!   visits the children of a node by increasing distance to $c_{i}$ and prunes every
//!   subtree whose partial cost reaches the best complete cost found so far. Its first leaf
//!   is the SIC decision, and it returns the exact minimizer, unless the optional cap on
//!   the visited nodes stops it first ([`IlsSolution::exact`]);
//! - [`ils_kbest`]: the K-best breadth-first search (ref. 3), which keeps the $K$ best partial
//!   decisions at every level: a fixed complexity of $O(n K |\mathcal{A}|)$ nodes, not optimal.
//!
//! Two reductions bring a problem to this form: [`ils_triangularize`], $\|y - H x\|^{2}$ with
//! a tall $H = Q R$ (QR decomposition), and [`ils_quadratic`], a quadratic form
//! $\frac{1}{2} x^{T} G x - b^{T} x$ with $G = R^{T} R$ positive definite, equal to
//! $\frac{1}{2} \|y - R x\|^{2} - \frac{1}{2} \|y\|^{2}$ with $y = R^{-T} b$ (the form of a
//! MAP detection with a ridge or a sparsity penalty on a ternary alphabet).
//!
//! # Examples
//! ```
//! use dspnum_math::ils::{ils_sphere, IlsOptions};
//! use ndarray::array;
//! let r = array![[1.35, -0.22, -0.26], [0.0, 1.02, -0.46], [0.0, 0.0, 1.08]];
//! let y = [0.25, 1.14, -0.57];
//! let s = ils_sphere(&r.view(), &y, &[-1.0, 0.0, 1.0], &IlsOptions::default())?;
//! assert_eq!(s.x, vec![0.0, 1.0, -1.0]);
//! assert!(s.exact);
//! # Ok::<(), dspnum_core::Error>(())
//! ```
//!
//! # References
//!
//! 1. C. P. Schnorr and M. Euchner, "Lattice basis reduction: improved practical algorithms
//!    and solving subset sum problems," *Math. Program.* 66, 181–199, 1994.
//! 2. E. Agrell, T. Eriksson, A. Vardy and K. Zeger, "Closest point search in lattices,"
//!    *IEEE Trans. Inf. Theory* 48(8), 2201–2214, 2002.
//! 3. Z. Guo and P. Nilsson, "Algorithm and implementation of the K-best sphere decoding for
//!    MIMO detection," *IEEE J. Sel. Areas Commun.* 24(3), 491–503, 2006.

use crate::C64;
use crate::linalg::{cholesky, qr};
use dspnum_core::{Error, Result};
use ndarray::{Array2, ArrayView2};

/// The options of [`ils_sphere`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IlsOptions {
    /// The largest number of visited nodes; `None` searches until the optimum is certified.
    pub max_nodes: Option<usize>,
    /// The initial squared radius: only the points with $\|y - R x\|^{2}$ below it are
    /// searched; `None` starts from an infinite radius.
    pub radius_sq: Option<f64>,
}

/// A decision of the integer least-squares solvers.
#[derive(Clone, Debug, PartialEq)]
pub struct IlsSolution {
    /// The decided points $\hat{x} \in \mathcal{A}^{n}$.
    pub x: Vec<f64>,
    /// Their indices in the alphabet as given.
    pub labels: Vec<usize>,
    /// The cost $\|y - R \hat{x}\|^{2}$.
    pub cost: f64,
    /// The nodes of the tree visited (one per level for [`ils_sic`]).
    pub nodes: usize,
    /// Whether $\hat{x}$ is certified to be the minimizer: always for a complete sphere
    /// search, never for SIC and K-best, which may still return it.
    pub exact: bool,
}

fn check(name: &str, r: &ArrayView2<'_, f64>, y: &[f64], alphabet: &[f64]) -> Result<usize> {
    let n = r.nrows();
    if r.ncols() != n || y.len() != n {
        return Err(Error::Shape(format!("{name}: R is {}×{} and y has {} values", n, r.ncols(), y.len())));
    }
    if alphabet.is_empty() || alphabet.iter().any(|a| !a.is_finite()) {
        return Err(Error::Config(format!("{name}: the alphabet must be non-empty and finite")));
    }
    if (0..n).any(|i| !(r[[i, i]] > 0.0 && r[[i, i]].is_finite())) {
        return Err(Error::Config(format!("{name}: the diagonal of R must be positive and finite")));
    }
    Ok(n)
}

/// The center $c_{i}$ of level `i` given the decisions on the levels above.
fn center(r: &ArrayView2<'_, f64>, y: &[f64], x: &[f64], i: usize) -> f64 {
    let s: f64 = (i + 1..x.len()).map(|j| r[[i, j]] * x[j]).sum();
    (y[i] - s) / r[[i, i]]
}

/// The alphabet indices sorted by increasing distance to `c` (ties: the order given).
fn by_distance(alphabet: &[f64], c: f64) -> Vec<usize> {
    let mut idx = Vec::with_capacity(alphabet.len());
    sort_by_distance(&mut idx, alphabet, c);
    idx
}

/// [`by_distance`] into a buffer that is reused from node to node.
fn sort_by_distance(idx: &mut Vec<usize>, alphabet: &[f64], c: f64) {
    idx.clear();
    idx.extend(0..alphabet.len());
    idx.sort_by(|&p, &q| (alphabet[p] - c).abs().total_cmp(&(alphabet[q] - c).abs()));
}

fn cost(r: &ArrayView2<'_, f64>, y: &[f64], x: &[f64]) -> f64 {
    (0..x.len()).map(|i| (y[i] - (i..x.len()).map(|j| r[[i, j]] * x[j]).sum::<f64>()).powi(2)).sum()
}

/// Successive interference cancellation (see the module).
///
/// # Errors
/// [`Error::Shape`] when `r` is not square or `y` has another size, [`Error::Config`]
/// for an empty or non-finite alphabet or a diagonal of `r` that is not positive.
pub fn ils_sic(r: &ArrayView2<'_, f64>, y: &[f64], alphabet: &[f64]) -> Result<IlsSolution> {
    let n = check("ils_sic", r, y, alphabet)?;
    let mut x = vec![0.0; n];
    let mut labels = vec![0; n];
    for i in (0..n).rev() {
        let l = by_distance(alphabet, center(r, y, &x, i))[0];
        labels[i] = l;
        x[i] = alphabet[l];
    }
    Ok(IlsSolution { cost: cost(r, y, &x), x, labels, nodes: n, exact: false })
}

/// The Schnorr–Euchner sphere decoder (see the module). When the node cap stops the
/// search, the best leaf found is returned with `exact == false` (the SIC decision if
/// no leaf was reached).
///
/// # Errors
/// As [`ils_sic`], and [`Error::Numerical`] when no point lies within `opts.radius_sq`.
pub fn ils_sphere(r: &ArrayView2<'_, f64>, y: &[f64], alphabet: &[f64], opts: &IlsOptions) -> Result<IlsSolution> {
    let n = check("ils_sphere", r, y, alphabet)?;
    if n == 0 {
        return Ok(IlsSolution { x: vec![], labels: vec![], cost: 0.0, nodes: 0, exact: true });
    }
    let q = alphabet.len();
    let mut best_cost = opts.radius_sq.unwrap_or(f64::INFINITY);
    let mut best: Option<Vec<usize>> = None;
    let mut x = vec![0.0; n];
    let mut lab = vec![0usize; n];
    let mut order: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut pos = vec![0usize; n];
    let mut base = vec![0.0f64; n]; // the cost of the levels above i
    let mut centers = vec![0.0f64; n];
    let mut nodes = 0usize;
    let mut capped = false;
    let mut i = n - 1;
    centers[i] = center(r, y, &x, i);
    order[i] = by_distance(alphabet, centers[i]);
    'search: loop {
        if pos[i] >= q {
            if i == n - 1 {
                break;
            }
            i += 1;
            pos[i] += 1;
            continue;
        }
        let l = order[i][pos[i]];
        let d = r[[i, i]] * (centers[i] - alphabet[l]);
        let c = base[i] + d * d;
        if c >= best_cost {
            // the next siblings are farther from the center: the level is done
            pos[i] = q;
            continue;
        }
        if opts.max_nodes.is_some_and(|m| nodes >= m) {
            capped = true;
            break 'search;
        }
        nodes += 1;
        x[i] = alphabet[l];
        lab[i] = l;
        if i == 0 {
            best_cost = c;
            best = Some(lab.clone());
            pos[0] = q;
        } else {
            i -= 1;
            base[i] = c;
            centers[i] = center(r, y, &x, i);
            sort_by_distance(&mut order[i], alphabet, centers[i]);
            pos[i] = 0;
        }
    }
    match best {
        Some(labels) => {
            let x: Vec<f64> = labels.iter().map(|&l| alphabet[l]).collect();
            Ok(IlsSolution { cost: cost(r, y, &x), x, labels, nodes, exact: !capped })
        }
        None if capped => {
            let mut s = ils_sic(r, y, alphabet)?;
            s.nodes = nodes;
            Ok(s)
        }
        None => Err(Error::Numerical("ils_sphere: no point of the lattice lies within the radius".into())),
    }
}

/// The K-best breadth-first search, keeping `k` ≥ 1 partial decisions per level (see the
/// module).
///
/// # Errors
/// As [`ils_sic`], and [`Error::Config`] for `k == 0`.
pub fn ils_kbest(r: &ArrayView2<'_, f64>, y: &[f64], alphabet: &[f64], k: usize) -> Result<IlsSolution> {
    let n = check("ils_kbest", r, y, alphabet)?;
    if k == 0 {
        return Err(Error::Config("ils_kbest: k must be ≥ 1".into()));
    }
    // a partial decision: (cost, labels of the levels i..n, stored from the last)
    let mut paths: Vec<(f64, Vec<usize>)> = vec![(0.0, Vec::new())];
    let mut x = vec![0.0; n];
    let mut nodes = 0;
    for i in (0..n).rev() {
        let mut children = Vec::with_capacity(paths.len() * alphabet.len());
        for (c, labels) in &paths {
            for (p, &l) in labels.iter().enumerate() {
                x[n - 1 - p] = alphabet[l];
            }
            let ci = center(r, y, &x, i);
            for (l, a) in alphabet.iter().enumerate() {
                let d = r[[i, i]] * (ci - a);
                let mut lab = labels.clone();
                lab.push(l);
                children.push((c + d * d, lab));
            }
        }
        nodes += children.len();
        children.sort_by(|a, b| a.0.total_cmp(&b.0));
        children.truncate(k);
        paths = children;
    }
    let (c, rev) = paths.swap_remove(0);
    let labels: Vec<usize> = rev.into_iter().rev().collect();
    let x: Vec<f64> = labels.iter().map(|&l| alphabet[l]).collect();
    Ok(IlsSolution { x, labels, cost: c, nodes, exact: false })
}

/// The triangular form of $\|y - H x\|^{2}$ for a tall $H$ ($m \ge n$, full column rank):
/// $H = Q R$ by [`qr`], and $(R, Q^{T} y)$; the two costs differ by
/// $\|y\|^{2} - \|Q^{T} y\|^{2}$, which does not depend on $x$.
///
/// # Errors
/// [`Error::Shape`] when $m < n$ or `y` has not $m$ values, [`Error::Numerical`] when
/// $H$ is rank deficient.
pub fn ils_triangularize(h: &ArrayView2<'_, f64>, y: &[f64]) -> Result<(Array2<f64>, Vec<f64>)> {
    let (m, n) = h.dim();
    if m < n || y.len() != m {
        return Err(Error::Shape(format!("ils_triangularize: H is {m}×{n} and y has {} values", y.len())));
    }
    let hc = h.mapv(|v| C64::new(v, 0.0));
    let (q, rc) = qr(&hc.view())?;
    let r = Array2::from_shape_fn((n, n), |(i, j)| rc[[i, j]].re);
    if (0..n).any(|i| r[[i, i]] <= 1e-300 * (1.0 + r[[0, 0]])) {
        return Err(Error::Numerical("ils_triangularize: H is rank deficient".into()));
    }
    let z = (0..n).map(|j| (0..m).map(|i| q[[i, j]].re * y[i]).sum()).collect();
    Ok((r, z))
}

/// The triangular form of the quadratic form $\frac{1}{2} x^{T} G x - b^{T} x$, $G$
/// symmetric positive definite: $G = R^{T} R$ ($R = L^{T}$, $L$ the factor of
/// [`cholesky`]) and $y = R^{-T} b$ (see the module).
///
/// # Errors
/// [`Error::Shape`] for a non-square `g` or a `b` of another size,
/// [`Error::Numerical`] when `g` is not positive definite.
pub fn ils_quadratic(g: &ArrayView2<'_, f64>, b: &[f64]) -> Result<(Array2<f64>, Vec<f64>)> {
    let n = g.nrows();
    if g.ncols() != n || b.len() != n {
        return Err(Error::Shape(format!("ils_quadratic: G is {n}×{} and b has {} values", g.ncols(), b.len())));
    }
    let l = cholesky(&g.mapv(|v| C64::new(v, 0.0)).view())?;
    let r = Array2::from_shape_fn((n, n), |(i, j)| l[[j, i]].re);
    // y = L^{-1} b by forward substitution
    let mut y = vec![0.0; n];
    for i in 0..n {
        let s: f64 = (0..i).map(|j| l[[i, j]].re * y[j]).sum();
        y[i] = (b[i] - s) / l[[i, i]].re;
    }
    Ok((r, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspnum_core::rng::Rng;
    use ndarray::array;

    fn brute(r: &ArrayView2<'_, f64>, y: &[f64], alphabet: &[f64]) -> f64 {
        let n = y.len();
        let q = alphabet.len();
        let mut best = f64::INFINITY;
        for code in 0..q.pow(n as u32) {
            let mut c = code;
            let x: Vec<f64> = (0..n)
                .map(|_| {
                    let v = alphabet[c % q];
                    c /= q;
                    v
                })
                .collect();
            best = best.min(cost(r, y, &x));
        }
        best
    }

    fn random_problem(rng: &mut Rng, n: usize) -> (Array2<f64>, Vec<f64>) {
        let r = Array2::from_shape_fn((n, n), |(i, j)| match j.cmp(&i) {
            std::cmp::Ordering::Less => 0.0,
            std::cmp::Ordering::Equal => 0.3 + rng.uniform(),
            std::cmp::Ordering::Greater => rng.gaussian(),
        });
        let y = (0..n).map(|_| 2.0 * rng.gaussian()).collect();
        (r, y)
    }

    #[test]
    fn the_sphere_decoder_finds_the_exhaustive_minimum() {
        let mut rng = Rng::new(7);
        for alphabet in [vec![-1.0, 0.0, 1.0], vec![-3.0, -1.0, 1.0, 3.0], vec![0.5, -2.0]] {
            for n in 1..=6 {
                for _ in 0..20 {
                    let (r, y) = random_problem(&mut rng, n);
                    let s = ils_sphere(&r.view(), &y, &alphabet, &IlsOptions::default()).unwrap();
                    let want = brute(&r.view(), &y, &alphabet);
                    assert!(s.exact && (s.cost - want).abs() <= 1e-9 * (1.0 + want), "{} against {want}", s.cost);
                    // K-best with K = |A|^n is exhaustive too
                    let kb = ils_kbest(&r.view(), &y, &alphabet, alphabet.len().pow(n as u32)).unwrap();
                    assert!((kb.cost - want).abs() <= 1e-9 * (1.0 + want));
                    // SIC and a small K-best are never better than the optimum
                    assert!(ils_sic(&r.view(), &y, &alphabet).unwrap().cost >= want - 1e-12);
                    assert!(ils_kbest(&r.view(), &y, &alphabet, 2).unwrap().cost >= want - 1e-12);
                }
            }
        }
    }

    #[test]
    fn the_toy_tree_of_the_module_is_searched_in_few_nodes() {
        let r = array![[1.35, -0.22, -0.26], [0.0, 1.02, -0.46], [0.0, 0.0, 1.08]];
        let y = [0.25, 1.14, -0.57];
        let s = ils_sphere(&r.view(), &y, &[-1.0, 0.0, 1.0], &IlsOptions::default()).unwrap();
        assert_eq!(s.labels, vec![1, 2, 0]);
        assert!(s.nodes < 27, "{} nodes", s.nodes);
        // the first leaf is the SIC decision, here already optimal
        assert_eq!(ils_sic(&r.view(), &y, &[-1.0, 0.0, 1.0]).unwrap().x, s.x);
    }

    #[test]
    fn a_node_cap_or_a_radius_limits_the_search() {
        let mut rng = Rng::new(3);
        let (r, y) = random_problem(&mut rng, 12);
        let capped =
            ils_sphere(&r.view(), &y, &[-1.0, 0.0, 1.0], &IlsOptions { max_nodes: Some(5), radius_sq: None }).unwrap();
        assert!(!capped.exact && capped.nodes <= 5);
        let tiny = IlsOptions { max_nodes: None, radius_sq: Some(1e-9) };
        assert!(ils_sphere(&r.view(), &y, &[-1.0, 0.0, 1.0], &tiny).is_err());
    }

    #[test]
    fn the_reductions_keep_the_minimizer() {
        let mut rng = Rng::new(11);
        let h = Array2::from_shape_fn((7, 4), |_| rng.gaussian());
        let yh: Vec<f64> = (0..7).map(|_| rng.gaussian()).collect();
        let (r, z) = ils_triangularize(&h.view(), &yh).unwrap();
        let alphabet = [-1.0, 0.0, 1.0];
        let s = ils_sphere(&r.view(), &z, &alphabet, &IlsOptions::default()).unwrap();
        // the cost in H differs by a constant: compare the minimizers on all 81 points
        let full = |x: &[f64]| -> f64 {
            (0..7).map(|i| (yh[i] - (0..4).map(|j| h[[i, j]] * x[j]).sum::<f64>()).powi(2)).sum()
        };
        let best = (0..81)
            .map(|c: usize| (0..4).map(|k| alphabet[(c / 3usize.pow(k)) % 3]).collect::<Vec<_>>())
            .map(|x| full(&x))
            .fold(f64::INFINITY, f64::min);
        assert!((full(&s.x) - best).abs() < 1e-9);
        // a quadratic form: ½ x^T G x − b^T x = ½‖y − R x‖² − ½‖y‖²
        let g = h.t().dot(&h);
        let b: Vec<f64> = (0..4).map(|_| rng.gaussian()).collect();
        let (r, y) = ils_quadratic(&g.view(), &b).unwrap();
        let x = [1.0, -1.0, 0.0, 1.0];
        let q = 0.5 * (0..4).map(|i| x[i] * (0..4).map(|j| g[[i, j]] * x[j]).sum::<f64>()).sum::<f64>()
            - (0..4).map(|i| b[i] * x[i]).sum::<f64>();
        let via = 0.5 * cost(&r.view(), &y, &x) - 0.5 * y.iter().map(|v| v * v).sum::<f64>();
        assert!((q - via).abs() < 1e-10);
    }
}
