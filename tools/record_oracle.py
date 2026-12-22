"""Record the outputs of NumPy and SciPy (and of scikit-learn for the sparse solvers) that
the oracle tests of dspnum compare with.

    just oracle            # every module
    just oracle special    # one module

The recipe runs this script with `uv run --no-project` at the versions it pins, so that
the files do not depend on the environment of the machine. Every module of dspnum that
has NumPy or SciPy equivalents gets one file, `tests/oracle/<module>.json`:

    {"module": …, "numpy": …, "scipy": …, "python": …, "command": …,
     "cases": {"<case>": {"reference": "<the NumPy/SciPy call>", "inputs": {…},
                          "output": …}}}

A complex array is `{"re": […], "im": […]}`, a matrix a list of rows. The inputs are
drawn once from `numpy.random.default_rng(<seed of the module>)` and stored, so that the
Rust test (`tests/src/<module>.rs`) reads them rather than drawing them again; the
tolerances are written in the Rust test. The files are recorded once, then committed:
CI reads them and never installs NumPy or SciPy.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate, linalg, optimize, signal, special, stats

# chebwin warns below 45 dB of attenuation, which the oracle records on purpose
warnings.filterwarnings("ignore", message="This window is not suitable")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "oracle"
COMMAND = "just oracle"


# ----------------------------------------------------------------- encoding


def enc(v):
    """A value as JSON: complex arrays split in `re` and `im`, NumPy scalars as Python."""
    if isinstance(v, dict):
        return {k: enc(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [enc(x) for x in v]
    if isinstance(v, np.ndarray):
        if np.iscomplexobj(v):
            return {"re": v.real.tolist(), "im": v.imag.tolist()}
        return v.tolist()
    if isinstance(v, (complex, np.complexfloating)):
        return {"re": float(v.real), "im": float(v.imag)}
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def case(reference: str, inputs: dict, output) -> dict:
    return {"reference": reference, "inputs": enc(inputs), "output": enc(output)}


def cnoise(rng, *shape) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ----------------------------------------------------------------- dspnum-math


def m_root() -> dict:
    rng = np.random.default_rng(1)
    theta = rng.uniform(-10, 10, 20)
    x = np.concatenate([[0.0, 1.0, -2.0, 0.5], rng.uniform(-6, 6, 16)])
    z = cnoise(rng, 64)
    xd = rng.uniform(-12, 12, 20)
    p = rng.dirichlet(np.ones(8))
    p[3] = 0.0
    p /= p.sum()
    return {
        "cis": case("numpy.exp(1j * theta)", {"theta": theta}, np.exp(1j * theta)),
        "sinc": case("numpy.sinc(x)", {"x": x}, np.sinc(x)),
        "power": case("numpy.mean(abs(x)**2)", {"x": z}, np.mean(np.abs(z) ** 2)),
        "energy": case("numpy.sum(abs(x)**2)", {"x": z}, np.sum(np.abs(z) ** 2)),
        "diric_odd": case("scipy.special.diric(x, 7)", {"x": xd, "n": 7}, special.diric(xd, 7)),
        "diric_even": case("scipy.special.diric(x, 8)", {"x": xd, "n": 8}, special.diric(xd, 8)),
        "entropy": case("scipy.stats.entropy(p, base=2)", {"p": p}, stats.entropy(p, base=2)),
        "signal_power": case(
            "numpy.mean(abs(x)**2, axis=1)",
            {"x": z.reshape(4, 16)},
            np.mean(np.abs(z.reshape(4, 16)) ** 2, axis=1),
        ),
    }


def m_special() -> dict:
    rng = np.random.default_rng(2)
    x = np.concatenate(
        [[0.0, 0.1, 0.46875, 0.5, 1.0, 1.9, 2.0, 2.1, 3.5, 4.0, 6.0], rng.uniform(-5, 5, 24)]
    )
    xt = np.array([0.3, 1.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 26.0])  # the tail of erfc
    y = np.array([1e-12, 1e-6, 0.01, 0.3, 0.9, 1.0, 1.5, 1.99])
    # the neighbourhood of 1, where the inverse vanishes, both sides of 1/2 and the tails
    yh = np.array([1 - 1e-12, 1 + 1e-12, 1 - 1e-6, 1 + 1e-4, 0.4999, 0.5001, 1e-300, 2 - 1e-15])
    pq = np.array([1e-12, 1e-6, 1e-3, 0.05, 0.3, 0.5, 0.7, 0.999])
    xf = np.concatenate(
        [[0.1, 0.5, 1.0, 1.4999, 1.5, 2.0, 3.7, 10.0, 31.4, -2.5], rng.uniform(0, 40, 10)]
    )
    xj = np.concatenate(
        [[0.0, 0.0628, 1.0, 2.404825557695773, 5.0, 10.0, 30.0, -3.0], rng.uniform(0, 50, 10)]
    )
    xi = np.array([0.0, 0.5, 1.0, 5.0, 10.0, 30.0, 59.9, 60.1, 100.0, 1e3, 1e5, -2.0])
    nuk = np.array([0.0, 0.5, 1.0, 2.5, 7.0, 0.0, 1.0, 3.3, 10.0])
    xk = np.array([0.01, 0.3, 1.0, 2.0, 5.0, 40.0, 100.0, 0.5, 20.0])
    xg = np.array([0.5, 1.0, 2.0, 3.7, 10.0, 100.5, 1e3, 0.01])
    ag = np.array([2.5, 10.0, 10.0, 20.0, 0.5, 1.0, 3.0, 50.0])
    xa = np.array([1.0, 6.2, 20.0, 5.0, 30.0, 0.5, 2.0, 60.0])
    ab = np.array([0.5, 2.0, 5.0, 1.0, 30.0, 100.0])
    bb = np.array([0.5, 3.0, 2.0, 7.0, 40.0, 80.0])
    xb = np.array([0.3, 0.1, 0.9, 0.5, 0.45, 0.6])
    qb = np.array([0.01, 0.2, 0.5, 0.8, 0.95, 0.999])
    xe = np.array([1e-3, 0.3, 1.0, 2.5, 10.0, 50.0])
    n_bin, p_bin = 40, 0.3
    xh = rng.uniform(-3, 3, 8)
    return {
        "erf": case("scipy.special.erf(x)", {"x": x}, special.erf(x)),
        "erfc": case(
            "scipy.special.erfc(x)",
            {"x": np.concatenate([x, xt])},
            special.erfc(np.concatenate([x, xt])),
        ),
        "erfcinv": case("scipy.special.erfcinv(y)", {"y": y}, special.erfcinv(y)),
        "erfcinv_hard": case("scipy.special.erfcinv(y)", {"y": yh}, special.erfcinv(yh)),
        "qfunc": case(
            "scipy.stats.norm.sf(x)",
            {"x": np.concatenate([x, xt])},
            stats.norm.sf(np.concatenate([x, xt])),
        ),
        "qfuncinv": case("scipy.stats.norm.isf(p)", {"p": pq}, stats.norm.isf(pq)),
        "normal_pdf": case("scipy.stats.norm.pdf(x)", {"x": x}, stats.norm.pdf(x)),
        "fresnel": case(
            "scipy.special.fresnel(x) -> (S, C)",
            {"x": xf},
            {"s": special.fresnel(xf)[0], "c": special.fresnel(xf)[1]},
        ),
        "bessel_j0": case("scipy.special.j0(x)", {"x": xj}, special.j0(xj)),
        "bessel_i0e": case("scipy.special.i0e(x)", {"x": xi}, special.i0e(xi)),
        "bessel_k": case("scipy.special.kv(nu, x)", {"nu": nuk, "x": xk}, special.kv(nuk, xk)),
        "ln_bessel_k": case(
            "numpy.log(scipy.special.kve(nu, x)) - x",
            {"nu": nuk, "x": xk},
            np.log(special.kve(nuk, xk)) - xk,
        ),
        "ln_gamma": case("scipy.special.gammaln(x)", {"x": xg}, special.gammaln(xg)),
        "gamma_p": case(
            "scipy.special.gammainc(a, x)", {"a": ag, "x": xa}, special.gammainc(ag, xa)
        ),
        "ln_binomial_pmf": case(
            "scipy.stats.binom.logpmf(numpy.arange(n + 1), n, p)",
            {"n": n_bin, "p": p_bin},
            stats.binom.logpmf(np.arange(n_bin + 1), n_bin, p_bin),
        ),
        "beta_inc": case(
            "scipy.special.betainc(a, b, x)",
            {"a": ab, "b": bb, "x": xb},
            special.betainc(ab, bb, xb),
        ),
        "beta_inv": case(
            "scipy.special.betaincinv(a, b, q)",
            {"a": ab, "b": bb, "q": qb},
            special.betaincinv(ab, bb, qb),
        ),
        "expint_e1": case("scipy.special.exp1(x)", {"x": xe}, special.exp1(xe)),
        "hermite_h": case(
            "scipy.special.eval_hermite(n, x)",
            {"n": [0, 1, 2, 3, 5, 8, 12, 20], "x": xh},
            special.eval_hermite(np.array([0, 1, 2, 3, 5, 8, 12, 20]), xh),
        ),
    }


def m_fft() -> dict:
    rng = np.random.default_rng(3)
    out = {}
    for n in (1, 7, 64, 100, 243):
        x = cnoise(rng, n)
        out[f"forward_{n}"] = case("numpy.fft.fft(x)", {"x": x}, np.fft.fft(x))
        out[f"inverse_{n}"] = case("numpy.fft.ifft(x)", {"x": x}, np.fft.ifft(x))
        out[f"unitary_forward_{n}"] = case(
            'numpy.fft.fft(x, norm="ortho")', {"x": x}, np.fft.fft(x, norm="ortho")
        )
        out[f"unitary_inverse_{n}"] = case(
            'numpy.fft.ifft(x, norm="ortho")', {"x": x}, np.fft.ifft(x, norm="ortho")
        )
        out[f"fftshift_{n}"] = case("numpy.fft.fftshift(x)", {"x": x}, np.fft.fftshift(x))
        out[f"fftfreq_{n}"] = case(
            "numpy.fft.fftfreq(n, d)", {"n": n, "d": 0.125}, np.fft.fftfreq(n, 0.125)
        )
        out[f"angular_{n}"] = case(
            "2 pi numpy.fft.fftfreq(n, 1 / fs)",
            {"n": n, "fs": 40.0},
            2 * np.pi * np.fft.fftfreq(n, 1 / 40.0),
        )
    x32 = (rng.standard_normal(128) + 1j * rng.standard_normal(128)).astype(np.complex64)
    out["fft_f32"] = case(
        "numpy.fft.fft(x.astype(complex64))", {"x": x32.astype(complex)}, np.fft.fft(x32)
    )
    out["ifft_f32_unnormalized"] = case(
        "n * numpy.fft.ifft(x.astype(complex64))",
        {"x": x32.astype(complex)},
        128 * np.fft.ifft(x32),
    )
    x = cnoise(rng, 48)
    h = cnoise(rng, 48)
    out["filter"] = case(
        "numpy.fft.ifft(numpy.fft.fft(x) * h)", {"x": x, "h": h}, np.fft.ifft(np.fft.fft(x) * h)
    )
    return out


def m_linalg() -> dict:
    rng = np.random.default_rng(4)
    a = cnoise(rng, 5, 3)
    b = cnoise(rng, 3, 4)
    v = cnoise(rng, 3)
    g = cnoise(rng, 6, 4)
    hpd = g.conj().T @ g + 0.5 * np.eye(4)
    rhs = cnoise(rng, 4, 2)
    lchol = np.linalg.cholesky(hpd)
    sq = cnoise(rng, 6, 6)
    lower, diag, upper = rng.uniform(-1, 1, 7), rng.uniform(3, 5, 7), rng.uniform(-1, 1, 7)
    lower[0] = upper[-1] = 0.0
    trhs = cnoise(rng, 7)
    banded = np.array([np.r_[0.0, upper[:-1]], diag, np.r_[lower[1:], 0.0]])
    ar = rng.standard_normal((12, 4))
    br = rng.standard_normal(12)
    an = np.abs(rng.standard_normal((10, 3)))
    bn = rng.standard_normal(10)
    eig = np.linalg.eigvals(sq)
    # the powers of t on [0, 1]: a condition number of about 4e6
    aill = np.vander(np.linspace(0, 1, 30), 10, increasing=True)
    bill = np.sin(5 * aill[:, 1])
    # more columns than rows, of very different scales: dspnum 0.1.2 looped for ever
    aw = np.array(
        [
            [-15.9, -0.000276, 9.77e-05, -130000.0],
            [-94.1, 0.000162, 8.28e-05, 60800.0],
        ]
    )
    bw = np.array([0.495, 0.416])
    asm = 1e-13 * an  # no scale is negligible by itself
    return {
        "hermitian": case("a.conj().T", {"a": a}, a.conj().T),
        "matmul": case("numpy.matmul(a, b)", {"a": a, "b": b}, a @ b),
        "matvec": case("numpy.matmul(b, v)", {"a": b.T, "v": v}, b.T @ v),
        "gram": case("a.conj().T @ a", {"a": a}, a.conj().T @ a),
        "identity": case("numpy.eye(n)", {"n": 4}, np.eye(4)),
        "cholesky": case("numpy.linalg.cholesky(a)", {"a": hpd}, lchol),
        "solve_hpd": case(
            'scipy.linalg.solve(a, b, assume_a="pos")',
            {"a": hpd, "b": rhs},
            linalg.solve(hpd, rhs, assume_a="pos"),
        ),
        "solve_cholesky": case(
            "scipy.linalg.cho_solve((l, True), b)",
            {"l": lchol, "b": rhs},
            linalg.cho_solve((lchol, True), rhs),
        ),
        "inverse_hpd": case("numpy.linalg.inv(a)", {"a": hpd}, np.linalg.inv(hpd)),
        "log2_det_hpd": case(
            "numpy.linalg.slogdet(a)[1] / log(2)", {"a": hpd}, np.linalg.slogdet(hpd)[1] / np.log(2)
        ),
        "qr": case(
            'numpy.linalg.qr(a, mode="reduced")',
            {"a": g},
            dict(zip(("q", "r"), np.linalg.qr(g, mode="reduced"), strict=True)),
        ),
        "svd": case(
            "numpy.linalg.svd(a, full_matrices=False)[1]",
            {"a": g},
            np.linalg.svd(g, full_matrices=False)[1],
        ),
        "eigenvalues": case("numpy.linalg.eigvals(a)", {"a": sq}, eig),
        "solve_tridiagonal": case(
            "scipy.linalg.solve_banded((1, 1), [upper, diag, lower], rhs)",
            {"lower": lower, "diag": diag, "upper": upper, "rhs": trhs},
            linalg.solve_banded((1, 1), banded, trhs),
        ),
        "lstsq": case(
            "numpy.linalg.lstsq(a, b)[0]",
            {"a": ar, "b": br},
            np.linalg.lstsq(ar, br, rcond=None)[0],
        ),
        "lstsq_ill_conditioned": case(
            "numpy.linalg.lstsq(a, b)[0]",
            {"a": aill, "b": bill},
            np.linalg.lstsq(aill, bill, rcond=None)[0],
        ),
        "nnls": case("scipy.optimize.nnls(a, b)[0]", {"a": an, "b": bn}, optimize.nnls(an, bn)[0]),
        "nnls_wide": case(
            "scipy.optimize.nnls(a, b)[0]", {"a": aw, "b": bw}, optimize.nnls(aw, bw)[0]
        ),
        "nnls_small": case(
            "scipy.optimize.nnls(a, b)[0]", {"a": asm, "b": bn}, optimize.nnls(asm, bn)[0]
        ),
        "nnls_minimax": case(
            "scipy.optimize.linprog: min t, -t <= a x - b <= t, x >= 0 (the objective t)",
            {"a": an, "b": bn},
            minimax(an, bn),
        ),
    }


def minimax(a: np.ndarray, b: np.ndarray) -> float:
    """The smallest largest residual of a non-negative fit, by linear programming."""
    m, n = a.shape
    c = np.r_[np.zeros(n), 1.0]
    ones = np.ones((m, 1))
    a_ub = np.block([[a, -ones], [-a, -ones]])
    b_ub = np.r_[b, -b]
    res = optimize.linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=[(0, None)] * (n + 1), method="highs")
    return float(res.x[-1])


def m_polynomial() -> dict:
    rng = np.random.default_rng(5)
    c = rng.standard_normal(9)
    cc = cnoise(rng, 7)
    z = cnoise(rng, 5)
    wilkinson = np.poly(np.arange(1, 11))[::-1]
    double = np.poly([0.5, 0.5, -2.0, 3.0])[::-1]
    return {
        # dspnum takes the lowest power first, NumPy the highest
        "roots": case("numpy.roots(c[::-1])", {"c": c}, np.roots(c[::-1])),
        "roots_wilkinson": case(
            "numpy.roots(c[::-1])", {"c": wilkinson}, np.roots(wilkinson[::-1])
        ),
        "roots_double": case("numpy.roots(c[::-1])", {"c": double}, np.roots(double[::-1])),
        "complex_roots": case("numpy.roots(c[::-1])", {"c": cc}, np.roots(cc[::-1])),
        "evaluate": case("numpy.polyval(c[::-1], z)", {"c": cc, "z": z}, np.polyval(cc[::-1], z)),
    }


def m_quadrature() -> dict:
    rng = np.random.default_rng(6)
    v = rng.standard_normal(33)
    out = {
        "trapezoid_uniform": case(
            "scipy.integrate.trapezoid(v, dx=h)", {"v": v, "h": 0.1}, integrate.trapezoid(v, dx=0.1)
        ),
        # cos(3t) e^{t/2} on [0, 2] sampled at n + 1 points (n even): the composite rule
        "simpson": case(
            "scipy.integrate.simpson(f(t), x=t), t = numpy.linspace(a, b, n + 1)",
            {"a": 0.0, "b": 2.0, "n": 16},
            integrate.simpson(
                np.cos(3 * np.linspace(0, 2, 17)) * np.exp(np.linspace(0, 2, 17) / 2),
                x=np.linspace(0, 2, 17),
            ),
        ),
    }
    for n in (1, 2, 5, 20, 64):
        t, w = np.polynomial.hermite.hermgauss(n)
        out[f"gauss_hermite_{n}"] = case(
            "numpy.polynomial.hermite.hermgauss(n)", {"n": n}, {"t": t, "w": w}
        )
        t, w = np.polynomial.legendre.leggauss(n)
        out[f"gauss_legendre_{n}"] = case(
            "numpy.polynomial.legendre.leggauss(n)", {"n": n}, {"t": t, "w": w}
        )
        t, w = np.polynomial.chebyshev.chebgauss(n)
        out[f"gauss_chebyshev_{n}"] = case(
            "numpy.polynomial.chebyshev.chebgauss(n)", {"n": n}, {"t": t, "w": w}
        )
    return out


def m_search() -> dict:
    f = "cos(x) - x"
    root = optimize.brentq(lambda x: np.cos(x) - x, 0.0, 1.0, xtol=1e-15, rtol=1e-15)
    # the maximiser of sin(x) e^{-x/4} on [0, 3]: the zero of its derivative
    arg = optimize.minimize_scalar(
        lambda x: -np.sin(x) * np.exp(-x / 4),
        bounds=(0, 3),
        method="bounded",
        options={"xatol": 1e-12},
    ).x
    vals = np.random.default_rng(7).standard_normal(50)
    return {
        "bisect": case(
            f"scipy.optimize.bisect({f}, 0, 1)",
            {"lo": 0.0, "hi": 1.0},
            optimize.bisect(lambda x: np.cos(x) - x, 0.0, 1.0, xtol=1e-15),
        ),
        "regula_falsi": case(f"scipy.optimize.brentq({f}, 0, 1)", {"a": 0.0, "b": 1.0}, root),
        "golden_max": case(
            'scipy.optimize.minimize_scalar(-sin(x) exp(-x/4), method="bounded")',
            {"a": 0.0, "b": 3.0},
            arg,
        ),
        "gcd": case(
            "numpy.gcd(a, b)",
            {"a": [12, 1071, 17, 0, 1 << 20], "b": [18, 462, 5, 9, 3 << 12]},
            np.gcd([12, 1071, 17, 0, 1 << 20], [18, 462, 5, 9, 3 << 12]),
        ),
        "argmax": case(
            "numpy.argmax(v), numpy.max(v)",
            {"v": vals},
            {"index": int(np.argmax(vals)), "value": float(np.max(vals))},
        ),
    }


def m_sequences() -> dict:
    rng = np.random.default_rng(8)
    out = {}
    # the primitive polynomials of dspnum, x^order + sum of x^t + 1, by their middle terms
    middle = {3: [1], 4: [1], 5: [2], 6: [1], 7: [1], 8: [4, 3, 2], 9: [4], 10: [3]}
    for order, taps in middle.items():
        out[f"m_sequence_{order}"] = case(
            f"scipy.signal.max_len_seq({order}, taps={taps})[0]",
            {"order": order, "taps": taps},
            signal.max_len_seq(order, taps=taps)[0],
        )
    for n in (1, 2, 4, 16, 64):
        out[f"walsh_{n}"] = case(
            "(1 - scipy.linalg.hadamard(n)) / 2", {"n": n}, (1 - linalg.hadamard(n)) // 2
        )
    a = rng.integers(0, 2, 31)
    b = rng.integers(0, 2, 31)
    sa, sb = 1 - 2 * a, 1 - 2 * b
    out["periodic_correlation"] = case(
        "[sum((1 - 2a) numpy.roll(1 - 2b, -l)) for l in range(n)]",
        {"a": a, "b": b},
        np.array([np.sum(sa * np.roll(sb, -lag)) for lag in range(31)]),
    )
    out["aperiodic_correlation"] = case(
        "numpy.correlate(1 - 2b, 1 - 2a, 'full')", {"a": a, "b": b}, np.correlate(sb, sa, "full")
    )
    return out


def m_stats() -> dict:
    rng = np.random.default_rng(9)
    x = cnoise(rng, 200) * 0.7 + 0.3
    pts = cnoise(rng, 16)
    p = rng.dirichlet(np.ones(16))
    a = cnoise(rng, 80)
    b = 0.5j * a + 0.3 * cnoise(rng, 80)
    vals = rng.standard_normal(57)
    ps = np.array([0.0, 0.01, 0.25, 0.5, 0.9, 0.999, 1.0])
    lx = rng.uniform(0, 10, 30)
    ly = 2.0 - 0.7 * lx + 0.2 * rng.standard_normal(30)
    lr = stats.linregress(lx, ly)

    def moments(w, z):
        return {
            "m20": np.sum(w * z**2), "m21": np.sum(w * np.abs(z) ** 2), "m40": np.sum(w * z**4),
            "m41": np.sum(w * z**2 * np.abs(z) ** 2), "m42": np.sum(w * np.abs(z) ** 4),
        }  # fmt: skip

    z = cnoise(rng, 40)
    xg = (0.8 - 0.3j) * z + 0.05 * cnoise(rng, 40)
    return {
        "moments_sample": case(
            "numpy.mean of z^2, |z|^2, z^4, z^2 |z|^2, |z|^4",
            {"x": x},
            moments(np.full(200, 1 / 200), x),
        ),
        "moments_distribution": case(
            "numpy.sum(p * …) of the same", {"x": pts, "p": p}, moments(p, pts)
        ),
        "correlation": case(
            "numpy.vdot(b, a), numpy.vdot(a, a), numpy.vdot(b, b), |vdot(b, a)| / sqrt(…)",
            {"a": a, "b": b},
            {
                "cross": np.sum(a * b.conj()),
                "energy_a": np.vdot(a, a).real,
                "energy_b": np.vdot(b, b).real,
                "rho": np.abs(np.vdot(b, a)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real),
            },
        ),
        "quantiles": case(
            'numpy.quantile(v, ps, method="linear")',
            {"v": vals, "ps": ps},
            np.quantile(vals, ps, method="linear"),
        ),
        "line": case(
            "scipy.stats.linregress(x, y) (slope; numpy.mean of x and y)",
            {"x": lx, "y": ly, "at": 4.2},
            {
                "slope": lr.slope,
                "x_mean": np.mean(lx),
                "y_mean": np.mean(ly),
                "value_at": lr.intercept + lr.slope * 4.2,
            },
        ),
        "ls_gain": case(
            "numpy.linalg.lstsq(z[:, None], x)[0][0]",
            {"z": z, "x": xg},
            np.linalg.lstsq(z[:, None], xg, rcond=None)[0][0],
        ),
    }


def m_detection() -> dict:
    rng = np.random.default_rng(10)
    h0 = rng.standard_normal(300)
    h1 = rng.standard_normal(250) + 1.2
    u = stats.mannwhitneyu(h1, h0, alternative="greater").statistic
    pfa = np.array([1e-6, 1e-3, 0.01, 0.1, 0.5])
    d = np.array([0.0, 1.0, 2.5, 4.0, 6.0])
    return {
        "auc": case(
            "scipy.stats.mannwhitneyu(h1, h0).statistic / (n1 n0)",
            {"h0": h0, "h1": h1},
            u / (len(h0) * len(h1)),
        ),
        "theory_pd": case(
            "scipy.stats.norm.sf(scipy.stats.norm.isf(pfa) - d)",
            {"pfa": pfa, "d": d},
            stats.norm.sf(stats.norm.isf(pfa) - d),
        ),
    }


def m_geometry() -> dict:
    rng = np.random.default_rng(11)
    a, b = rng.standard_normal(3), rng.standard_normal(3)
    return {
        "dot": case("numpy.dot(a, b)", {"a": a, "b": b}, np.dot(a, b)),
        "norm": case("numpy.linalg.norm(a)", {"a": a}, np.linalg.norm(a)),
        "difference": case("a - b", {"a": a, "b": b}, a - b),
        "unit": case("a / numpy.linalg.norm(a)", {"a": a}, a / np.linalg.norm(a)),
    }


# ----------------------------------------------------------------- dspnum-signal


def m_window() -> dict:
    out = {}
    names = {
        "Hann": "hann",
        "Hamming": "hamming",
        "Blackman": "blackman",
        "BlackmanHarris": "blackmanharris",
        "FlatTop": "flattop",
        "Rectangular": "boxcar",
    }
    for rust, sp in names.items():
        # SciPy returns [1] for a single sample, dspnum the value of the formula there
        for n in (2, 7, 64):
            out[f"periodic_{rust}_{n}"] = case(
                f'scipy.signal.get_window("{sp}", n, fftbins=True)',
                {"n": n},
                signal.get_window(sp, n, fftbins=True),
            )
            out[f"symmetric_{rust}_{n}"] = case(
                f'scipy.signal.get_window("{sp}", n, fftbins=False)',
                {"n": n},
                signal.get_window(sp, n, fftbins=False),
            )
    for n in (2, 9, 64):
        out[f"hann_{n}"] = case(
            "scipy.signal.windows.hann(n, sym=False)", {"n": n}, signal.windows.hann(n, sym=False)
        )
    for n, at in (
        (7, 50.0),
        (8, 40.0),
        (31, 80.0),
        (43, 40.0),
        (64, 100.0),
        (74, 60.0),
        (128, 60.0),
    ):
        out[f"chebyshev_{n}_{int(at)}"] = case(
            "scipy.signal.windows.chebwin(n, at)", {"n": n, "at": at}, signal.windows.chebwin(n, at)
        )
    a = [0.3, -0.45, 0.2, -0.05]
    out["cosine_sum"] = case(
        "scipy.signal.windows.general_cosine(n, |a|, sym=False)",
        {"a": a, "n": 50},
        signal.windows.general_cosine(50, np.abs(a), sym=False),
    )
    w = signal.windows.blackmanharris(256, sym=False)
    out["coherent_gain"] = case("numpy.mean(w)", {"w": w}, np.mean(w))
    out["enbw_bins"] = case(
        "n numpy.sum(w**2) / numpy.sum(w)**2", {"w": w}, len(w) * np.sum(w**2) / np.sum(w) ** 2
    )
    return out


def m_spectrum() -> dict:
    rng = np.random.default_rng(12)
    n, fs = 2048, 20.0
    x = cnoise(rng, n)
    y = signal.lfilter([1.0, 0.5j, -0.2], [1.0, -0.3], x) + 0.5 * cnoise(rng, n)
    r = rng.standard_normal(n) + 0.01 * np.arange(n)
    kw = dict(fs=fs, return_onesided=False, scaling="density")
    out = {}
    f, s = signal.welch(x, window="hann", nperseg=256, noverlap=128, detrend=False, **kw)
    out["psd"] = case(
        'scipy.signal.welch(x, fs, "hann", 256, 128, detrend=False, return_onesided=False), fftshift',
        {"x": x, "fs": fs, "nfft": 256},
        {"f": np.fft.fftshift(f), "s": np.fft.fftshift(s)},
    )
    f, s = signal.welch(x, window="boxcar", nperseg=128, noverlap=0, detrend=False, **kw)
    out["periodogram"] = case(
        'scipy.signal.welch(x, fs, "boxcar", 128, 0, detrend=False, return_onesided=False), fftshift',
        {"x": x, "fs": fs, "nfft": 128},
        {"f": np.fft.fftshift(f), "s": np.fft.fftshift(s)},
    )
    w = signal.windows.chebwin(300, 90)
    f, s = signal.welch(
        r, fs=fs, window=w, nperseg=300, noverlap=200, detrend="linear", return_onesided=True
    )
    out["welch_onesided_linear"] = case(
        'scipy.signal.welch(r, fs, chebwin(300, 90), 300, 200, detrend="linear")',
        {"x": r, "fs": fs, "n": 300, "hop": 100, "at": 90.0},
        {"f": f, "s": s},
    )
    f, s = signal.welch(
        x, window="blackmanharris", nperseg=512, noverlap=384, detrend="constant", **kw
    )
    out["welch_mean"] = case(
        'scipy.signal.welch(x, fs, "blackmanharris", 512, 384, detrend="constant", return_onesided=False), fftshift',
        {"x": x, "fs": fs, "n": 512, "hop": 128},
        {"f": np.fft.fftshift(f), "s": np.fft.fftshift(s)},
    )
    f, s = signal.csd(x, y, window="hann", nperseg=256, noverlap=128, detrend=False, **kw)
    out["csd"] = case(
        'scipy.signal.csd(x, y, fs, "hann", 256, 128, detrend=False, return_onesided=False), fftshift',
        {"x": x, "y": y, "fs": fs, "n": 256},
        {"f": np.fft.fftshift(f), "s": np.fft.fftshift(s)},
    )
    f, c = signal.coherence(x, y, fs=fs, window="hann", nperseg=256, noverlap=128, detrend=False)
    out["coherence"] = case(
        'scipy.signal.coherence(x, y, fs, "hann", 256, 128, detrend=False), fftshift',
        {"x": x, "y": y, "fs": fs, "n": 256},
        {"f": np.fft.fftshift(f), "c": np.fft.fftshift(c)},
    )
    return out


def m_filter() -> dict:
    rng = np.random.default_rng(13)
    x = cnoise(rng, 60)
    xr = rng.standard_normal(60)
    out = {}
    for nh in (1, 4, 5, 8, 31):
        h = rng.standard_normal(nh)
        hc = cnoise(rng, nh)
        out[f"convolve_full_{nh}"] = case(
            "numpy.convolve(x, h)", {"h": hc, "x": x}, np.convolve(x, hc)
        )
        out[f"fir_filter_{nh}"] = case(
            'numpy.convolve(x, h, "same")', {"h": h, "x": x}, np.convolve(x, h, "same")
        )
        out[f"fir_filter_complex_{nh}"] = case(
            'numpy.convolve(x, h, "same")', {"h": hc, "x": x}, np.convolve(x, hc, "same")
        )
        out[f"fir_filter_real_{nh}"] = case(
            'numpy.convolve(x, h, "same")', {"h": h, "x": xr}, np.convolve(xr, h, "same")
        )
    h = rng.standard_normal(9)
    for up, down in ((4, 3), (1, 2), (3, 1), (2, 5)):
        full = signal.upfirdn(h, x, up, 1)
        off = (len(h) - 1) // 2
        n_out = -(-len(x) * up // down)
        out[f"upfirdn_{up}_{down}"] = case(
            "scipy.signal.upfirdn(h, x, up)[(len(h) - 1) // 2 :: down][: ceil(len(x) up / down)]",
            {"h": h, "x": x, "up": up, "down": down},
            full[off::down][:n_out],
        )
    hc = cnoise(rng, 12)
    k = np.array([0.0, 0.3, 1.0, 2.75, 5.5])
    _, resp = signal.freqz(hc, worN=2 * np.pi * k / 16)
    out["response_at"] = case(
        "scipy.signal.freqz(h, worN=2 pi k / n)", {"h": hc, "k": k, "n": 16.0}, resp
    )
    for n in (1, 2, 5, 8):
        out[f"moving_average_{n}"] = case(
            'numpy.convolve(x, ones(n) / n, "full")[(n - 1) // 2 :][: len(x)]',
            {"x": x, "n": n},
            np.convolve(x, np.ones(n) / n, "full")[(n - 1) // 2 :][: len(x)],
        )
    fs = 100.0
    f = np.array([0.0, 5.0, 12.0, 20.0, 33.0, 49.0])
    for order, fc in ((1, 10.0), (2, 20.0), (5, 40.0), (8, 15.0)):
        sos = signal.butter(order, fc, fs=fs, output="sos")
        out[f"butterworth_{order}"] = case(
            "scipy.signal.butter(order, fc, fs=fs, output='sos'): |sosfreqz| and sosfilt",
            {"order": order, "fc": fc, "fs": fs, "f": f, "x": x},
            {"gain": np.abs(signal.sosfreqz(sos, worN=f, fs=fs)[1]), "y": signal.sosfilt(sos, x)},
        )
        sos = signal.bessel(order, fc, fs=fs, output="sos", norm="mag")
        out[f"bessel_{order}"] = case(
            "scipy.signal.bessel(order, fc, fs=fs, output='sos', norm='mag'): |sosfreqz| and sosfilt",
            {"order": order, "fc": fc, "fs": fs, "f": f, "x": x},
            {"gain": np.abs(signal.sosfreqz(sos, worN=f, fs=fs)[1]), "y": signal.sosfilt(sos, x)},
        )
    # the highest order of `Iir::bessel`
    sos = signal.bessel(11, 15.0, fs=fs, output="sos", norm="mag")
    out["bessel_11"] = case(
        "scipy.signal.bessel(order, fc, fs=fs, output='sos', norm='mag'): |sosfreqz| and sosfilt",
        {"order": 11, "fc": 15.0, "fs": fs, "f": f, "x": x},
        {"gain": np.abs(signal.sosfreqz(sos, worN=f, fs=fs)[1]), "y": signal.sosfilt(sos, x)},
    )
    hr = rng.standard_normal(10)
    out["normalize_energy"] = case("h / numpy.linalg.norm(h)", {"h": hr}, hr / np.linalg.norm(hr))
    return out


def m_resample() -> dict:
    rng = np.random.default_rng(14)
    x = cnoise(rng, 24)
    out = {
        "upsample": case(
            "y = zeros(len(x) factor); y[::factor] = x",
            {"x": x, "factor": 3},
            np.kron(x, [1, 0, 0]),
        ),
        "downsample": case("x[offset::factor]", {"x": x, "factor": 5, "offset": 2}, x[2::5]),
        "delay_fft": case(
            "numpy.fft.ifft(numpy.fft.fft(x) exp(-2j pi numpy.fft.fftfreq(n, 1 / fs) delay))",
            {"x": x, "delay": 0.37, "fs": 2.0},
            np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * np.fft.fftfreq(24, 1 / 2.0) * 0.37)),
        ),
    }
    for n_out in (24, 30, 64, 17, 9, 48):
        out[f"resample_fft_{n_out}"] = case(
            "scipy.signal.resample(x, n_out)", {"x": x, "n_out": n_out}, signal.resample(x, n_out)
        )
    return out


def m_signal() -> dict:
    rng = np.random.default_rng(15)
    x = cnoise(rng, 40)
    n = np.arange(40)
    return {
        "pnorm": case(
            "x / sqrt(numpy.mean(abs(x)**2))", {"x": x}, x / np.sqrt(np.mean(np.abs(x) ** 2))
        ),
        "anorm": case("x / numpy.max(abs(x))", {"x": x}, x / np.max(np.abs(x))),
        "freq_shift": case(
            "x exp(2j pi f n / fs)",
            {"x": x, "f": 3.3, "fs": 50.0},
            x * np.exp(2j * np.pi * 3.3 * n / 50.0),
        ),
        "rotate": case(
            "x exp(1j omega (n - n0))",
            {"x": x, "omega": 0.7, "n0": 19.5},
            x * np.exp(1j * 0.7 * (n - 19.5)),
        ),
    }


def m_phase() -> dict:
    rng = np.random.default_rng(16)
    phi = np.angle(np.exp(1j * np.cumsum(rng.uniform(-2.5, 2.5, 200))))
    quarter = np.angle(np.exp(4j * np.cumsum(rng.uniform(-0.5, 0.5, 100)))) / 4
    edge = np.array([0.0, np.pi, 0.0, -np.pi, 0.5])
    return {
        "unwrap": case("numpy.unwrap(phi)", {"phi": phi, "period": 2 * np.pi}, np.unwrap(phi)),
        "unwrap_quarter": case(
            "numpy.unwrap(phi, period=pi / 2)",
            {"phi": quarter, "period": np.pi / 2},
            np.unwrap(quarter, period=np.pi / 2),
        ),
        "unwrap_half_period": case(
            "numpy.unwrap(phi)", {"phi": edge, "period": 2 * np.pi}, np.unwrap(edge)
        ),
    }


def m_sparse() -> dict:
    """The LASSO and OMP against scikit-learn (its data term is divided by the number of
    rows m: alpha = lambda / m), without intercept and at a tight tolerance."""
    from sklearn.linear_model import Lasso, LassoLars, lars_path, orthogonal_mp

    rng = np.random.default_rng(23)
    out = {}
    for tag, (m, n) in {"tall": (30, 12), "wide": (20, 40)}.items():
        a = rng.standard_normal((m, n))
        x0 = np.zeros(n)
        x0[rng.choice(n, 4, replace=False)] = rng.standard_normal(4) * 2
        b = a @ x0 + 0.1 * rng.standard_normal(m)
        lmax = float(np.max(np.abs(a.T @ b)))
        lam = 0.2 * lmax
        out[f"lambda_max_{tag}"] = case("numpy.max(numpy.abs(a.T @ b))", {"a": a, "b": b}, lmax)
        out[f"norm_sq_{tag}"] = case(
            "numpy.linalg.norm(a, 2) ** 2", {"a": a}, np.linalg.norm(a, 2) ** 2
        )
        las = Lasso(alpha=lam / m, fit_intercept=False, tol=1e-14, max_iter=1_000_000).fit(a, b)
        out[f"lasso_{tag}"] = case(
            "sklearn.linear_model.Lasso(alpha=lam/m, fit_intercept=False, tol=1e-14).fit(a, b).coef_",
            {"a": a, "b": b, "lam": lam},
            las.coef_,
        )
        alphas, _, coefs = lars_path(a, b, method="lasso")
        out[f"lars_path_{tag}"] = case(
            "sklearn.linear_model.lars_path(a, b, method='lasso'): (m alphas, coefs.T)",
            {"a": a, "b": b},
            {"lambdas": alphas * m, "coefs": coefs.T},
        )
        ll = LassoLars(alpha=lam / m, fit_intercept=False).fit(a, b)
        out[f"lasso_lars_{tag}"] = case(
            "sklearn.linear_model.LassoLars(alpha=lam/m, fit_intercept=False).fit(a, b).coef_",
            {"a": a, "b": b, "lam": lam},
            ll.coef_,
        )
        out[f"omp_{tag}"] = case(
            "sklearn.linear_model.orthogonal_mp(a, b, n_nonzero_coefs=4)",
            {"a": a, "b": b, "k": 4},
            orthogonal_mp(a, b, n_nonzero_coefs=4),
        )
    return out


MODULES: dict[str, Callable[[], dict]] = {
    "root": m_root,
    "special": m_special,
    "fft": m_fft,
    "linalg": m_linalg,
    "sparse": m_sparse,
    "polynomial": m_polynomial,
    "quadrature": m_quadrature,
    "search": m_search,
    "sequences": m_sequences,
    "stats": m_stats,
    "detection": m_detection,
    "geometry": m_geometry,
    "window": m_window,
    "spectrum": m_spectrum,
    "filter": m_filter,
    "resample": m_resample,
    "signal": m_signal,
    "phase": m_phase,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "modules",
        nargs="*",
        help=f"the modules to record, among {', '.join(MODULES)} (all by default)",
    )
    a = ap.parse_args()
    if unknown := [m for m in a.modules if m not in MODULES]:
        ap.error(f"unknown modules: {', '.join(unknown)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.modules or MODULES:
        doc = {
            "module": name,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "python": platform.python_version(),
            "command": f"{COMMAND} {name}",
            "cases": MODULES[name](),
        }
        if name == "sparse":
            import sklearn

            doc["sklearn"] = sklearn.__version__
        path = OUT / f"{name}.json"
        path.write_text(
            json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
        )
        print(f"written {path.relative_to(ROOT)} ({len(doc['cases'])} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
