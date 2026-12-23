"""Exact pure-Python + `jaspbayes_rs` Bayes Factor Power engine matching R `bfpwr`.

Implements:
- Observed / analytic log Bayes factors (`log_bf01_z`, `log_dirbf01_z`, `log_nmbf01_z`,
  `log_tbf01`, `log_binbf01`)
- Fixed-n evidence probabilities (`pbf01`, `pnmbf01`, `ptbf01`, `pbinbf01`)
- Fixed-n sample-size solvers (`nbf01`, `nnmbf01`, `ntbf01`, `nbinbf01`)
- Sequential evidence probabilities & stopping boundaries (`pbf01seq`, `ptbf01seq`) via
  exact 1D Markov Gauss-Legendre quadrature (+ Gauss-Hermite integration for Normal design priors)
- Sequential maximum sample-size solvers (`nbf01seq`, `ntbf01seq`) with adaptive & exhaustive search
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.laguerre import laggauss
from numpy.polynomial.legendre import leggauss
from scipy import optimize, special, stats

import jasp
import jasp_bayes as jbayes

# Precomputed quadrature nodes/weights (immutable module-level arrays)
_LAG_X, _LAG_W = laggauss(20)
_GL_X64, _GL_W64 = leggauss(64)
_GL_X48, _GL_W48 = leggauss(48)
_GH_X25, _GH_W25 = hermgauss(25)
_GH_Z25 = _GH_X25 * math.sqrt(2.0)
_GH_P25 = _GH_W25 / math.sqrt(math.pi)
_GH_X15, _GH_W15 = hermgauss(15)
_GH_Z15 = _GH_X15 * math.sqrt(2.0)
_GH_P15 = _GH_W15 / math.sqrt(math.pi)

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _jaspbayes_rs() -> Any:
    return jbayes.import_jaspbayes("Bayes Factor Design")


def _log_norm_pdf(x: float, mean: float, sd: float) -> float:
    z = (x - mean) / sd
    return -_LOG_SQRT_2PI - math.log(sd) - 0.5 * z * z


def _log_ndtr(x: float) -> float:
    return float(special.log_ndtr(x))


def _log_sf(x: float) -> float:
    return float(special.log_ndtr(-x))


# ---------------------------------------------------------------------------
# Exact log Bayes factor functions (all return log(BF_01)!)
# ---------------------------------------------------------------------------


def log_bf01_z(
    estimate: float,
    se: float,
    *,
    null: float = 0.0,
    pm: float = 0.0,
    psd: float = 1.0,
    alternative: str = "twoSided",
) -> float:
    """Exact `log(bfpwr::bf01)` for point or (two-/one-sided) normal analysis prior."""
    if se <= 0.0:
        raise ValueError("Standard error must be positive.")
    var_y = se * se
    # Point alternative (psd == 0) ignores alternative direction
    if psd <= 0.0:
        return _log_norm_pdf(estimate, null, se) - _log_norm_pdf(estimate, pm, se)

    var_p = psd * psd
    var_marg = var_y + var_p
    log_bf01_two = _log_norm_pdf(estimate, null, se) - _log_norm_pdf(estimate, pm, math.sqrt(var_marg))
    if alternative == "twoSided":
        return log_bf01_two

    v_post = (var_y * var_p) / var_marg
    s_post = math.sqrt(v_post)
    m_post = (var_p * estimate + var_y * pm) / var_marg

    if alternative == "greater":
        log_prior_mass = _log_sf((null - pm) / psd)
        log_post_mass = _log_sf((null - m_post) / s_post)
        return log_bf01_two + log_prior_mass - log_post_mass
    if alternative == "less":
        log_prior_mass = _log_ndtr((null - pm) / psd)
        log_post_mass = _log_ndtr((null - m_post) / s_post)
        return log_bf01_two + log_prior_mass - log_post_mass
    raise ValueError(f"Unsupported alternative: {alternative}")


def log_dirbf01_z(
    estimate: float,
    se: float,
    *,
    null: float = 0.0,
    pm: float = 0.0,
    psd: float = 1.0,
    alternative: str = "greater",
) -> float:
    """Exact `log(bfpwr::dirbf01)` comparing directional hypotheses under a shared normal prior.

    For `alternative == 'greater'`: H0 is theta <= null, H1 is theta > null.
    For `alternative == 'less'`: H0 is theta >= null, H1 is theta < null.
    """
    if se <= 0.0 or psd <= 0.0:
        raise ValueError("Standard error and prior SD must be positive for directional normal tests.")
    var_y = se * se
    var_p = psd * psd
    v_post = (var_y * var_p) / (var_y + var_p)
    s_post = math.sqrt(v_post)
    m_post = (var_p * estimate + var_y * pm) / (var_y + var_p)

    z_prior = (null - pm) / psd
    z_post = (null - m_post) / s_post
    # log P(theta <= null | y) - log P(theta <= null) - [log P(theta > null | y) - log P(theta > null)]
    log_bf01_gt = (_log_ndtr(z_post) - _log_ndtr(z_prior)) - (_log_sf(z_post) - _log_sf(z_prior))
    if alternative == "greater":
        return log_bf01_gt
    if alternative == "less":
        return -log_bf01_gt
    raise ValueError(f"Directional normal BF requires 'greater' or 'less', got {alternative!r}.")


def _log_trunc_pos_second_moment(a: float) -> float:
    """Log of `I(a) = integral_0^inf x^2 phi(x - a) dx` with zero cancellation for all real `a`."""
    if a >= -4.0:
        val = (a * a + 1.0) * float(stats.norm.cdf(a)) + a * float(stats.norm.pdf(a))
        return math.log(max(val, 1e-300))
    # a < -4 => z = -a > 4; I(a) = phi(z) / z^3 * integral_0^inf u^2 exp(-u) exp(-u^2/(2 z^2)) du
    z = -a
    integral = float(np.sum(_LAG_W * (_LAG_X ** 2) * np.exp(-0.5 * (_LAG_X / z) ** 2)))
    log_phi_z = -_LOG_SQRT_2PI - 0.5 * z * z
    return log_phi_z - 3.0 * math.log(z) + math.log(max(integral, 1e-300))


def log_nmbf01_z(
    estimate: float,
    se: float,
    *,
    null: float = 0.0,
    psd: float = 1.0,
    alternative: str = "twoSided",
) -> float:
    """Exact `log(bfpwr::nmbf01)` for two-sided and one-sided normal-moment non-local priors."""
    if se <= 0.0 or psd <= 0.0:
        raise ValueError("Standard error and normal-moment spread must be positive.")
    y = estimate - null
    if alternative == "less":
        y = -y
        alt_eff = "greater"
    else:
        alt_eff = alternative

    var_y = se * se
    var_p = psd * psd
    var_m = var_y + var_p
    v_post = (var_y * var_p) / var_m
    s_post = math.sqrt(v_post)
    m_post = (var_p / var_m) * y

    log_h0 = _log_norm_pdf(y, 0.0, se)
    log_base_marg = _log_norm_pdf(y, 0.0, math.sqrt(var_m))

    if alt_eff == "twoSided":
        ratio = (v_post + m_post * m_post) / var_p
        log_h1 = log_base_marg + math.log(max(ratio, 1e-300))
        return log_h0 - log_h1

    if alt_eff == "greater":
        a = m_post / s_post
        log_num = math.log(2.0) + 2.0 * math.log(s_post) + _log_trunc_pos_second_moment(a)
        log_h1 = log_base_marg + log_num - math.log(var_p)
        return log_h0 - log_h1

    raise ValueError(f"Unsupported alternative: {alternative}")


def log_tbf01(
    t: float,
    n1: float,
    n2: float | None = None,
    *,
    null: float = 0.0,
    plocation: float = 0.0,
    pscale: float = 0.7071067811865476,
    pdf: float = 1.0,
    alternative: str = "twoSided",
) -> float:
    """Exact `log(bfpwr::tbf01)` using `jaspbayes_rs.informed_ttest_bf`.

    Note: `plocation` is on the raw effect scale; relative to `null`, shift is `plocation - null`,
    and `t` is the t-statistic testing against `null`.
    """
    jb = _jaspbayes_rs()
    alt_rs = {
        "twoSided": "two.sided",
        "greater": "greater",
        "less": "less",
    }.get(alternative, alternative)
    n1_i = max(2, int(round(float(n1))))
    n2_i = max(2, int(round(float(n2)))) if (n2 is not None and n2 > 0.0) else None
    ploc_rel = float(plocation) - float(null)
    res = jb.informed_ttest_bf(float(t), n1_i, n2_i, "t", ploc_rel, float(pscale), float(pdf), alt_rs)
    return -float(res["log_bf10"])


def log_binbf01(
    x: int,
    n: int,
    *,
    p0: float = 0.5,
    a: float = 1.0,
    b: float = 1.0,
    null_type: str = "point",
    alternative: str = "greater",
) -> float:
    """Exact `log(bfpwr::binbf01)` for point null (`p = p0`) or directional Beta null."""
    if n < 0 or x < 0 or x > n:
        raise ValueError("Invalid binomial counts x, n.")
    if not (0.0 < p0 < 1.0):
        raise ValueError("Null proportion p0 must be in (0, 1).")

    if null_type == "point":
        log_h0 = x * math.log(p0) + (n - x) * math.log(1.0 - p0)
        log_h1 = float(special.betaln(a + x, b + n - x) - special.betaln(a, b))
        return log_h0 - log_h1

    # Directional Beta null sharing Beta(a, b):
    # greater => H0: p <= p0, H1: p > p0
    # less    => H0: p >= p0, H1: p < p0
    a_post = a + x
    b_post = b + n - x
    p_prior_le = float(special.betainc(a, b, p0))
    p_prior_gt = max(1.0 - p_prior_le, 1e-300)
    p_prior_le = max(p_prior_le, 1e-300)

    p_post_le = float(special.betainc(a_post, b_post, p0))
    p_post_gt = max(1.0 - p_post_le, 1e-300)
    p_post_le = max(p_post_le, 1e-300)

    log_bf01_gt = (math.log(p_post_le) - math.log(p_prior_le)) - (math.log(p_post_gt) - math.log(p_prior_gt))
    if alternative == "less":
        return -log_bf01_gt
    return log_bf01_gt


# ---------------------------------------------------------------------------
# Critical Z / T Boundary Finders (exact support for 1-sided, 2-sided, point)
# ---------------------------------------------------------------------------


def _find_bf_intervals(
    fn_log_bf01: Callable[[float], float],
    log_k: float,
    *,
    two_sided: bool,
    direction: str = "greater",
    search_lo: float = -40.0,
    search_hi: float = 40.0,
) -> list[tuple[float, float]]:
    """Find disjoint intervals `(lo, hi)` on the test-statistic axis where `log_bf01(z) <= log_k`.

    Uses a dense scan on `[search_lo, search_hi]` plus `brentq` root refinement to handle
    all unimodal/bimodal/asymmetric BF curves (including normal-moment, shifted priors,
    one-sided, two-sided, and point alternatives) without missing roots!
    """
    # Compact adaptive grid: dense near 0, coarser in tails (~125 pts, fast for Rust & Python)
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(search_lo, -8.0, 25),
                np.linspace(-8.0, 8.0, 81),
                np.linspace(8.0, search_hi, 25),
            ]
        )
    )
    vals = np.array([fn_log_bf01(float(x)) - log_k for x in grid], dtype=np.float64)

    # Identify sign changes and refine each crossing via brentq
    roots: list[float] = []
    for i in range(len(grid) - 1):
        v0, v1 = float(vals[i]), float(vals[i + 1])
        if not (math.isfinite(v0) and math.isfinite(v1)):
            continue
        if v0 == 0.0:
            roots.append(float(grid[i]))
        elif v0 * v1 < 0.0:
            try:
                r = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, float(grid[i]), float(grid[i + 1]), xtol=1e-11, rtol=1e-11))
                roots.append(r)
            except ValueError:
                pass
    if math.isfinite(float(vals[-1])) and float(vals[-1]) == 0.0:
        roots.append(float(grid[-1]))

    # Deduplicate close roots
    roots.sort()
    dedup: list[float] = []
    for r in roots:
        if not dedup or abs(r - dedup[-1]) > 1e-7:
            dedup.append(r)

    # Build segments from (-inf, r0, r1, ..., +inf) and test midpoint of each
    pts = [float("-inf")] + dedup + [float("inf")]
    intervals: list[tuple[float, float]] = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if math.isinf(a) and math.isinf(b):
            mid = 0.0
        elif math.isinf(a):
            mid = min(b - 1.0, search_lo - 1.0)
            # Check just inside the search range as well
            mid_near = b - 0.5
            v_test = fn_log_bf01(mid_near) - log_k
            if math.isfinite(v_test) and v_test <= 0.0:
                intervals.append((a, b))
            continue
        elif math.isinf(b):
            mid_near = a + 0.5
            v_test = fn_log_bf01(mid_near) - log_k
            if math.isfinite(v_test) and v_test <= 0.0:
                intervals.append((a, b))
            continue
        else:
            mid = 0.5 * (a + b)

        v_mid = fn_log_bf01(mid) - log_k
        if math.isfinite(v_mid) and v_mid <= 0.0:
            intervals.append((a, b))

    return intervals


def _prob_normal_in_intervals(mean: float, sd: float, intervals: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    for a, b in intervals:
        pa = 0.0 if math.isinf(a) and a < 0 else (1.0 if math.isinf(a) else float(stats.norm.cdf((a - mean) / sd)))
        pb = 1.0 if math.isinf(b) and b > 0 else (0.0 if math.isinf(b) else float(stats.norm.cdf((b - mean) / sd)))
        total += max(0.0, pb - pa)
    return float(min(max(total, 0.0), 1.0))


def _complement_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return [(float("-inf"), float("inf"))]
    sorted_iv = sorted(intervals)
    out: list[tuple[float, float]] = []
    cur = float("-inf")
    for a, b in sorted_iv:
        if a > cur:
            out.append((cur, a))
        cur = max(cur, b)
    if cur < float("inf"):
        out.append((cur, float("inf")))
    return out


# ---------------------------------------------------------------------------
# Fixed-n probability functions (`pbf01`, `pnmbf01`, `ptbf01`, `pbinbf01`)
# ---------------------------------------------------------------------------


def pbf01(
    *,
    k: float,
    n: float,
    usd: float = 1.0,
    null: float = 0.0,
    pm: float = 0.0,
    psd: float = 1.0,
    dpm: float = 0.0,
    dpsd: float = 0.0,
    lower_tail: bool = True,
    alternative: str = "twoSided",
    directional: bool = False,
) -> float:
    """Probability `P(BF01 <= k)` (if `lower_tail=True`) or `P(BF01 > k)` (if `lower_tail=False`)."""
    se = usd / math.sqrt(float(n))
    log_k = math.log(float(k))
    mean_z = (float(dpm) - float(null)) / se
    sd_z = math.sqrt(1.0 + (float(dpsd) / se) ** 2)

    def fn(z: float) -> float:
        est = float(null) + z * se
        if directional:
            return log_dirbf01_z(est, se, null=null, pm=pm, psd=psd, alternative=alternative)
        return log_bf01_z(est, se, null=null, pm=pm, psd=psd, alternative=alternative)

    search_rad = max(40.0, abs(mean_z) + 10.0 * sd_z + 10.0)
    iv = _find_bf_intervals(
        fn,
        log_k,
        two_sided=(alternative == "twoSided" and psd > 0.0 and not directional),
        direction=alternative,
        search_lo=-search_rad,
        search_hi=search_rad,
    )
    p_le = _prob_normal_in_intervals(mean_z, sd_z, iv)
    return p_le if lower_tail else float(max(0.0, 1.0 - p_le))


def pnmbf01(
    *,
    k: float,
    n: float,
    usd: float = 1.0,
    null: float = 0.0,
    psd: float = 1.0,
    dpm: float = 0.0,
    dpsd: float = 0.0,
    lower_tail: bool = True,
    alternative: str = "twoSided",
) -> float:
    """Exact `bfpwr::pnmbf01` for two-sided and one-sided normal-moment priors."""
    se = usd / math.sqrt(float(n))
    log_k = math.log(float(k))
    mean_z = (float(dpm) - float(null)) / se
    sd_z = math.sqrt(1.0 + (float(dpsd) / se) ** 2)

    def fn(z: float) -> float:
        est = float(null) + z * se
        return log_nmbf01_z(est, se, null=null, psd=psd, alternative=alternative)

    search_rad = max(40.0, abs(mean_z) + 10.0 * sd_z + 10.0)
    iv = _find_bf_intervals(
        fn,
        log_k,
        two_sided=(alternative == "twoSided"),
        direction=alternative,
        search_lo=-search_rad,
        search_hi=search_rad,
    )
    p_le = _prob_normal_in_intervals(mean_z, sd_z, iv)
    return p_le if lower_tail else float(max(0.0, 1.0 - p_le))


def _t_eff_n_and_groups(n: float, test_type: str, ratio: float = 1.0) -> tuple[float, float, float | None]:
    if test_type == "two.sample":
        n1 = float(n)
        n2 = float(n) * float(ratio)
        eff_n = (n1 * n2) / (n1 + n2)
        return eff_n, n1, n2
    return float(n), float(n), None


def _t_search_bounds(
    mean_t: float,
    sd_t: float,
    t_range_mode: str = "adaptive",
    t_lo: float = -5.0,
    t_hi: float = 5.0,
) -> tuple[float, float]:
    if t_range_mode == "custom" and t_hi > t_lo:
        return float(t_lo), float(t_hi)
    rad = max(25.0, abs(mean_t) + 8.0 * sd_t + 10.0)
    return -rad, rad


def _find_t_bf_intervals(
    fn_log_bf01: Callable[[float], float],
    log_k: float,
    *,
    alternative: str,
    ploc_rel: float,
    search_lo: float,
    search_hi: float,
    upper_region: bool = False,
) -> list[tuple[float, float]]:
    """Fast exact critical-t interval finder for `tbf01` exploiting monotonicity/unimodality.

    When `upper_region=False`, finds `{t : fn_log_bf01(t) <= log_k}` (evidence for H1).
    When `upper_region=True`, finds `{t : fn_log_bf01(t) >= log_k}` (evidence for H0).
    """
    if alternative == "greater":
        # log_tbf01(t) is strictly decreasing in t
        v_lo = fn_log_bf01(search_lo) - log_k
        v_hi = fn_log_bf01(search_hi) - log_k
        if not upper_region:
            if v_lo <= 0.0:
                return [(float("-inf"), float("inf"))]
            if v_hi >= 0.0:
                return []
            r = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, search_lo, search_hi, xtol=1e-9, rtol=1e-9))
            return [(r, float("inf"))]
        else:
            if v_hi >= 0.0:
                return [(float("-inf"), float("inf"))]
            if v_lo <= 0.0:
                return []
            r = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, search_lo, search_hi, xtol=1e-9, rtol=1e-9))
            return [(float("-inf"), r)]

    if alternative == "less":
        # log_tbf01(t) is strictly increasing in t
        v_lo = fn_log_bf01(search_lo) - log_k
        v_hi = fn_log_bf01(search_hi) - log_k
        if not upper_region:
            if v_hi <= 0.0:
                return [(float("-inf"), float("inf"))]
            if v_lo >= 0.0:
                return []
            r = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, search_lo, search_hi, xtol=1e-9, rtol=1e-9))
            return [(float("-inf"), r)]
        else:
            if v_lo >= 0.0:
                return [(float("-inf"), float("inf"))]
            if v_hi <= 0.0:
                return []
            r = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, search_lo, search_hi, xtol=1e-9, rtol=1e-9))
            return [(r, float("inf"))]

    # Two-sided t-test: unimodal maximum near t=0 (exact symmetry when ploc_rel == 0)
    if abs(ploc_rel) < 1e-12:
        v0 = fn_log_bf01(0.0) - log_k
        vhi = fn_log_bf01(max(abs(search_lo), abs(search_hi))) - log_k
        if not upper_region:
            if v0 <= 0.0:
                return [(float("-inf"), float("inf"))]
            if vhi >= 0.0:
                return []
            r = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, 0.0, max(abs(search_lo), abs(search_hi)), xtol=1e-9, rtol=1e-9))
            return [(float("-inf"), -r), (r, float("inf"))]
        else:
            if v0 < 0.0:
                return []
            if vhi >= 0.0:
                return [(float("-inf"), float("inf"))]
            r = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, 0.0, max(abs(search_lo), abs(search_hi)), xtol=1e-9, rtol=1e-9))
            return [(-r, r)]

    # Shifted two-sided prior: find peak via bounded optimization, then solve left & right roots
    opt = optimize.minimize_scalar(lambda x: -fn_log_bf01(float(x)), bounds=(max(search_lo, -10.0), min(search_hi, 10.0)), method="bounded", options={"xatol": 1e-5})
    t_peak = float(opt.x)
    v_peak = fn_log_bf01(t_peak) - log_k
    v_lo = fn_log_bf01(search_lo) - log_k
    v_hi = fn_log_bf01(search_hi) - log_k
    if not upper_region:
        if v_peak <= 0.0:
            return [(float("-inf"), float("inf"))]
        ivs: list[tuple[float, float]] = []
        if v_lo < 0.0:
            rl = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, search_lo, t_peak, xtol=1e-9, rtol=1e-9))
            ivs.append((float("-inf"), rl))
        if v_hi < 0.0:
            rr = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, t_peak, search_hi, xtol=1e-9, rtol=1e-9))
            ivs.append((rr, float("inf")))
        return ivs
    else:
        if v_peak < 0.0:
            return []
        rl = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, search_lo, t_peak, xtol=1e-9, rtol=1e-9)) if v_lo < 0.0 else float("-inf")
        rr = float(optimize.brentq(lambda x: fn_log_bf01(x) - log_k, t_peak, search_hi, xtol=1e-9, rtol=1e-9)) if v_hi < 0.0 else float("inf")
        return [(rl, rr)]


def ptbf01(
    *,
    k: float,
    n: float,
    null: float = 0.0,
    plocation: float = 0.0,
    pscale: float = 0.7071067811865476,
    pdf: float = 1.0,
    dpm: float = 0.0,
    dpsd: float = 0.0,
    test_type: str = "one.sample",
    ratio: float = 1.0,
    lower_tail: bool = True,
    alternative: str = "twoSided",
    t_range_mode: str = "adaptive",
    t_lo: float = -5.0,
    t_hi: float = 5.0,
) -> float:
    """Exact `bfpwr::ptbf01`: critical t* via `jaspbayes_rs.informed_ttest_bf` + normal CDF."""
    eff_n, n1, n2 = _t_eff_n_and_groups(n, test_type, ratio)
    log_k = math.log(float(k))
    mean_t = (float(dpm) - float(null)) * math.sqrt(eff_n)
    sd_t = math.sqrt(1.0 + eff_n * float(dpsd) ** 2)

    def fn(t_val: float) -> float:
        return log_tbf01(
            t_val,
            n1,
            n2,
            null=null,
            plocation=plocation,
            pscale=pscale,
            pdf=pdf,
            alternative=alternative,
        )

    s_lo, s_hi = _t_search_bounds(mean_t, sd_t, t_range_mode, t_lo, t_hi)
    iv = _find_t_bf_intervals(
        fn,
        log_k,
        alternative=alternative,
        ploc_rel=float(plocation) - float(null),
        search_lo=s_lo,
        search_hi=s_hi,
        upper_region=not lower_tail,
    )
    return _prob_normal_in_intervals(mean_t, sd_t, iv)


def _beta_binom_pmf(n: int, a: float, b: float, lower: float = 0.0, upper: float = 1.0) -> np.ndarray:
    """Exact PMF of X | p ~ Bin(n, p), p ~ TruncBeta(a, b; lower, upper) for x = 0..n."""
    xs = np.arange(n + 1, dtype=np.float64)
    if lower <= 1e-12 and upper >= 1.0 - 1e-12:
        log_pmf = (
            special.gammaln(n + 1.0)
            - special.gammaln(xs + 1.0)
            - special.gammaln(n - xs + 1.0)
            + special.betaln(a + xs, b + n - xs)
            - special.betaln(a, b)
        )
        return np.exp(log_pmf)
    # Truncated beta on [lower, upper]: use exact Gauss-Legendre integration over p in [lower, upper]
    norm_mass = float(special.betainc(a, b, upper) - special.betainc(a, b, lower))
    if norm_mass <= 1e-300:
        # Degenerate truncation -> midpoint point mass
        p_mid = 0.5 * (lower + upper)
        return stats.binom.pmf(xs, n, p_mid)
    p_nodes = 0.5 * (upper - lower) * _GL_X64 + 0.5 * (upper + lower)
    p_weights = 0.5 * (upper - lower) * _GL_W64
    log_prior = (a - 1.0) * np.log(p_nodes) + (b - 1.0) * np.log(1.0 - p_nodes) - float(special.betaln(a, b)) - math.log(norm_mass)
    prior_w = p_weights * np.exp(log_prior)
    # binom pmf matrix: shape (n+1, 64)
    log_comb = special.gammaln(n + 1.0) - special.gammaln(xs + 1.0) - special.gammaln(n - xs + 1.0)
    log_lik = log_comb[:, None] + xs[:, None] * np.log(p_nodes[None, :]) + (n - xs)[:, None] * np.log(1.0 - p_nodes[None, :])
    pmf = np.exp(log_lik) @ prior_w
    s = float(np.sum(pmf))
    return pmf / s if s > 0.0 else pmf


def pbinbf01(
    *,
    k: float,
    n: int,
    p0: float = 0.5,
    a: float = 1.0,
    b: float = 1.0,
    null_type: str = "point",
    alternative: str = "greater",
    dp: float | None = 0.5,
    da: float = 1.0,
    db: float = 1.0,
    d_lower: float = 0.0,
    d_upper: float = 1.0,
    lower_tail: bool = True,
) -> float:
    """Exact `bfpwr::pbinbf01` for point or (truncated) Beta design prior."""
    n_int = int(n)
    if n_int < 1:
        return 0.0
    xs = np.arange(n_int + 1, dtype=np.float64)
    if dp is not None:
        pmf = stats.binom.pmf(xs, n_int, float(dp))
    else:
        pmf = _beta_binom_pmf(n_int, float(da), float(db), float(d_lower), float(d_upper))

    log_k = math.log(float(k))
    # Vectorized log_bf01 over all x = 0..n
    if null_type == "point":
        log_h0 = xs * math.log(p0) + (n_int - xs) * math.log(1.0 - p0)
        log_h1 = special.betaln(a + xs, b + n_int - xs) - float(special.betaln(a, b))
        log_bfs = log_h0 - log_h1
    else:
        p_prior_le = max(float(special.betainc(a, b, p0)), 1e-300)
        p_prior_gt = max(1.0 - p_prior_le, 1e-300)
        p_post_le = np.clip(special.betainc(a + xs, b + n_int - xs, p0), 1e-300, 1.0 - 1e-16)
        p_post_gt = np.clip(1.0 - p_post_le, 1e-300, 1.0)
        log_bfs = (np.log(p_post_le) - math.log(p_prior_le)) - (np.log(p_post_gt) - math.log(p_prior_gt))
        if alternative == "less":
            log_bfs = -log_bfs

    mask = (log_bfs <= log_k + 1e-12) if lower_tail else (log_bfs >= log_k - 1e-12)
    return float(min(max(np.sum(pmf[mask]), 0.0), 1.0))


# ---------------------------------------------------------------------------
# Fixed-n sample-size solvers (`nbf01`, `nnmbf01`, `ntbf01`, `nbinbf01`)
# ---------------------------------------------------------------------------


def _search_min_integer_n(
    eval_prob: Callable[[int], float],
    target_power: float,
    n_min: int,
    n_max: int,
    *,
    oscillation_guard: int = 0,
) -> int | None:
    """Find smallest integer `n in [n_min, n_max]` where `eval_prob(n) >= target_power`.

    When `oscillation_guard > 0` (binomial sawtooth), ensures `eval_prob(m) >= target_power`
    for all `m in [n, min(n + oscillation_guard, n_max)]` (matching `bfpwr::nbinbf01`).
    """
    n_lo = max(1, int(n_min))
    n_hi = max(n_lo, int(n_max))

    def holds_with_guard(n_val: int) -> bool:
        if eval_prob(n_val) < target_power:
            return False
        if oscillation_guard <= 0:
            return True
        hi_chk = min(n_val + oscillation_guard, n_hi)
        for m in range(n_val + 1, hi_chk + 1):
            jasp.check_cancelled()
            if eval_prob(m) < target_power:
                return False
        return True

    if holds_with_guard(n_lo):
        return n_lo

    # Fast exponential probing from n_lo to bracket, then binary search
    lo = n_lo
    hi = n_lo
    step = 1
    found_hi = False
    while hi < n_hi:
        jasp.check_cancelled()
        nxt = min(n_hi, hi + step)
        if eval_prob(nxt) >= target_power:
            hi = nxt
            found_hi = True
            break
        lo = nxt
        hi = nxt
        step = min(step * 2, max(1, (n_hi - lo) // 2 + 1))

    if not found_hi:
        # Also test n_hi explicitly (non-monotone fallback check on coarse grid if still False)
        if eval_prob(n_hi) >= target_power:
            hi = n_hi
            found_hi = True
        else:
            # Coarse sweep in case power is non-monotone (unlikely for normal/t, possible for point alt)
            for cand in np.unique(np.round(np.geomspace(n_lo, n_hi, 32)).astype(int)):
                jasp.check_cancelled()
                if eval_prob(int(cand)) >= target_power:
                    hi = int(cand)
                    lo = n_lo
                    found_hi = True
                    break
            if not found_hi:
                return None

    # Binary search on (lo, hi]
    while hi - lo > 1:
        jasp.check_cancelled()
        mid = (lo + hi) // 2
        if eval_prob(mid) >= target_power:
            hi = mid
        else:
            lo = mid

    if oscillation_guard <= 0:
        return int(hi)

    # For binomial sawtooth oscillation: advance until `n..n+guard` all satisfy target_power
    cand = int(hi)
    while cand <= n_hi:
        jasp.check_cancelled()
        failed_at: int | None = None
        hi_chk = min(cand + oscillation_guard, n_hi)
        for m in range(cand, hi_chk + 1):
            if eval_prob(m) < target_power:
                failed_at = m
                break
        if failed_at is None:
            return cand
        cand = failed_at + 1
    return None


def nbf01(
    *,
    k: float,
    power: float,
    usd: float = 1.0,
    null: float = 0.0,
    pm: float = 0.0,
    psd: float = 1.0,
    dpm: float = 0.0,
    dpsd: float = 0.0,
    lower_tail: bool = True,
    alternative: str = "twoSided",
    directional: bool = False,
    n_min: int = 2,
    n_max: int = 10000,
) -> int | None:
    return _search_min_integer_n(
        lambda nv: pbf01(
            k=k,
            n=nv,
            usd=usd,
            null=null,
            pm=pm,
            psd=psd,
            dpm=dpm,
            dpsd=dpsd,
            lower_tail=lower_tail,
            alternative=alternative,
            directional=directional,
        ),
        power,
        n_min,
        n_max,
    )


def nnmbf01(
    *,
    k: float,
    power: float,
    usd: float = 1.0,
    null: float = 0.0,
    psd: float = 1.0,
    dpm: float = 0.0,
    dpsd: float = 0.0,
    lower_tail: bool = True,
    alternative: str = "twoSided",
    n_min: int = 2,
    n_max: int = 10000,
) -> int | None:
    return _search_min_integer_n(
        lambda nv: pnmbf01(
            k=k,
            n=nv,
            usd=usd,
            null=null,
            psd=psd,
            dpm=dpm,
            dpsd=dpsd,
            lower_tail=lower_tail,
            alternative=alternative,
        ),
        power,
        n_min,
        n_max,
    )


def ntbf01(
    *,
    k: float,
    power: float,
    null: float = 0.0,
    plocation: float = 0.0,
    pscale: float = 0.7071067811865476,
    pdf: float = 1.0,
    dpm: float = 0.0,
    dpsd: float = 0.0,
    test_type: str = "one.sample",
    ratio: float = 1.0,
    lower_tail: bool = True,
    alternative: str = "twoSided",
    n_min: int = 2,
    n_max: int = 10000,
    t_range_mode: str = "adaptive",
    t_lo: float = -5.0,
    t_hi: float = 5.0,
) -> int | None:
    return _search_min_integer_n(
        lambda nv: ptbf01(
            k=k,
            n=nv,
            null=null,
            plocation=plocation,
            pscale=pscale,
            pdf=pdf,
            dpm=dpm,
            dpsd=dpsd,
            test_type=test_type,
            ratio=ratio,
            lower_tail=lower_tail,
            alternative=alternative,
            t_range_mode=t_range_mode,
            t_lo=t_lo,
            t_hi=t_hi,
        ),
        power,
        n_min,
        n_max,
    )


def nbinbf01(
    *,
    k: float,
    power: float,
    p0: float = 0.5,
    a: float = 1.0,
    b: float = 1.0,
    null_type: str = "point",
    alternative: str = "greater",
    dp: float | None = 0.5,
    da: float = 1.0,
    db: float = 1.0,
    d_lower: float = 0.0,
    d_upper: float = 1.0,
    lower_tail: bool = True,
    n_min: int = 2,
    n_max: int = 10000,
) -> int | None:
    return _search_min_integer_n(
        lambda nv: pbinbf01(
            k=k,
            n=nv,
            p0=p0,
            a=a,
            b=b,
            null_type=null_type,
            alternative=alternative,
            dp=dp,
            da=da,
            db=db,
            d_lower=d_lower,
            d_upper=d_upper,
            lower_tail=lower_tail,
        ),
        power,
        n_min,
        n_max,
        oscillation_guard=10,
    )


# ---------------------------------------------------------------------------
# Sequential Bayes Factor Engine (`pbf01seq`, `ptbf01seq`, `nbf01seq`, `ntbf01seq`)
# ---------------------------------------------------------------------------


def _intersect_intervals(
    ivs_a: Sequence[tuple[float, float]],
    ivs_b: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a1, b1 in ivs_a:
        for a2, b2 in ivs_b:
            lo = max(a1, a2)
            hi = min(b1, b2)
            if hi > lo:
                out.append((lo, hi))
    return out


def _gl_nodes_for_intervals(
    intervals: Sequence[tuple[float, float]],
    mu: float,
    n_per_interval: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre quadrature nodes/weights covering union of continuation intervals."""
    gl_x, gl_w = (_GL_X64, _GL_W64) if n_per_interval >= 64 else (_GL_X48, _GL_W48)
    xs_all: list[np.ndarray] = []
    ws_all: list[np.ndarray] = []
    lo_cap = mu - 10.0
    hi_cap = mu + 10.0
    for a, b in intervals:
        aa = max(a, lo_cap)
        bb = min(b, hi_cap)
        if bb <= aa + 1e-12:
            continue
        mid = 0.5 * (aa + bb)
        half = 0.5 * (bb - aa)
        xs_all.append(mid + half * gl_x)
        ws_all.append(half * gl_w)
    if not xs_all:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    return np.concatenate(xs_all), np.concatenate(ws_all)


def _sequential_markov_fixed_delta(
    eff_n_seq: Sequence[float],
    h1_regions: Sequence[list[tuple[float, float]]],
    h0_regions: Sequence[list[tuple[float, float]]],
    cont_regions: Sequence[list[tuple[float, float]]],
    delta: float,
    n_quad: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact stagewise `(p_h1, p_h0)` for a Brownian-motion test sequence `Z_m ~ N(delta*sqrt(I_m), 1)`."""
    m_len = len(eff_n_seq)
    p_h1 = np.zeros(m_len, dtype=np.float64)
    p_h0 = np.zeros(m_len, dtype=np.float64)

    i0 = float(eff_n_seq[0])
    mu0 = delta * math.sqrt(i0)
    p_h1[0] = _prob_normal_in_intervals(mu0, 1.0, h1_regions[0])
    p_h0[0] = _prob_normal_in_intervals(mu0, 1.0, h0_regions[0])
    if m_len == 1:
        return p_h1, p_h0

    prev_x, w0 = _gl_nodes_for_intervals(cont_regions[0], mu0, n_quad)
    if len(prev_x) == 0:
        return p_h1, p_h0
    prev_h = w0 * stats.norm.pdf(prev_x - mu0)

    for j in range(1, m_len):
        i_prev = float(eff_n_seq[j - 1])
        i_curr = float(eff_n_seq[j])
        di = i_curr - i_prev
        if di <= 0.0:
            # Duplicate information stage: no new data
            continue
        s_prev = math.sqrt(i_prev)
        s_curr = math.sqrt(i_curr)
        s_di = math.sqrt(di)
        cond_mean = (s_prev * prev_x + delta * di) / s_curr
        cond_sd = s_di / s_curr

        # Stagewise probability of landing in H1 region or H0 region
        for a, b in h1_regions[j]:
            pa = 0.0 if (math.isinf(a) and a < 0) else stats.norm.cdf((a - cond_mean) / cond_sd)
            pb = 1.0 if (math.isinf(b) and b > 0) else stats.norm.cdf((b - cond_mean) / cond_sd)
            p_h1[j] += float(np.sum(prev_h * np.maximum(0.0, pb - pa)))
        for a, b in h0_regions[j]:
            pa = 0.0 if (math.isinf(a) and a < 0) else stats.norm.cdf((a - cond_mean) / cond_sd)
            pb = 1.0 if (math.isinf(b) and b > 0) else stats.norm.cdf((b - cond_mean) / cond_sd)
            p_h0[j] += float(np.sum(prev_h * np.maximum(0.0, pb - pa)))

        if j < m_len - 1:
            mu_j = delta * s_curr
            next_x, w_next = _gl_nodes_for_intervals(cont_regions[j], mu_j, n_quad)
            if len(next_x) == 0:
                break
            arg = (s_curr * next_x[:, None] - s_prev * prev_x[None, :] - delta * di) / s_di
            dens = (s_curr / s_di) * stats.norm.pdf(arg) @ prev_h
            prev_x = next_x
            prev_h = w_next * dens

    return p_h1, p_h0


def _sequential_eval(
    eff_n_seq: Sequence[float],
    n_display_seq: Sequence[float],
    h1_regions: Sequence[list[tuple[float, float]]],
    h0_regions: Sequence[list[tuple[float, float]]],
    dpm_rel: float,
    dpsd: float,
    *,
    strict: bool = True,
    n_quad: int = 48,
) -> dict[str, Any]:
    """Compute exact sequential stopping probabilities, cumulative probabilities, and expected N."""
    m_len = len(eff_n_seq)
    cont_regions: list[list[tuple[float, float]]] = []
    for j in range(m_len):
        not_h1 = _complement_intervals(h1_regions[j])
        not_h0 = _complement_intervals(h0_regions[j])
        cont = _intersect_intervals(not_h1, not_h0)
        if not strict and len(cont) > 1:
            # Non-strict approximation uses convex hull (single continuation interval)
            cont = [(cont[0][0], cont[-1][1])]
        cont_regions.append(cont)

    if dpsd <= 0.0:
        p_h1, p_h0 = _sequential_markov_fixed_delta(
            eff_n_seq, h1_regions, h0_regions, cont_regions, float(dpm_rel), n_quad=n_quad
        )
    else:
        # Gauss-Hermite integration over delta ~ N(dpm_rel, dpsd^2)
        gh_z, gh_p = (_GH_Z25, _GH_P25) if n_quad >= 48 else (_GH_Z15, _GH_P15)
        p_h1 = np.zeros(m_len, dtype=np.float64)
        p_h0 = np.zeros(m_len, dtype=np.float64)
        for z_node, w_node in zip(gh_z, gh_p):
            jasp.check_cancelled()
            d_val = float(dpm_rel) + float(dpsd) * float(z_node)
            ph1_k, ph0_k = _sequential_markov_fixed_delta(
                eff_n_seq, h1_regions, h0_regions, cont_regions, d_val, n_quad=n_quad
            )
            p_h1 += float(w_node) * ph1_k
            p_h0 += float(w_node) * ph0_k

    p_h1 = np.clip(p_h1, 0.0, 1.0)
    p_h0 = np.clip(p_h0, 0.0, 1.0)
    cum_h1 = np.clip(np.cumsum(p_h1), 0.0, 1.0)
    cum_h0 = np.clip(np.cumsum(p_h0), 0.0, 1.0)
    cum_indec = np.maximum(0.0, 1.0 - cum_h1 - cum_h0)

    # Stopping distribution for expected N and SD(N): stop at look j < M with prob p_h1[j]+p_h0[j],
    # and remaining probability stops at final look M
    p_stop = p_h1 + p_h0
    if m_len == 1:
        stop_pmf = np.array([1.0], dtype=np.float64)
    else:
        stop_pmf = np.empty(m_len, dtype=np.float64)
        stop_pmf[:-1] = p_stop[:-1]
        stop_pmf[-1] = max(0.0, 1.0 - float(np.sum(stop_pmf[:-1])))

    n_arr = np.asarray(n_display_seq, dtype=np.float64)
    mean_n = float(np.sum(n_arr * stop_pmf))
    var_n = max(0.0, float(np.sum(((n_arr - mean_n) ** 2) * stop_pmf)))
    sd_n = math.sqrt(var_n)

    return {
        "pH1": p_h1.tolist(),
        "pH0": p_h0.tolist(),
        "cumpH1": cum_h1.tolist(),
        "cumpH0": cum_h0.tolist(),
        "cumpIndec": cum_indec.tolist(),
        "stopPmf": stop_pmf.tolist(),
        "meanN": mean_n,
        "sdN": sd_n,
    }


def _extract_boundary_table_points(
    h1_iv: Sequence[tuple[float, float]],
    h0_iv: Sequence[tuple[float, float]],
) -> dict[str, float | None]:
    """Extract `(h1Lower, h1Upper, h0Lower, h0Upper)` threshold boundaries from stopping regions."""
    h1_lower: float | None = None
    h1_upper: float | None = None
    h0_lower: float | None = None
    h0_upper: float | None = None

    for a, b in h1_iv:
        if math.isinf(a) and a < 0 and math.isfinite(b):
            h1_lower = float(b)
        elif math.isfinite(a) and math.isinf(b) and b > 0:
            h1_upper = float(a)
        elif math.isfinite(a) and math.isfinite(b):
            h1_lower = float(a)
            h1_upper = float(b)

    for a, b in h0_iv:
        if math.isinf(a) and a < 0 and math.isfinite(b):
            h0_lower = float(b)
        elif math.isfinite(a) and math.isinf(b) and b > 0:
            h0_upper = float(a)
        elif math.isfinite(a) and math.isfinite(b):
            h0_lower = float(a)
            h0_upper = float(b)

    return {
        "h1Lower": h1_lower,
        "h1Upper": h1_upper,
        "h0Lower": h0_lower,
        "h0Upper": h0_upper,
    }


def pbf01seq(
    *,
    k1: float,
    k0: float,
    n_seq: Sequence[float],
    usd: float = 1.0,
    null: float = 0.0,
    pm: float = 0.0,
    psd: float = 1.0,
    dpm: float = 0.0,
    dpsd: float = 0.0,
    prior_type: str = "normal",  # "normal", "point", "directional", "moment"
    alternative: str = "twoSided",
    strict: bool = True,
    n_quad: int = 48,
) -> dict[str, Any]:
    """Exact sequential BF operating characteristics matching `bfpwr::pbf01seq`."""
    log_k1 = math.log(float(k1))
    log_k0 = math.log(float(k0))
    n_list = [float(x) for x in n_seq]
    # Effective information I_m = n_m / usd^2 => Z_m = (est - null)/se_m ~ N(((theta - null)/usd)*sqrt(n_m), 1)
    # Use eff_n_m = n_m and scaled delta = (dpm - null)/usd, dpsd_scaled = dpsd/usd!
    eff_n_seq = n_list
    dpm_scaled = (float(dpm) - float(null)) / float(usd)
    dpsd_scaled = float(dpsd) / float(usd)

    h1_regions: list[list[tuple[float, float]]] = []
    h0_regions: list[list[tuple[float, float]]] = []
    bounds_list: list[dict[str, float | None]] = []

    for nv in n_list:
        jasp.check_cancelled()
        se = float(usd) / math.sqrt(nv)

        def fn(z: float, _se: float = se) -> float:
            est = float(null) + z * _se
            if prior_type == "directional":
                return log_dirbf01_z(est, _se, null=null, pm=pm, psd=psd, alternative=alternative)
            if prior_type == "moment":
                return log_nmbf01_z(est, _se, null=null, psd=psd, alternative=alternative)
            return log_bf01_z(
                est,
                _se,
                null=null,
                pm=pm,
                psd=0.0 if prior_type == "point" else psd,
                alternative=alternative,
            )

        rad = max(35.0, abs(dpm_scaled) * math.sqrt(nv) + 10.0 * math.sqrt(1.0 + nv * dpsd_scaled ** 2) + 10.0)
        iv_h1 = _find_bf_intervals(
            fn,
            log_k1,
            two_sided=(alternative == "twoSided" and prior_type in ("normal", "moment")),
            direction=alternative,
            search_lo=-rad,
            search_hi=rad,
        )
        # H0 region: log_bf01 >= log_k0 <=> -log_bf01 <= -log_k0
        iv_h0 = _find_bf_intervals(
            lambda z: -fn(z),
            -log_k0,
            two_sided=(alternative == "twoSided" and prior_type in ("normal", "moment")),
            direction=alternative,
            search_lo=-rad,
            search_hi=rad,
        )
        h1_regions.append(iv_h1)
        h0_regions.append(iv_h0)
        bounds_list.append(_extract_boundary_table_points(iv_h1, iv_h0))

    res = _sequential_eval(
        eff_n_seq,
        n_list,
        h1_regions,
        h0_regions,
        dpm_scaled,
        dpsd_scaled,
        strict=strict,
        n_quad=n_quad,
    )
    res["boundaries"] = bounds_list
    return res


def ptbf01seq(
    *,
    k1: float,
    k0: float,
    n_seq: Sequence[float],
    n2_seq: Sequence[float] | None = None,
    null: float = 0.0,
    plocation: float = 0.0,
    pscale: float = 0.7071067811865476,
    pdf: float = 1.0,
    dpm: float = 0.0,
    dpsd: float = 0.0,
    test_type: str = "one.sample",
    ratio: float = 1.0,
    alternative: str = "twoSided",
    strict: bool = True,
    n_quad: int = 48,
    t_range_mode: str = "adaptive",
    t_lo: float = -5.0,
    t_hi: float = 5.0,
) -> dict[str, Any]:
    """Exact sequential t-test BF operating characteristics matching `bfpwr::ptbf01seq`."""
    log_k1 = math.log(float(k1))
    log_k0 = math.log(float(k0))
    n1_list = [float(x) for x in n_seq]

    eff_n_seq: list[float] = []
    n2_list: list[float | None] = []
    for idx, n1v in enumerate(n1_list):
        if test_type == "two.sample":
            n2v = float(n2_seq[idx]) if n2_seq is not None else float(n1v) * float(ratio)
            eff_n_seq.append((n1v * n2v) / (n1v + n2v))
            n2_list.append(n2v)
        else:
            eff_n_seq.append(n1v)
            n2_list.append(None)

    dpm_rel = float(dpm) - float(null)
    h1_regions: list[list[tuple[float, float]]] = []
    h0_regions: list[list[tuple[float, float]]] = []
    bounds_list: list[dict[str, float | None]] = []

    for n1v, n2v, en in zip(n1_list, n2_list, eff_n_seq):
        jasp.check_cancelled()
        mean_t = dpm_rel * math.sqrt(en)
        sd_t = math.sqrt(1.0 + en * float(dpsd) ** 2)
        s_lo, s_hi = _t_search_bounds(mean_t, sd_t, t_range_mode, t_lo, t_hi)

        def fn(tv: float, _n1: float = n1v, _n2: float | None = n2v) -> float:
            return log_tbf01(
                tv,
                _n1,
                _n2,
                null=null,
                plocation=plocation,
                pscale=pscale,
                pdf=pdf,
                alternative=alternative,
            )

        ploc_rel = float(plocation) - float(null)
        iv_h1 = _find_t_bf_intervals(
            fn,
            log_k1,
            alternative=alternative,
            ploc_rel=ploc_rel,
            search_lo=s_lo,
            search_hi=s_hi,
            upper_region=False,
        )
        iv_h0 = _find_t_bf_intervals(
            fn,
            log_k0,
            alternative=alternative,
            ploc_rel=ploc_rel,
            search_lo=s_lo,
            search_hi=s_hi,
            upper_region=True,
        )
        h1_regions.append(iv_h1)
        h0_regions.append(iv_h0)
        bounds_list.append(_extract_boundary_table_points(iv_h1, iv_h0))

    res = _sequential_eval(
        eff_n_seq,
        n1_list,
        h1_regions,
        h0_regions,
        dpm_rel,
        float(dpsd),
        strict=strict,
        n_quad=n_quad,
    )
    res["boundaries"] = bounds_list
    return res


def _schedule_from_max_n(max_n: int, timing: Sequence[float], min_n: int = 2) -> list[int]:
    """Build strictly increasing integer look schedule from `max_n` and information fractions."""
    raw = [max(min_n, int(math.ceil(max_n * float(t)))) for t in timing]
    raw[-1] = max(min_n, int(max_n))
    # Deduplicate preserving order
    out: list[int] = []
    for v in raw:
        if not out or v > out[-1]:
            out.append(v)
    return out


def search_sequential_max_n(
    eval_at_max_n: Callable[[int], float],
    target_power: float,
    n_lo: int,
    n_hi: int,
    *,
    strategy: str = "adaptive",
) -> int | None:
    """Search for minimum maximum sample size `N_max in [n_lo, n_hi]` reaching `target_power`."""
    lo = max(2, int(n_lo))
    hi = max(lo, int(n_hi))

    if strategy == "exhaustive":
        for cand in range(lo, hi + 1):
            jasp.check_cancelled()
            if eval_at_max_n(cand) >= target_power:
                return cand
        return None

    # Adaptive search: check lo, exponential probe + binary search
    if eval_at_max_n(lo) >= target_power:
        return lo

    probe_lo = lo
    probe_hi = lo
    step = max(1, (hi - lo) // 64)
    step = min(step, 16)
    found = False
    while probe_hi < hi:
        jasp.check_cancelled()
        nxt = min(hi, probe_hi + step)
        if eval_at_max_n(nxt) >= target_power:
            probe_hi = nxt
            found = True
            break
        probe_lo = nxt
        probe_hi = nxt
        step = min(step * 2, max(1, (hi - probe_lo) // 2 + 1))

    if not found:
        if eval_at_max_n(hi) >= target_power:
            probe_hi = hi
            found = True
        else:
            return None

    # Binary search on (probe_lo, probe_hi]
    while probe_hi - probe_lo > 1:
        jasp.check_cancelled()
        mid = (probe_lo + probe_hi) // 2
        if eval_at_max_n(mid) >= target_power:
            probe_hi = mid
        else:
            probe_lo = mid
    return int(probe_hi)
