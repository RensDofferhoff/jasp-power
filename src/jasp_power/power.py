"""Classical Power Analysis (`Power`) matching Classic JASP `jaspPower` / `pwr`."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator
from scipy import optimize, stats

import jasp

from ._common import (
    AlternativeQML,
    CITATIONS,
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_str,
    filter_finite_xy,
    format_fixed,
    format_num,
    make_footnotes,
)

PowerTestType = Literal[
    "independentSamplesTTest",
    "pairedSamplesTTest",
    "oneSampleTTest",
    "oneSampleZTest",
    "oneSampleProportion",
    "twoSamplesProportion",
    "oneSampleVarianceRatio",
    "twoSamplesVarianceRatio",
    "oneSamplePoisson",
    "twoSamplesPoisson",
]

PowerCalculationType = Literal["sampleSize", "power", "effectSize"]
EffectDirectionType = Literal["greater", "less"]

_T_Z_TESTS = {
    "independentSamplesTTest",
    "pairedSamplesTTest",
    "oneSampleTTest",
    "oneSampleZTest",
}
_PROP_TESTS = {"oneSampleProportion", "twoSamplesProportion"}
_VAR_TESTS = {"oneSampleVarianceRatio", "twoSamplesVarianceRatio"}
_POIS_TESTS = {"oneSamplePoisson", "twoSamplesPoisson"}
_TWO_SAMPLE_TESTS = {
    "independentSamplesTTest",
    "twoSamplesProportion",
    "twoSamplesVarianceRatio",
    "twoSamplesPoisson",
}


class PowerOptions(jasp.OptionsModel):
    test: PowerTestType = "independentSamplesTTest"
    calculation: PowerCalculationType = "sampleSize"
    effectDirection: EffectDirectionType = "greater"
    baselineProportion: float = 0.5
    comparisonProportion: float = 0.6
    effectSize: float = 0.5
    varianceRatio: float = 2.0
    power: float = 0.9
    alpha: float = 0.05
    sampleSize: int = 20
    sampleSizeRatio: float = 1.0
    alternative: AlternativeQML = "twoSided"

    # Plots & text
    powerContour: bool = True
    powerDemonstration: bool = False
    powerByEffectSize: bool = True
    powerBySampleSize: bool = False
    logSampleSize: bool = True
    text: bool = True

    # Synthetic dataset export
    firstGroupMean: float = 0.0
    secondGroupMean: float = 0.0
    testValue: float = 0.0
    firstGroupSd: float = 1.0
    populationSd: float = 1.0
    secondGroupSd: float = 1.0
    effectDirectionSyntheticDataset: EffectDirectionType = "greater"
    savePath: str = ""
    saveDataset: bool = False
    setSeed: bool = False
    seed: int = 1

    # Optional UI sizing hints
    plotWidth: int = 480
    plotHeight: int = 340

    @field_validator(
        "test",
        "calculation",
        "effectDirection",
        "alternative",
        "effectDirectionSyntheticDataset",
        "savePath",
        mode="before",
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_str(v)

    @field_validator(
        "baselineProportion",
        "comparisonProportion",
        "effectSize",
        "varianceRatio",
        "power",
        "alpha",
        "sampleSizeRatio",
        "firstGroupMean",
        "secondGroupMean",
        "testValue",
        "firstGroupSd",
        "populationSd",
        "secondGroupSd",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator("sampleSize", "seed", "plotWidth", "plotHeight", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "powerContour",
        "powerDemonstration",
        "powerByEffectSize",
        "powerBySampleSize",
        "logSampleSize",
        "text",
        "saveDataset",
        "setSeed",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


# ---------------------------------------------------------------------------
# Pure mathematical power primitives matching R `pwr` & Classic `commonPower.R`
# ---------------------------------------------------------------------------


def _cohen_h(p1: float, p0: float) -> float:
    p1c = min(max(p1, 0.0), 1.0)
    p0c = min(max(p0, 0.0), 1.0)
    return 2.0 * (math.asin(math.sqrt(p1c)) - math.asin(math.sqrt(p0c)))


def _brentq_safe(fn, lo: float, hi: float, *, xtol: float = 1e-12, rtol: float = 1e-12) -> float:
    flo = fn(lo)
    fhi = fn(hi)
    if not (math.isfinite(flo) and math.isfinite(fhi)):
        raise ValueError("Unable to evaluate power equation at bracket endpoints.")
    if flo == 0.0:
        return float(lo)
    if fhi == 0.0:
        return float(hi)
    if flo * fhi > 0.0:
        raise ValueError("Root not bracketed.")
    return float(optimize.brentq(fn, lo, hi, xtol=xtol, rtol=rtol, maxiter=300))


def _power_t(eff_n: float, df: float, d: float, alpha: float, alternative: str) -> float:
    if eff_n <= 0.0 or df <= 0.0:
        return float("nan")
    ncp = d * math.sqrt(eff_n)

    def _nct_sf(x: float, df_v: float, nc_v: float) -> float:
        if df_v > 5000.0 or abs(nc_v) > 35.0:
            # Asymptotic exact noncentral-t normal match for large df/ncp (avoids SciPy nct NaN overflow)
            sd = math.sqrt(1.0 + (x * x) / (2.0 * df_v))
            return float(stats.norm.sf((x - nc_v) / sd))
        val = float(stats.nct.sf(x, df_v, nc=nc_v))
        if math.isnan(val):
            sd = math.sqrt(1.0 + (x * x) / (2.0 * df_v))
            return float(stats.norm.sf((x - nc_v) / sd))
        return val

    def _nct_cdf(x: float, df_v: float, nc_v: float) -> float:
        if df_v > 5000.0 or abs(nc_v) > 35.0:
            sd = math.sqrt(1.0 + (x * x) / (2.0 * df_v))
            return float(stats.norm.cdf((x - nc_v) / sd))
        val = float(stats.nct.cdf(x, df_v, nc=nc_v))
        if math.isnan(val):
            sd = math.sqrt(1.0 + (x * x) / (2.0 * df_v))
            return float(stats.norm.cdf((x - nc_v) / sd))
        return val

    if alternative == "twoSided":
        crit = float(stats.t.isf(alpha / 2.0, df))
        return _nct_sf(crit, df, abs(ncp)) + _nct_cdf(-crit, df, abs(ncp))
    if alternative == "greater":
        crit = float(stats.t.isf(alpha, df))
        return _nct_sf(crit, df, ncp)
    crit = float(stats.t.ppf(alpha, df))
    return _nct_cdf(crit, df, ncp)


def _power_z(n: float, d: float, alpha: float, alternative: str) -> float:
    if n <= 0.0:
        return float("nan")
    ncp = d * math.sqrt(n)
    if alternative == "twoSided":
        crit = float(stats.norm.isf(alpha / 2.0))
        return float(stats.norm.sf(crit - abs(ncp)) + stats.norm.cdf(-crit - abs(ncp)))
    if alternative == "greater":
        crit = float(stats.norm.isf(alpha))
        return float(stats.norm.sf(crit - ncp))
    crit = float(stats.norm.ppf(alpha))
    return float(stats.norm.cdf(crit - ncp))


def _power_prop(eff_n: float, p1: float, p0: float, alpha: float, alternative: str) -> float:
    if eff_n <= 0.0:
        return float("nan")
    h = _cohen_h(p1, p0)
    if alternative == "twoSided":
        ah = abs(h)
        crit = float(stats.norm.isf(alpha / 2.0))
        return float(stats.norm.sf(crit - ah * math.sqrt(eff_n)) + stats.norm.cdf(-crit - ah * math.sqrt(eff_n)))
    if alternative == "greater":
        crit = float(stats.norm.isf(alpha))
        return float(stats.norm.sf(crit - h * math.sqrt(eff_n)))
    crit = float(stats.norm.ppf(alpha))
    return float(stats.norm.cdf(crit - h * math.sqrt(eff_n)))


def _power_var1(n: float, rho: float, alpha: float, alternative: str) -> float:
    df = n - 1.0
    if df <= 0.0 or rho <= 0.0:
        return float("nan")
    if alternative == "greater":
        return float(stats.chi2.sf(stats.chi2.isf(alpha, df) / rho, df))
    if alternative == "less":
        return float(stats.chi2.cdf(stats.chi2.ppf(alpha, df) / rho, df))
    return float(
        stats.chi2.sf(stats.chi2.isf(alpha / 2.0, df) / rho, df)
        + stats.chi2.cdf(stats.chi2.ppf(alpha / 2.0, df) / rho, df)
    )


def _power_var2(n1: float, n2: float, rho: float, alpha: float, alternative: str) -> float:
    df1 = n1 - 1.0
    df2 = n2 - 1.0
    if df1 <= 0.0 or df2 <= 0.0 or rho <= 0.0:
        return float("nan")
    if alternative == "greater":
        return float(stats.f.sf(stats.f.isf(alpha, df1, df2) / rho, df1, df2))
    if alternative == "less":
        return float(stats.f.cdf(stats.f.ppf(alpha, df1, df2) / rho, df1, df2))
    return float(
        stats.f.sf(stats.f.isf(alpha / 2.0, df1, df2) / rho, df1, df2)
        + stats.f.cdf(stats.f.ppf(alpha / 2.0, df1, df2) / rho, df1, df2)
    )


def _power_pois1(n: float, lam1: float, lam0: float, alpha: float, alternative: str) -> float:
    if n <= 0.0 or lam1 <= 0.0 or lam0 <= 0.0:
        return float("nan")
    se0 = math.sqrt(lam0 / n)
    se1 = math.sqrt(lam1 / n)
    if alternative == "greater":
        z = float(stats.norm.isf(alpha))
        return float(stats.norm.sf((z * se0 + lam0 - lam1) / se1))
    if alternative == "less":
        z = float(stats.norm.isf(alpha))
        return float(stats.norm.sf((z * se0 + lam1 - lam0) / se1))
    z = float(stats.norm.isf(alpha / 2.0))
    return float(
        stats.norm.sf((z * se0 + lam0 - lam1) / se1)
        + stats.norm.sf((z * se0 + lam1 - lam0) / se1)
    )


def _power_pois2(n1: float, n2: float, lam1: float, lam2: float, alpha: float, alternative: str) -> float:
    if n1 <= 0.0 or n2 <= 0.0 or lam1 <= 0.0 or lam2 <= 0.0:
        return float("nan")
    if lam1 * n1 < 30.0 or lam2 * n2 < 30.0:
        num = math.sqrt(lam2) - math.sqrt(lam1)
        den = 0.5 * math.sqrt(1.0 / n1 + 1.0 / n2)
    else:
        num = lam2 - lam1
        den = math.sqrt(lam1 / n1 + lam2 / n2)
    ratio = num / den
    if alternative == "less":
        z = float(stats.norm.isf(alpha))
        return float(stats.norm.cdf(ratio - z))
    if alternative == "greater":
        z = float(stats.norm.isf(alpha))
        return float(stats.norm.sf(ratio + z))
    z = float(stats.norm.isf(alpha / 2.0))
    return float(stats.norm.sf(ratio + z) + stats.norm.cdf(ratio - z))


def _eval_power(
    test: str,
    n1: float,
    n2: float,
    es: float,
    p0: float,
    alpha: float,
    alternative: str,
) -> float:
    if test == "independentSamplesTTest":
        eff_n = (n1 * n2) / (n1 + n2)
        return _power_t(eff_n, n1 + n2 - 2.0, es, alpha, alternative)
    if test in ("pairedSamplesTTest", "oneSampleTTest"):
        return _power_t(n1, n1 - 1.0, es, alpha, alternative)
    if test == "oneSampleZTest":
        return _power_z(n1, es, alpha, alternative)
    if test == "oneSampleProportion":
        return _power_prop(n1, es, p0, alpha, alternative)
    if test == "twoSamplesProportion":
        eff_n = (n1 * n2) / (n1 + n2)
        return _power_prop(eff_n, es, p0, alpha, alternative)
    if test == "oneSampleVarianceRatio":
        return _power_var1(n1, es, alpha, alternative)
    if test == "twoSamplesVarianceRatio":
        return _power_var2(n1, n2, es, alpha, alternative)
    if test == "oneSamplePoisson":
        return _power_pois1(n1, es, p0 if p0 > 0 else 1.0, alpha, alternative)
    if test == "twoSamplesPoisson":
        return _power_pois2(n1, n2, es, p0 if p0 > 0 else 1.0, alpha, alternative)
    raise ValueError(f"Unsupported power test: {test}")


def _bracket_and_solve_n(fn, lo: float, hi_max: float = 1e9) -> float:
    if fn(lo) >= 0.0:
        return float(lo)
    hi = max(lo * 2.0, 16.0)
    while hi < hi_max and fn(hi) < 0.0:
        lo = hi
        hi = min(hi_max, hi * 2.0)
    return _brentq_safe(fn, lo, hi)


def _solve_n(
    test: str,
    n_ratio: float,
    es: float,
    p0: float,
    alpha: float,
    target_power: float,
    alternative: str,
) -> float:
    """Solve continuous sample size `n` (or `n1` for two-sample tests) matching `pwr`."""
    if test == "independentSamplesTTest":
        lo = max(2.0 + 1e-7, (2.0 + 1e-7) / (1.0 + n_ratio))
        return _bracket_and_solve_n(
            lambda x: _power_t(x * n_ratio / (1.0 + n_ratio), x * (1.0 + n_ratio) - 2.0, es, alpha, alternative) - target_power,
            lo,
        )

    if test in ("pairedSamplesTTest", "oneSampleTTest"):
        return _bracket_and_solve_n(lambda x: _power_t(x, x - 1.0, es, alpha, alternative) - target_power, 2.0 + 1e-7)

    if test == "oneSampleZTest":
        return _bracket_and_solve_n(lambda x: _power_z(x, es, alpha, alternative) - target_power, 1e-7)

    if test == "oneSampleProportion":
        return _bracket_and_solve_n(lambda x: _power_prop(x, es, p0, alpha, alternative) - target_power, 1e-7)

    if test == "twoSamplesProportion":
        lo = (2.0 + 1e-7) if n_ratio >= 1.0 else (2.0 / n_ratio + 1e-7)
        return _bracket_and_solve_n(
            lambda x: _power_prop(x * n_ratio / (1.0 + n_ratio), es, p0, alpha, alternative) - target_power,
            lo,
        )

    if test == "oneSampleVarianceRatio":
        return _bracket_and_solve_n(lambda x: _power_var1(x, es, alpha, alternative) - target_power, 2.0 + 1e-7)

    if test == "twoSamplesVarianceRatio":
        lo = (2.0 + 1e-7) if n_ratio >= 1.0 else (2.0 / n_ratio + 1e-7)
        return _bracket_and_solve_n(lambda x: _power_var2(x, x * n_ratio, es, alpha, alternative) - target_power, lo)

    if test == "oneSamplePoisson":
        return _bracket_and_solve_n(lambda x: _power_pois1(x, es, p0 if p0 > 0 else 1.0, alpha, alternative) - target_power, 2.0, 1e7)

    if test == "twoSamplesPoisson":
        return _bracket_and_solve_n(lambda x: _power_pois2(x, x * n_ratio, es, p0 if p0 > 0 else 1.0, alpha, alternative) - target_power, 2.0, 1e7)

    raise ValueError(f"Unsupported power test: {test}")


def _solve_es(
    test: str,
    n1: float,
    n2: float,
    p0: float,
    alpha: float,
    target_power: float,
    alternative: str,
    effect_direction: str = "greater",
) -> float:
    """Solve minimum detectable effect size (`d`, `p1`, or `rho`)."""
    if test in _T_Z_TESTS:
        if target_power < alpha:
            raise ValueError("Target power cannot be less than alpha.")
        if alternative == "less":
            # Classic jaspPower tests d > 0 for twoSided/greater and d < 0 for less
            lo, hi = -10.0, 0.0
            while _eval_power(test, n1, n2, lo, p0, alpha, alternative) < target_power and lo > -1e4:
                lo *= 2.0
            return _brentq_safe(
                lambda x: _eval_power(test, n1, n2, x, p0, alpha, alternative) - target_power,
                lo,
                hi,
            )
        lo, hi = 1e-9, 10.0
        while _eval_power(test, n1, n2, hi, p0, alpha, alternative) < target_power and hi < 1e4:
            hi *= 2.0
        return _brentq_safe(
            lambda x: _eval_power(test, n1, n2, x, p0, alpha, alternative) - target_power,
            lo,
            hi,
        )

    if test in _PROP_TESTS:
        if alternative == "greater":
            return _brentq_safe(
                lambda p: _eval_power(test, n1, n2, p, p0, alpha, alternative) - target_power,
                p0,
                1.0 - 1e-10,
            )
        if alternative == "less":
            return _brentq_safe(
                lambda p: _eval_power(test, n1, n2, p, p0, alpha, alternative) - target_power,
                1e-10,
                p0,
            )
        # twoSided: solve both branches and pick by effect_direction
        r_gt: float | None = None
        r_lt: float | None = None
        try:
            r_gt = _brentq_safe(
                lambda p: _eval_power(test, n1, n2, p, p0, alpha, alternative) - target_power,
                p0,
                1.0 - 1e-10,
            )
        except ValueError:
            r_gt = None
        try:
            r_lt = _brentq_safe(
                lambda p: _eval_power(test, n1, n2, p, p0, alpha, alternative) - target_power,
                1e-10,
                p0,
            )
        except ValueError:
            r_lt = None
        if r_gt is None and r_lt is None:
            raise ValueError("No valid comparison proportion found in (0, 1).")
        if effect_direction == "less":
            return r_lt if r_lt is not None else float("nan")
        return r_gt if r_gt is not None else float("nan")

    if test in _VAR_TESTS:
        if alternative == "greater":
            return _brentq_safe(
                lambda r: _eval_power(test, n1, n2, r, p0, alpha, alternative) - target_power,
                1.0 + 1e-10,
                1e9,
            )
        if alternative == "less":
            return _brentq_safe(
                lambda r: _eval_power(test, n1, n2, r, p0, alpha, alternative) - target_power,
                1e-10,
                1.0 - 1e-10,
            )
        r_gt = None
        r_lt = None
        try:
            r_gt = _brentq_safe(
                lambda r: _eval_power(test, n1, n2, r, p0, alpha, alternative) - target_power,
                1.0 + 1e-10,
                1e9,
            )
        except ValueError:
            r_gt = None
        try:
            r_lt = _brentq_safe(
                lambda r: _eval_power(test, n1, n2, r, p0, alpha, alternative) - target_power,
                1e-10,
                1.0 - 1e-10,
            )
        except ValueError:
            r_lt = None
        if r_gt is None and r_lt is None:
            raise ValueError("No valid variance ratio solution found.")
        if effect_direction == "less":
            return r_lt if r_lt is not None else float("nan")
        return r_gt if r_gt is not None else float("nan")

    if test in _POIS_TESTS:
        lam0 = p0 if p0 > 0 else 1.0
        lo = lam0 + 1e-10 if alternative in ("twoSided", "greater") else 1e-10
        hi = 1e7 if alternative in ("twoSided", "greater") else max(lam0 - 1e-10, 1e-9)
        return _brentq_safe(
            lambda x: _eval_power(test, n1, n2, x, lam0, alpha, alternative) - target_power,
            lo,
            hi,
        )

    raise ValueError(f"Unsupported power test: {test}")


# ---------------------------------------------------------------------------
# Granular cached computation steps
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _compute_power_core(
    test: str,
    calculation: str,
    alternative: str,
    effect_direction: str,
    alpha: float,
    target_power: float,
    sample_size: int,
    sample_size_ratio: float,
    effect_size: float,
    baseline_proportion: float,
    comparison_proportion: float,
    variance_ratio: float,
) -> dict[str, Any]:
    """Core power/sample-size/effect-size solver (CAS-cached on primitive inputs only)."""
    if test in _VAR_TESTS:
        es_input = float(variance_ratio)
    elif test in _PROP_TESTS:
        es_input = float(comparison_proportion)
    else:
        es_input = float(effect_size)

    p0 = float(baseline_proportion)
    n_ratio = float(sample_size_ratio) if test in _TWO_SAMPLE_TESTS else 1.0
    n1_in = int(sample_size)
    n2_in = int(math.ceil(n1_in * n_ratio)) if test in _TWO_SAMPLE_TESTS else n1_in

    if calculation == "sampleSize":
        raw_n = _solve_n(test, n_ratio, es_input, p0, alpha, target_power, alternative)
        n1 = int(math.ceil(raw_n))
        n2 = int(math.ceil(n1 * n_ratio)) if test in _TWO_SAMPLE_TESTS else n1
        actual_power = _eval_power(test, float(n1), float(n2), es_input, p0, alpha, alternative)
        es_val = es_input
        pow_val = float(target_power)
    elif calculation == "power":
        n1 = n1_in
        n2 = n2_in
        es_val = es_input
        pow_val = _eval_power(test, float(n1), float(n2), es_input, p0, alpha, alternative)
        actual_power = pow_val
    elif calculation == "effectSize":
        n1 = n1_in
        n2 = n2_in
        es_val = _solve_es(test, float(n1), float(n2), p0, alpha, target_power, alternative, effect_direction)
        pow_val = float(target_power)
        actual_power = _eval_power(test, float(n1), float(n2), es_val, p0, alpha, alternative) if math.isfinite(es_val) else float(target_power)
    else:
        raise ValueError(f"Unsupported calculation target: {calculation}")

    cohen_h_val = abs(_cohen_h(es_val, p0)) if (test in _PROP_TESTS and math.isfinite(es_val)) else None

    return {
        "n1": n1,
        "n2": n2,
        "n_ratio": n_ratio,
        "es": es_val,
        "cohen_h": cohen_h_val,
        "power": pow_val,
        "actual_power": actual_power,
        "alpha": float(alpha),
        "p0": p0,
    }


@jasp.step(cache="auto")
def _compute_power_es_thresholds(
    test: str,
    n1: int,
    n2: int,
    alpha: float,
    alternative: str,
    effect_direction: str,
    baseline_proportion: float,
    design_es: float,
) -> dict[str, Any]:
    """Compute effect-size thresholds for 50%, 80%, and 95% power."""
    probs = (0.50, 0.80, 0.95)
    # Determine effective direction for two-sided proportion/variance tests
    eff_dir = effect_direction
    if alternative == "twoSided":
        if test in _PROP_TESTS and math.isfinite(design_es):
            eff_dir = "less" if design_es < baseline_proportion else "greater"
        elif test in _VAR_TESTS and math.isfinite(design_es):
            eff_dir = "less" if design_es < 1.0 else "greater"

    thresholds: list[float] = []
    for p in probs:
        jasp.check_cancelled()
        val = _solve_es(test, float(n1), float(n2), baseline_proportion, alpha, p, alternative, eff_dir)
        if test in _PROP_TESTS:
            thresholds.append(abs(_cohen_h(val, baseline_proportion)) if math.isfinite(val) else float("nan"))
        elif test in _T_Z_TESTS:
            thresholds.append(abs(val))
        else:
            thresholds.append(val)

    return {
        "thresholds": thresholds,
        "eff_dir": eff_dir,
    }


def _effect_to_plot_scalar(test: str, es: float, p0: float) -> float:
    if test in _T_Z_TESTS:
        return abs(es)
    if test in _PROP_TESTS:
        return abs(_cohen_h(es, p0))
    return es


def _plot_scalar_to_es(test: str, val: float, p0: float, alternative: str, eff_dir: str) -> float:
    if test in _T_Z_TESTS:
        return -val if alternative == "less" else val
    if test in _PROP_TESTS:
        # |h| -> p1 = sin((asin(sqrt(p0)) ± h/2))^2
        theta0 = math.asin(math.sqrt(min(max(p0, 1e-12), 1.0 - 1e-12)))
        sign = -1.0 if (alternative == "less" or (alternative == "twoSided" and eff_dir == "less")) else 1.0
        theta1 = min(max(theta0 + sign * val / 2.0, 1e-9), math.pi / 2.0 - 1e-9)
        return math.sin(theta1) ** 2
    return val


@jasp.step(cache="auto")
def _compute_power_contour_grid(
    test: str,
    n1: int,
    n2: int,
    n_ratio: float,
    es: float,
    alpha: float,
    alternative: str,
    eff_dir: str,
    p0: float,
) -> dict[str, Any]:
    """Compute a clean 28x28 grid of (sample size, effect size, power) for the Power Contour plot."""
    n_grid_len = 28
    d_grid_len = 28
    delta_plot = _effect_to_plot_scalar(test, es, p0)

    n_min = 3.0 if test not in ("oneSampleZTest", "oneSampleProportion") else 2.0
    if test in _TWO_SAMPLE_TESTS and n_ratio < 1.0:
        n_min = max(n_min, math.ceil(2.0 / n_ratio) + 1.0)
    n_max = max(100.0, float(n1) * 1.5, n_min * 2.0)

    log_edges = np.linspace(math.log10(n_min), math.log10(n_max), n_grid_len + 1)
    n_edges = 10.0 ** log_edges
    n_mids = np.sqrt(n_edges[:-1] * n_edges[1:])

    if test in _VAR_TESTS:
        if alternative == "less" or (alternative == "twoSided" and es < 1.0):
            d_lo = max(0.05, min(es * 0.5, 0.2))
            d_hi = 1.0
        else:
            d_lo = 1.0
            d_hi = max(3.0, es * 1.5)
    elif test in _PROP_TESTS:
        # max achievable |h| in chosen direction
        theta0 = math.asin(math.sqrt(min(max(p0, 1e-9), 1.0 - 1e-9)))
        max_h = 2.0 * (theta0 if (alternative == "less" or (alternative == "twoSided" and eff_dir == "less")) else (math.pi / 2.0 - theta0))
        d_lo = 0.0
        d_hi = min(max_h * 0.98, max(delta_plot * 1.5, 0.5))
    else:
        d_lo = 0.0
        d_hi = max(2.0, delta_plot * 1.5)

    d_edges = np.linspace(d_lo, d_hi, d_grid_len + 1)
    d_mids = 0.5 * (d_edges[:-1] + d_edges[1:])

    x1_list: list[float] = []
    x2_list: list[float] = []
    y1_list: list[float] = []
    y2_list: list[float] = []
    pwr_list: list[float] = []

    for j in range(d_grid_len):
        jasp.check_cancelled()
        es_j = _plot_scalar_to_es(test, float(d_mids[j]), p0, alternative, eff_dir)
        for i in range(n_grid_len):
            ni = float(n_mids[i])
            n2i = ni * n_ratio if test in _TWO_SAMPLE_TESTS else ni
            pw = _eval_power(test, ni, n2i, es_j, p0, alpha, alternative)
            if math.isfinite(pw):
                x1_list.append(float(n_edges[i]))
                x2_list.append(float(n_edges[i + 1]))
                y1_list.append(float(d_edges[j]))
                y2_list.append(float(d_edges[j + 1]))
                pwr_list.append(float(min(max(pw, 0.0), 1.0)))

    return {
        "x1": x1_list,
        "x2": x2_list,
        "y1": y1_list,
        "y2": y2_list,
        "power": pwr_list,
        "n_min": float(n_min),
        "n_max": float(n_max),
        "d_min": float(d_lo),
        "d_max": float(d_hi),
        "design_n": float(n1),
        "design_d": float(delta_plot),
    }


@jasp.step(cache="auto")
def _compute_power_curve_es_data(
    test: str,
    n1: int,
    n2: int,
    es: float,
    power_val: float,
    alpha: float,
    alternative: str,
    eff_dir: str,
    p0: float,
) -> dict[str, Any]:
    """Compute Power Curve by Effect Size coordinates."""
    delta_plot = _effect_to_plot_scalar(test, es, p0)
    try:
        es99 = _solve_es(test, float(n1), float(n2), p0, alpha, 0.99, alternative, eff_dir)
        d99 = _effect_to_plot_scalar(test, es99, p0) if math.isfinite(es99) else delta_plot * 1.5
    except ValueError:
        d99 = delta_plot * 1.5

    if test in _VAR_TESTS:
        if alternative == "less" or (alternative == "twoSided" and es < 1.0):
            d_lo = max(0.02, min(es * 0.7, d99 * 0.9))
            d_hi = 1.0
        else:
            d_lo = 1.0
            d_hi = max(es * 1.25, d99 * 1.05, 1.5)
    elif test in _PROP_TESTS:
        theta0 = math.asin(math.sqrt(min(max(p0, 1e-9), 1.0 - 1e-9)))
        max_h = 2.0 * (theta0 if (alternative == "less" or (alternative == "twoSided" and eff_dir == "less")) else (math.pi / 2.0 - theta0))
        d_lo = 0.0
        d_hi = min(max_h * 0.99, max(delta_plot * 1.25, d99 * 1.05, 0.2))
    else:
        d_lo = 0.0
        d_hi = max(delta_plot * 1.25, d99 * 1.05, 0.5)

    dd = np.linspace(d_lo, d_hi, 128)
    yy = []
    for v in dd:
        es_v = _plot_scalar_to_es(test, float(v), p0, alternative, eff_dir)
        pw = _eval_power(test, float(n1), float(n2), es_v, p0, alpha, alternative)
        yy.append(float(min(max(pw, 0.0), 1.0)) if math.isfinite(pw) else float("nan"))

    x_clean, y_clean = filter_finite_xy(dd, yy)
    return {
        "x": x_clean,
        "y": y_clean,
        "d_min": float(d_lo),
        "d_max": float(d_hi),
        "design_d": float(delta_plot),
        "design_power": float(min(max(power_val, 0.0), 1.0)),
    }


@jasp.step(cache="auto")
def _compute_power_curve_n_data(
    test: str,
    n1: int,
    n_ratio: float,
    es: float,
    power_val: float,
    alpha: float,
    alternative: str,
    p0: float,
    log_x: bool,
) -> dict[str, Any]:
    """Compute Power Curve by Sample Size coordinates."""
    n_min = 3.0 if test not in ("oneSampleZTest", "oneSampleProportion") else 2.0
    if test in _TWO_SAMPLE_TESTS and n_ratio < 1.0:
        n_min = max(n_min, math.ceil(2.0 / n_ratio) + 1.0)
    try:
        n99 = _solve_n(test, n_ratio, es, p0, alpha, 0.99, alternative)
    except ValueError:
        n99 = float(n1) * 2.0
    n_max = max(float(n1) * 1.25, float(n99) * 1.05, n_min + 10.0)
    n_max = min(n_max, 1e6)

    if log_x:
        nn = np.geomspace(n_min, n_max, 128)
    else:
        nn = np.linspace(n_min, n_max, 128)

    yy = []
    for nv in nn:
        n2v = float(nv) * n_ratio if test in _TWO_SAMPLE_TESTS else float(nv)
        pw = _eval_power(test, float(nv), n2v, es, p0, alpha, alternative)
        yy.append(float(min(max(pw, 0.0), 1.0)) if math.isfinite(pw) else float("nan"))

    x_clean, y_clean = filter_finite_xy(nn, yy)
    return {
        "x": x_clean,
        "y": y_clean,
        "n_min": float(n_min),
        "n_max": float(n_max),
        "design_n": float(n1),
        "design_power": float(min(max(power_val, 0.0), 1.0)),
    }


@jasp.step(cache="auto")
def _compute_power_dist_data(
    test: str,
    n1: int,
    n2: int,
    es: float,
    alpha: float,
    alternative: str,
    p0: float,
) -> dict[str, Any]:
    """Compute null and alternative sampling densities and critical region for Power Demonstration."""
    n_pts = 200
    if test in _T_Z_TESTS:
        eff_n = (n1 * n2) / (n1 + n2) if test == "independentSamplesTTest" else float(n1)
        scale = 1.0 / math.sqrt(eff_n)
        d_plot = es if alternative != "twoSided" else abs(es)
        if test == "oneSampleZTest":
            if alternative == "twoSided":
                c_hi = float(stats.norm.isf(alpha / 2.0)) * scale
                c_lo = -c_hi
            elif alternative == "greater":
                c_hi = float(stats.norm.isf(alpha)) * scale
                c_lo = float("-inf")
            else:
                c_hi = float("inf")
                c_lo = float(stats.norm.ppf(alpha)) * scale
            x_lo = min(-3.5 * scale, d_plot - 3.5 * scale)
            x_hi = max(3.5 * scale, d_plot + 3.5 * scale)
            xx = np.linspace(x_lo, x_hi, n_pts)
            y0 = stats.norm.pdf(xx, loc=0.0, scale=scale)
            y1 = stats.norm.pdf(xx, loc=d_plot, scale=scale)
        else:
            df = float(n1 + n2 - 2) if test == "independentSamplesTTest" else float(n1 - 1)
            ncp = d_plot * math.sqrt(eff_n)
            if alternative == "twoSided":
                c_hi = float(stats.t.isf(alpha / 2.0, df)) * scale
                c_lo = -c_hi
            elif alternative == "greater":
                c_hi = float(stats.t.isf(alpha, df)) * scale
                c_lo = float("-inf")
            else:
                c_hi = float("inf")
                c_lo = float(stats.t.ppf(alpha, df)) * scale
            x_lo = min(float(stats.t.ppf(0.001, df)) * scale, d_plot - 4.0 * scale)
            x_hi = max(float(stats.t.isf(0.001, df)) * scale, d_plot + 4.0 * scale)
            xx = np.linspace(x_lo, x_hi, n_pts)
            y0 = stats.t.pdf(xx / scale, df) / scale
            y1 = stats.nct.pdf(xx / scale, df, nc=ncp) / scale
    elif test in _PROP_TESTS:
        eff_n = (n1 * n2) / (n1 + n2) if test == "twoSamplesProportion" else float(n1)
        scale = 1.0 / math.sqrt(eff_n)
        h = _cohen_h(es, p0)
        h_plot = abs(h) if alternative == "twoSided" else h
        if alternative == "twoSided":
            c_hi = float(stats.norm.isf(alpha / 2.0)) * scale
            c_lo = -c_hi
        elif alternative == "greater":
            c_hi = float(stats.norm.isf(alpha)) * scale
            c_lo = float("-inf")
        else:
            c_hi = float("inf")
            c_lo = float(stats.norm.ppf(alpha)) * scale
        x_lo = min(-3.5 * scale, h_plot - 3.5 * scale)
        x_hi = max(3.5 * scale, h_plot + 3.5 * scale)
        xx = np.linspace(x_lo, x_hi, n_pts)
        y0 = stats.norm.pdf(xx, loc=0.0, scale=scale)
        y1 = stats.norm.pdf(xx, loc=h_plot, scale=scale)
    elif test == "oneSampleVarianceRatio":
        df = float(n1 - 1)
        rho = float(es)
        if alternative == "twoSided":
            c_lo = float(stats.chi2.ppf(alpha / 2.0, df)) / df
            c_hi = float(stats.chi2.isf(alpha / 2.0, df)) / df
        elif alternative == "greater":
            c_lo = 0.0
            c_hi = float(stats.chi2.isf(alpha, df)) / df
        else:
            c_lo = float(stats.chi2.ppf(alpha, df)) / df
            c_hi = float("inf")
        x_lo = max(1e-4, min(float(stats.chi2.ppf(0.001, df)) / df, rho * float(stats.chi2.ppf(0.001, df)) / df))
        x_hi = max(float(stats.chi2.isf(0.001, df)) / df, rho * float(stats.chi2.isf(0.001, df)) / df)
        xx = np.linspace(x_lo, x_hi, n_pts)
        y0 = stats.chi2.pdf(xx * df, df) * df
        y1 = stats.chi2.pdf(xx * df / rho, df) * (df / rho)
    elif test == "twoSamplesVarianceRatio":
        df1, df2 = float(n1 - 1), float(n2 - 1)
        rho = float(es)
        if alternative == "twoSided":
            c_lo = float(stats.f.ppf(alpha / 2.0, df1, df2))
            c_hi = float(stats.f.isf(alpha / 2.0, df1, df2))
        elif alternative == "greater":
            c_lo = 0.0
            c_hi = float(stats.f.isf(alpha, df1, df2))
        else:
            c_lo = float(stats.f.ppf(alpha, df1, df2))
            c_hi = float("inf")
        x_lo = max(1e-4, min(float(stats.f.ppf(0.002, df1, df2)), rho * float(stats.f.ppf(0.002, df1, df2))))
        x_hi = max(float(stats.f.isf(0.002, df1, df2)), rho * float(stats.f.isf(0.002, df1, df2)))
        xx = np.linspace(x_lo, x_hi, n_pts)
        y0 = stats.f.pdf(xx, df1, df2)
        y1 = stats.f.pdf(xx / rho, df1, df2) / rho
    else:
        # Poisson fallback normal approx
        lam0 = p0 if p0 > 0 else 1.0
        scale = math.sqrt(lam0 / max(float(n1), 1.0))
        if alternative == "twoSided":
            c_hi = lam0 + float(stats.norm.isf(alpha / 2.0)) * scale
            c_lo = lam0 - float(stats.norm.isf(alpha / 2.0)) * scale
        elif alternative == "greater":
            c_hi = lam0 + float(stats.norm.isf(alpha)) * scale
            c_lo = float("-inf")
        else:
            c_hi = float("inf")
            c_lo = lam0 + float(stats.norm.ppf(alpha)) * scale
        x_lo = min(lam0 - 3.5 * scale, es - 3.5 * scale)
        x_hi = max(lam0 + 3.5 * scale, es + 3.5 * scale)
        xx = np.linspace(x_lo, x_hi, n_pts)
        y0 = stats.norm.pdf(xx, loc=lam0, scale=scale)
        y1 = stats.norm.pdf(xx, loc=es, scale=math.sqrt(max(es, 1e-6) / max(float(n1), 1.0)))

    x0, d0 = filter_finite_xy(xx, y0)
    x1, d1 = filter_finite_xy(xx, y1)
    y_max = max(max(d0, default=1.0), max(d1, default=1.0)) * 1.12
    x_min = float(min(xx))
    x_max = float(max(xx))
    crit_lo = max(x_min, c_lo) if math.isfinite(c_lo) else x_min
    crit_hi = min(x_max, c_hi) if math.isfinite(c_hi) else x_max

    crit_lines: list[float] = []
    if math.isfinite(c_lo) and x_min <= c_lo <= x_max:
        crit_lines.append(float(c_lo))
    if math.isfinite(c_hi) and x_min <= c_hi <= x_max:
        crit_lines.append(float(c_hi))

    return {
        "x0": x0,
        "y0": d0,
        "x1": x1,
        "y1": d1,
        "x_min": x_min,
        "x_max": x_max,
        "y_max": float(max(y_max, 1e-9)),
        "rect_lo": float(crit_lo),
        "rect_hi": float(crit_hi),
        "crit_lines": crit_lines,
    }


# ---------------------------------------------------------------------------
# Theme-free Vega-Lite v6 Plot Builders
# ---------------------------------------------------------------------------


def _es_symbol(test: str) -> str:
    if test in _T_Z_TESTS:
        return "|δ|"
    if test in _PROP_TESTS:
        return "|h|"
    if test in _VAR_TESTS:
        return "ρ"
    return "λ"


def _build_power_contour_chart(
    grid: dict[str, Any],
    test: str,
    width: int,
    height: int,
) -> alt.LayerChart:
    es_sym = _es_symbol(test)
    x_title = "Sample size (group 1)" if test in _TWO_SAMPLE_TESTS else "Sample size (N)"
    y_title = f"Hypothetical effect size ({es_sym})" if test not in _VAR_TESTS else f"Hypothetical variance ratio ({es_sym})"

    df_rect = pl.DataFrame(
        {
            "x1": grid["x1"],
            "x2": grid["x2"],
            "y1": grid["y1"],
            "y2": grid["y2"],
            "power": grid["power"],
        }
    )

    x_scale = alt.Scale(type="log", domain=[grid["n_min"], grid["n_max"]], nice=False)
    y_scale = alt.Scale(domain=[grid["d_min"], grid["d_max"]], nice=False)

    heat = (
        alt.Chart(df_rect)
        .mark_rect(clip=True, opacity=0.8)
        .encode(
            x=alt.X("x1:Q", title=x_title, scale=x_scale),
            x2="x2:Q",
            y=alt.Y("y1:Q", title=y_title, scale=y_scale),
            y2="y2:Q",
            color=alt.Color(
                "power:Q",
                title="Power",
                scale=alt.Scale(scheme="viridis", domain=[0.0, 1.0]),
            ),
            tooltip=[
                alt.Tooltip("x1:Q", format=".0f", title=x_title),
                alt.Tooltip("y1:Q", format=".3f", title=y_title),
                alt.Tooltip("power:Q", format=".3f", title="Power"),
            ],
        )
    )

    dn = float(grid["design_n"])
    dd = float(grid["design_d"])
    df_vseg = pl.DataFrame([{"x": dn, "y1": float(grid["d_min"]), "y2": dd}])
    df_hseg = pl.DataFrame([{"x1": float(grid["n_min"]), "x2": dn, "y": dd}])
    df_pt = pl.DataFrame([{"x": dn, "y": dd}])

    vseg = (
        alt.Chart(df_vseg)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y1:Q", title=y_title, scale=y_scale),
            y2="y2:Q",
        )
    )
    hseg = (
        alt.Chart(df_hseg)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x1:Q", title=x_title, scale=x_scale),
            x2="x2:Q",
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
        )
    )
    pt = (
        alt.Chart(df_pt)
        .mark_point(filled=True, size=90, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".0f", title=x_title),
                alt.Tooltip("y:Q", format=".3f", title=y_title),
            ],
        )
    )

    return alt.layer(heat, vseg, hseg, pt).properties(width=width, height=height)


def _build_power_curve_es_chart(
    data: dict[str, Any],
    test: str,
    width: int,
    height: int,
) -> alt.LayerChart:
    es_sym = _es_symbol(test)
    x_title = f"Hypothetical effect size ({es_sym})" if test not in _VAR_TESTS else f"Hypothetical variance ratio ({es_sym})"
    x_scale = alt.Scale(domain=[data["d_min"], data["d_max"]], nice=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)

    bands = pl.DataFrame(
        {
            "x1": [data["d_min"]] * 10,
            "x2": [data["d_max"]] * 10,
            "y1": [i * 0.1 for i in range(10)],
            "y2": [(i + 1) * 0.1 for i in range(10)],
            "band": [(i + 0.5) * 0.1 for i in range(10)],
        }
    )
    bg = (
        alt.Chart(bands)
        .mark_rect(clip=True, opacity=0.22)
        .encode(
            x=alt.X("x1:Q", title=x_title, scale=x_scale),
            x2="x2:Q",
            y=alt.Y("y1:Q", title="Power", scale=y_scale),
            y2="y2:Q",
            color=alt.Color(
                "band:Q",
                scale=alt.Scale(scheme="viridis", domain=[0.0, 1.0]),
                legend=None,
            ),
        )
    )

    df_curve = pl.DataFrame({"x": data["x"], "y": data["y"]})
    curve = (
        alt.Chart(df_curve)
        .mark_line(strokeWidth=2.5, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title="Power", scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title=x_title),
                alt.Tooltip("y:Q", format=".3f", title="Power"),
            ],
        )
    )

    dd = float(data["design_d"])
    dp = float(data["design_power"])
    vseg = (
        alt.Chart(pl.DataFrame([{"x": dd, "y1": 0.0, "y2": dp}]))
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y1:Q", title="Power", scale=y_scale),
            y2="y2:Q",
        )
    )
    hseg = (
        alt.Chart(pl.DataFrame([{"x1": float(data["d_min"]), "x2": dd, "y": dp}]))
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x1:Q", title=x_title, scale=x_scale),
            x2="x2:Q",
            y=alt.Y("y:Q", title="Power", scale=y_scale),
        )
    )
    pt = (
        alt.Chart(pl.DataFrame([{"x": dd, "y": dp}]))
        .mark_point(filled=True, size=80, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title="Power", scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title=x_title),
                alt.Tooltip("y:Q", format=".3f", title="Power"),
            ],
        )
    )
    return alt.layer(bg, curve, vseg, hseg, pt).properties(width=width, height=height)


def _build_power_curve_n_chart(
    data: dict[str, Any],
    test: str,
    log_x: bool,
    width: int,
    height: int,
) -> alt.LayerChart:
    x_title = "Sample size (group 1)" if test in _TWO_SAMPLE_TESTS else "Sample size (N)"
    x_scale = alt.Scale(
        type="log" if log_x else "linear",
        domain=[data["n_min"], data["n_max"]],
        nice=False,
    )
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)

    bands = pl.DataFrame(
        {
            "x1": [data["n_min"]] * 10,
            "x2": [data["n_max"]] * 10,
            "y1": [i * 0.1 for i in range(10)],
            "y2": [(i + 1) * 0.1 for i in range(10)],
            "band": [(i + 0.5) * 0.1 for i in range(10)],
        }
    )
    bg = (
        alt.Chart(bands)
        .mark_rect(clip=True, opacity=0.22)
        .encode(
            x=alt.X("x1:Q", title=x_title, scale=x_scale),
            x2="x2:Q",
            y=alt.Y("y1:Q", title="Power", scale=y_scale),
            y2="y2:Q",
            color=alt.Color(
                "band:Q",
                scale=alt.Scale(scheme="viridis", domain=[0.0, 1.0]),
                legend=None,
            ),
        )
    )

    df_curve = pl.DataFrame({"x": data["x"], "y": data["y"]})
    curve = (
        alt.Chart(df_curve)
        .mark_line(strokeWidth=2.5, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title="Power", scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".0f", title=x_title),
                alt.Tooltip("y:Q", format=".3f", title="Power"),
            ],
        )
    )

    dn = float(data["design_n"])
    dp = float(data["design_power"])
    vseg = (
        alt.Chart(pl.DataFrame([{"x": dn, "y1": 0.0, "y2": dp}]))
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y1:Q", title="Power", scale=y_scale),
            y2="y2:Q",
        )
    )
    hseg = (
        alt.Chart(pl.DataFrame([{"x1": float(data["n_min"]), "x2": dn, "y": dp}]))
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x1:Q", title=x_title, scale=x_scale),
            x2="x2:Q",
            y=alt.Y("y:Q", title="Power", scale=y_scale),
        )
    )
    pt = (
        alt.Chart(pl.DataFrame([{"x": dn, "y": dp}]))
        .mark_point(filled=True, size=80, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title="Power", scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".0f", title=x_title),
                alt.Tooltip("y:Q", format=".3f", title="Power"),
            ],
        )
    )
    return alt.layer(bg, curve, vseg, hseg, pt).properties(width=width, height=height)


def _build_power_dist_chart(
    data: dict[str, Any],
    test: str,
    width: int,
    height: int,
) -> alt.LayerChart:
    es_sym = _es_symbol(test)
    x_title = f"Observed effect size ({es_sym})" if test not in _VAR_TESTS else f"Observed variance ratio ({es_sym})"
    x_scale = alt.Scale(domain=[data["x_min"], data["x_max"]], nice=False)
    y_scale = alt.Scale(domain=[0.0, data["y_max"]], nice=False)

    df_curves = pl.DataFrame(
        {
            "x": data["x0"] + data["x1"],
            "y": data["y0"] + data["y1"],
            "hypothesis": ["Null (H₀)"] * len(data["x0"]) + ["Alternative (H₁)"] * len(data["x1"]),
        }
    )

    color_enc = alt.Color(
        "hypothesis:N",
        title="Distribution",
        sort=["Null (H₀)", "Alternative (H₁)"],
        legend=alt.Legend(orient="top"),
    )

    area = (
        alt.Chart(df_curves)
        .mark_area(opacity=0.45, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title="Probability Density", scale=y_scale, stack=None),
            color=color_enc,
            tooltip=[
                alt.Tooltip("hypothesis:N", title="Distribution"),
                alt.Tooltip("x:Q", format=".3f", title=x_title),
                alt.Tooltip("y:Q", format=".4f", title="Density"),
            ],
        )
    )
    outline = (
        alt.Chart(df_curves)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title="Probability Density", scale=y_scale),
            color=color_enc,
        )
    )

    layers: list[alt.Chart] = [area, outline]
    if data["rect_hi"] > data["rect_lo"]:
        df_rect = pl.DataFrame(
            [{"x1": data["rect_lo"], "x2": data["rect_hi"], "y1": 0.0, "y2": data["y_max"]}]
        )
        layers.append(
            alt.Chart(df_rect)
            .mark_rect(opacity=0.16, clip=True)
            .encode(
                x=alt.X("x1:Q", title=x_title, scale=x_scale),
                x2="x2:Q",
                y=alt.Y("y1:Q", title="Probability Density", scale=y_scale),
                y2="y2:Q",
            )
        )
    if data["crit_lines"]:
        df_crit = pl.DataFrame({"x": data["crit_lines"]})
        layers.append(
            alt.Chart(df_crit)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, clip=True)
            .encode(x=alt.X("x:Q", title=x_title, scale=x_scale))
        )

    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=width, height=height)
    )


# ---------------------------------------------------------------------------
# Validation, Tables, Explanatory Text, and Synthetic Dataset Export
# ---------------------------------------------------------------------------


def _validate_power_options(opts: PowerOptions) -> str | None:
    if opts.power >= 1.0 or opts.power <= 0.0:
        return "Power must be strictly between 0 and 1."
    if opts.alpha <= 0.0 or opts.alpha >= 1.0:
        return "Alpha must be strictly between 0 and 1."
    if opts.sampleSize < 2:
        return "Sample size must be at least 2."
    if opts.sampleSizeRatio <= 0.0:
        return "Sample size ratio must be positive."

    if opts.test in _T_Z_TESTS and opts.calculation != "effectSize":
        if opts.effectSize == 0.0:
            return "Effect size can't be 0."
    elif opts.test in _PROP_TESTS:
        if not (0.0 < opts.baselineProportion < 1.0):
            return "Baseline proportion must be between 0 and 1."
        if opts.calculation != "effectSize":
            if not (0.0 < opts.comparisonProportion < 1.0):
                return "Comparison proportion must be between 0 and 1."
            if opts.alternative == "twoSided" and opts.comparisonProportion == opts.baselineProportion:
                return "The comparison proportion can't be equal to the baseline proportion with a 'Two-sided' alternative hypothesis."
            if opts.alternative == "less" and opts.comparisonProportion >= opts.baselineProportion:
                return "The comparison proportion has to be less than the baseline proportion with an alternative hypothesis of 'Less'."
            if opts.alternative == "greater" and opts.comparisonProportion <= opts.baselineProportion:
                return "The comparison proportion has to be greater than the baseline proportion with an alternative hypothesis of 'Greater'."
    elif opts.test in _VAR_TESTS:
        if opts.calculation != "effectSize":
            if opts.varianceRatio <= 0.0:
                return "The variance ratio must be positive."
            if opts.alternative == "twoSided" and opts.varianceRatio == 1.0:
                return "The variance ratio can't be 1 with a 'Two-sided' alternative hypothesis."
            if opts.alternative == "less" and opts.varianceRatio >= 1.0:
                return "The variance ratio has to be less than 1 with an alternative hypothesis of 'Less'."
            if opts.alternative == "greater" and opts.varianceRatio <= 1.0:
                return "The variance ratio has to be greater than 1 with an alternative hypothesis of 'Greater'."
    return None


def _alt_label(alternative: str) -> str:
    return {
        "twoSided": "Two-sided",
        "less": "Less (One-sided)",
        "greater": "Greater (One-sided)",
    }.get(alternative, alternative)


def _test_prose_name(test: str) -> str:
    return {
        "independentSamplesTTest": "an independent samples t-test",
        "pairedSamplesTTest": "a paired samples t-test",
        "oneSampleTTest": "a one sample t-test",
        "oneSampleZTest": "a one sample z-test",
        "oneSampleProportion": "a one sample proportions test",
        "twoSamplesProportion": "a two samples proportions test",
        "oneSampleVarianceRatio": "a one sample variance test",
        "twoSamplesVarianceRatio": "a two samples variance test",
        "oneSamplePoisson": "a one sample Poisson rate test",
        "twoSamplesPoisson": "a two samples Poisson rate test",
    }.get(test, test)


def _build_power_table(
    opts: PowerOptions,
    core: dict[str, Any],
) -> tuple[list[jasp.TableColumn], list[dict[str, Any]], list[jasp.Footnote]]:
    calc = opts.calculation
    test = opts.test
    is_two = test in _TWO_SAMPLE_TESTS

    if test in _PROP_TESTS:
        if is_two:
            defs = [
                ("n1", "N₁", "int"),
                ("n2", "N₂", "int"),
                ("comparisonProportion", "p₁", "number"),
                ("baselineProportion", "p₂", "number"),
                ("effectSize", "Cohen's |h|", "number"),
                ("power", "Power", "number"),
                ("alpha", "α", "number"),
            ]
            if calc == "sampleSize":
                order = [0, 1, 2, 3, 4, 5, 6]
                computed_count = 2
            elif calc == "effectSize":
                order = [2, 4, 0, 1, 3, 5, 6]
                computed_count = 2
            else:
                order = [5, 0, 1, 2, 3, 4, 6]
                computed_count = 1
        else:
            defs = [
                ("n", "N", "int"),
                ("comparisonProportion", "p₁", "number"),
                ("baselineProportion", "p₀", "number"),
                ("effectSize", "Cohen's |h|", "number"),
                ("power", "Power", "number"),
                ("alpha", "α", "number"),
            ]
            if calc == "sampleSize":
                order = [0, 1, 2, 3, 4, 5]
                computed_count = 1
            elif calc == "effectSize":
                order = [1, 3, 0, 2, 4, 5]
                computed_count = 2
            else:
                order = [4, 0, 1, 2, 3, 5]
                computed_count = 1

        row: dict[str, Any] = {
            "n": core["n1"],
            "n1": core["n1"],
            "n2": core["n2"],
            "comparisonProportion": core["es"],
            "baselineProportion": core["p0"],
            "effectSize": core["cohen_h"],
            "power": core["power"],
            "alpha": core["alpha"],
        }
    else:
        es_label = "Variance ratio (ρ)" if test in _VAR_TESTS else "Effect size"
        if is_two:
            defs = [
                ("n1", "N₁", "int"),
                ("n2", "N₂", "int"),
                ("effectSize", es_label, "number"),
                ("power", "Power", "number"),
                ("alpha", "α", "number"),
            ]
            if calc == "sampleSize":
                order = [0, 1, 2, 3, 4]
                computed_count = 2
            elif calc == "effectSize":
                order = [2, 0, 1, 3, 4]
                computed_count = 1
            else:
                order = [3, 0, 1, 2, 4]
                computed_count = 1
        else:
            defs = [
                ("n", "N", "int"),
                ("effectSize", es_label, "number"),
                ("power", "Power", "number"),
                ("alpha", "α", "number"),
            ]
            if calc == "sampleSize":
                order = [0, 1, 2, 3]
                computed_count = 1
            elif calc == "effectSize":
                order = [1, 0, 2, 3]
                computed_count = 1
            else:
                order = [2, 0, 1, 3]
                computed_count = 1

        row = {
            "n": core["n1"],
            "n1": core["n1"],
            "n2": core["n2"],
            "effectSize": core["es"],
            "power": core["power"],
            "alpha": core["alpha"],
        }

    cols: list[jasp.TableColumn] = []
    out_row: dict[str, Any] = {}
    for pos, idx in enumerate(order):
        key, label, ctype = defs[idx]
        overtitle = "User Defined" if pos >= computed_count else None
        cols.append(jasp.TableColumn(key=key, label=label, type=ctype, overtitle=overtitle))  # type: ignore[arg-type]
        out_row[key] = row[key]

    fns: list[str] = []
    if calc == "sampleSize":
        ap = core["actual_power"]
        ap_str = ">0.999" if (math.isfinite(ap) and round(ap, 3) >= 1.0) else f"{ap:.3f}"
        fns.append(
            f"Due to the rounding of the sample size, the actual power can deviate from the target power. "
            f"Actual power: {ap_str}"
        )

    return cols, [out_row], make_footnotes(fns)


def _build_power_es_table(
    test: str,
    es_info: dict[str, Any],
) -> tuple[str, list[jasp.TableColumn], list[dict[str, Any]]]:
    t = es_info["thresholds"]
    eff_dir = es_info["eff_dir"]
    t0, t1, t2 = (format_fixed(v, 3) for v in t)

    if test in _VAR_TESTS:
        title = "Power by variance ratio"
        es_col_title = "True variance ratio (ρ)"
        sym = "ρ"
        if eff_dir == "less":
            es_labels = [
                f"{t0} < {sym} < 1",
                f"{t1} < {sym} ≤ {t0}",
                f"{t2} < {sym} ≤ {t1}",
                f"{sym} ≤ {t2}",
            ]
        else:
            es_labels = [
                f"1 < {sym} ≤ {t0}",
                f"{t0} < {sym} ≤ {t1}",
                f"{t1} < {sym} ≤ {t2}",
                f"{sym} ≥ {t2}",
            ]
    else:
        title = "Power by Effect Size"
        es_col_title = "True effect size"
        sym = "|h|" if test in _PROP_TESTS else "|δ|"
        es_labels = [
            f"0 < {sym} ≤ {t0}",
            f"{t0} < {sym} ≤ {t1}",
            f"{t1} < {sym} ≤ {t2}",
            f"{sym} ≥ {t2}",
        ]

    pow_labels = ["≤50%", "50% – 80%", "80% – 95%", "≥95%"]
    desc_labels = [
        "Likely miss",
        "Good chance of missing",
        "Probably detect",
        "Almost surely detect",
    ]

    cols = [
        jasp.TableColumn(key="es", label=es_col_title, type="string"),
        jasp.TableColumn(key="power", label="Power to detect", type="string"),
        jasp.TableColumn(key="desc", label="Description", type="string"),
    ]
    rows = [
        {"es": es_labels[i], "power": pow_labels[i], "desc": desc_labels[i]}
        for i in range(4)
    ]
    return title, cols, rows


def _resolve_synthetic_title(raw_title: str, test: str) -> str:
    """Resolve a clean live-workspace dataset tab title (stripping any legacy file path/ext)."""
    cleaned = raw_title.strip()
    if cleaned:
        # Handle legacy `.jasp` files that stored a CSV path (e.g. `foo/power.csv`).
        cleaned = cleaned.replace("\\", "/").rsplit("/", 1)[-1]
        for ext in (".csv", ".txt", ".tsv"):
            if cleaned.lower().endswith(ext):
                cleaned = cleaned[: -len(ext)]
                break
        cleaned = cleaned.strip()
    if cleaned:
        return cleaned
    short_labels = {
        "independentSamplesTTest": "Independent Samples T-Test",
        "pairedSamplesTTest": "Paired Samples T-Test",
        "oneSampleTTest": "One-Sample T-Test",
        "oneSampleZTest": "One-Sample Z-Test",
        "oneSampleProportion": "One-Sample Proportion",
        "twoSamplesProportion": "Two-Sample Proportion",
        "oneSampleVarianceRatio": "One-Sample Variance",
        "twoSamplesVarianceRatio": "Two-Sample Variance",
        "oneSamplePoisson": "One-Sample Poisson",
        "twoSamplesPoisson": "Two-Sample Poisson",
    }
    return f"Synthetic Power ({short_labels.get(test, test)})"


def _emit_synthetic_dataset(
    opts: PowerOptions,
    core: dict[str, Any],
    report: jasp.Report,
) -> None:
    ds_title = _resolve_synthetic_title(opts.savePath, opts.test)
    rng = np.random.default_rng(opts.seed if opts.setSeed else None)
    n1 = int(core["n1"])
    n2 = int(core["n2"])
    es = float(core["es"])
    actual_power = float(core["actual_power"])
    alt = opts.alternative

    def _exact_sample(n: int, mean: float, sd: float) -> np.ndarray:
        z = rng.normal(0.0, 1.0, size=n)
        z = z - np.mean(z)
        std = float(np.std(z, ddof=1)) if n > 1 else 1.0
        if std > 0.0:
            z = z * (sd / std)
        return z + mean

    columns_data: dict[str, Any] = {}
    col_types: dict[str, Any] = {}
    col_levels: dict[str, list[str]] = {}
    col_descs: dict[str, str] = {}
    char_cols: list[jasp.TableColumn] = []
    char_row: dict[str, Any] = {}

    if opts.test == "independentSamplesTTest":
        sd1 = max(opts.firstGroupSd, 1e-6)
        sd2 = max(opts.secondGroupSd, 1e-6)
        df_t = max(n1 + n2 - 2, 1)
        s_pooled = math.sqrt(((n1 - 1) * sd1 * sd1 + (n2 - 1) * sd2 * sd2) / df_t)
        mean2 = opts.secondGroupMean
        sign = -1.0 if opts.effectDirectionSyntheticDataset == "less" else 1.0
        mean1 = mean2 + sign * abs(es) * s_pooled
        g1 = _exact_sample(n1, mean1, sd1)
        g2 = _exact_sample(n2, mean2, sd2)
        n_total = n1 + n2
        columns_data = {
            "id": np.arange(1, n_total + 1, dtype=np.int64),
            "dependent": np.concatenate([g1, g2]),
            "group": ["1"] * n1 + ["2"] * n2,
        }
        col_types = {"id": "nominal", "dependent": "scale", "group": "nominal"}
        col_levels = {"group": ["1", "2"]}
        col_descs = {
            "id": "Observation identifier",
            "dependent": "Simulated dependent variable",
            "group": "Group indicator (1 vs 2)",
        }
        char_cols = [
            jasp.TableColumn(key="n1", label="N₁", type="int"),
            jasp.TableColumn(key="n2", label="N₂", type="int"),
            jasp.TableColumn(key="mean1", label="x̄₁", type="number"),
            jasp.TableColumn(key="mean2", label="x̄₂", type="number"),
            jasp.TableColumn(key="s1", label="s₁", type="number"),
            jasp.TableColumn(key="s2", label="s₂", type="number"),
        ]
        char_row = {"n1": n1, "n2": n2, "mean1": mean1, "mean2": mean2, "s1": sd1, "s2": sd2}
    elif opts.test == "pairedSamplesTTest":
        sd_diff = max(opts.firstGroupSd, 1e-6)
        sign = -1.0 if opts.effectDirectionSyntheticDataset == "less" else 1.0
        mean1 = opts.firstGroupMean
        mean2 = mean1 - sign * abs(es) * sd_diff
        x1 = _exact_sample(n1, mean1, sd_diff)
        diff = _exact_sample(n1, sign * abs(es) * sd_diff, sd_diff)
        x2 = x1 - diff
        columns_data = {
            "id": np.arange(1, n1 + 1, dtype=np.int64),
            "measure1": x1,
            "measure2": x2,
        }
        col_types = {"id": "nominal", "measure1": "scale", "measure2": "scale"}
        col_descs = {
            "id": "Observation identifier",
            "measure1": "Simulated first paired measurement",
            "measure2": "Simulated second paired measurement",
        }
        char_cols = [
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="mean1", label="x̄₁", type="number"),
            jasp.TableColumn(key="mean2", label="x̄₂", type="number"),
            jasp.TableColumn(key="sd", label="s_diff", type="number"),
        ]
        char_row = {"n": n1, "mean1": mean1, "mean2": mean2, "sd": sd_diff}
    elif opts.test in ("oneSampleTTest", "oneSampleZTest"):
        sd_use = max(opts.populationSd if opts.test == "oneSampleZTest" else opts.firstGroupSd, 1e-6)
        sign = -1.0 if opts.effectDirectionSyntheticDataset == "less" else 1.0
        mean1 = opts.testValue + sign * abs(es) * sd_use
        x1 = _exact_sample(n1, mean1, sd_use)
        columns_data = {
            "id": np.arange(1, n1 + 1, dtype=np.int64),
            "dependent": x1,
        }
        col_types = {"id": "nominal", "dependent": "scale"}
        col_descs = {"id": "Observation identifier", "dependent": "Simulated dependent variable"}
        char_cols = [
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="mean", label="x̄", type="number"),
            jasp.TableColumn(key="sd", label="s", type="number"),
        ]
        char_row = {"n": n1, "mean": mean1, "sd": sd_use}
    elif opts.test == "oneSampleProportion":
        k_succ = int(round(es * n1))
        vals = [1] * k_succ + [0] * (n1 - k_succ)
        columns_data = {
            "id": np.arange(1, n1 + 1, dtype=np.int64),
            "outcome": np.asarray(vals, dtype=np.int64),
        }
        col_types = {"id": "nominal", "outcome": "nominal"}
        col_descs = {"id": "Observation identifier", "outcome": "Binary outcome (1 = success, 0 = failure)"}
        char_cols = [
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="p", label="p̂", type="number"),
        ]
        char_row = {"n": n1, "p": k_succ / max(n1, 1)}
    elif opts.test == "twoSamplesProportion":
        k1 = int(round(es * n1))
        k2 = int(round(core["p0"] * n2))
        n_total = n1 + n2
        outcomes = [1] * k1 + [0] * (n1 - k1) + [1] * k2 + [0] * (n2 - k2)
        columns_data = {
            "id": np.arange(1, n_total + 1, dtype=np.int64),
            "outcome": np.asarray(outcomes, dtype=np.int64),
            "group": ["1"] * n1 + ["2"] * n2,
        }
        col_types = {"id": "nominal", "outcome": "nominal", "group": "nominal"}
        col_levels = {"group": ["1", "2"]}
        col_descs = {
            "id": "Observation identifier",
            "outcome": "Binary outcome (1 = success, 0 = failure)",
            "group": "Group indicator (1 vs 2)",
        }
        char_cols = [
            jasp.TableColumn(key="n1", label="N₁", type="int"),
            jasp.TableColumn(key="n2", label="N₂", type="int"),
            jasp.TableColumn(key="p1", label="p̂₁", type="number"),
            jasp.TableColumn(key="p2", label="p̂₂", type="number"),
        ]
        char_row = {"n1": n1, "n2": n2, "p1": k1 / max(n1, 1), "p2": k2 / max(n2, 1)}
    else:
        sd2 = max(opts.secondGroupSd, 1e-6)
        sd1 = sd2 * math.sqrt(max(es, 1e-9))
        g1 = _exact_sample(n1, opts.firstGroupMean, sd1)
        if opts.test == "twoSamplesVarianceRatio":
            g2 = _exact_sample(n2, opts.secondGroupMean, sd2)
            n_total = n1 + n2
            columns_data = {
                "id": np.arange(1, n_total + 1, dtype=np.int64),
                "dependent": np.concatenate([g1, g2]),
                "group": ["1"] * n1 + ["2"] * n2,
            }
            col_types = {"id": "nominal", "dependent": "scale", "group": "nominal"}
            col_levels = {"group": ["1", "2"]}
            col_descs = {
                "id": "Observation identifier",
                "dependent": "Simulated dependent variable",
                "group": "Group indicator (1 vs 2)",
            }
            char_cols = [
                jasp.TableColumn(key="n1", label="N₁", type="int"),
                jasp.TableColumn(key="n2", label="N₂", type="int"),
                jasp.TableColumn(key="s1", label="s₁", type="number"),
                jasp.TableColumn(key="s2", label="s₂", type="number"),
            ]
            char_row = {"n1": n1, "n2": n2, "s1": sd1, "s2": sd2}
        else:
            columns_data = {
                "id": np.arange(1, n1 + 1, dtype=np.int64),
                "dependent": g1,
            }
            col_types = {"id": "nominal", "dependent": "scale"}
            col_descs = {"id": "Observation identifier", "dependent": "Simulated dependent variable"}
            char_cols = [
                jasp.TableColumn(key="n", label="N", type="int"),
                jasp.TableColumn(key="s", label="s", type="number"),
            ]
            char_row = {"n": n1, "s": sd1}

    df = pl.DataFrame(columns_data)
    seed_note = f", seed={opts.seed}" if opts.setSeed else ""
    report.output_dataset(
        "synthetic_dataset",
        title=ds_title,
        data=df,
        description=(
            f"Synthetic dataset for {_test_prose_name(opts.test)} "
            f"(N={df.height}, effect={_effect_to_plot_scalar(opts.test, es, core['p0']):.3g}, "
            f"power={actual_power:.3f}{seed_note})."
        ),
        column_types=col_types,
        levels=col_levels or None,
        column_descriptions=col_descs,
    )

    report.table(
        "synthetic_characteristics",
        title="Synthetic Dataset Characteristics",
        columns=char_cols,
        rows=[char_row],
        footnotes=make_footnotes(
            [f"Generated live workspace dataset '{ds_title}' ({df.height} rows)."]
        ),
    )
    report.table(
        "synthetic_posthoc_power",
        title="Post Hoc Power",
        columns=[
            jasp.TableColumn(key="es", label=f"Effect size ({_es_symbol(opts.test)})", type="number"),
            jasp.TableColumn(key="alt", label="Alternative hypothesis", type="string"),
            jasp.TableColumn(key="power", label="Power", type="number"),
            jasp.TableColumn(key="alpha", label="α", type="number"),
        ],
        rows=[
            {
                "es": _effect_to_plot_scalar(opts.test, es, core["p0"]),
                "alt": _alt_label(alt),
                "power": actual_power,
                "alpha": core["alpha"],
            }
        ],
    )


# ---------------------------------------------------------------------------
# Registered NEO Analysis Entry Point
# ---------------------------------------------------------------------------


@jasp.analysis("Power", options_model=PowerOptions)
def run_power(opts: PowerOptions) -> jasp.Report:
    report = jasp.Report()

    err = _validate_power_options(opts)
    if err is not None:
        report.callout("power_validation_error", err, level="error", title="Invalid Input")
        return report

    if opts.text:
        calc_phrase = {
            "sampleSize": (
                "You have chosen to calculate the minimum sample size needed to have an experiment "
                "sensitive enough to consistently detect the specified hypothetical effect size"
            ),
            "effectSize": (
                "You have chosen to calculate the minimum hypothetical effect size for which the "
                "chosen design will have the specified sensitivity"
            ),
            "power": (
                "You have chosen to calculate the sensitivity of the chosen design for detecting "
                "the specified effect size"
            ),
        }[opts.calculation]
        report.text(
            "intro",
            (
                f"The purpose of a *power analysis* is to evaluate the sensitivity of a design and test. "
                f"{calc_phrase} when using *{_test_prose_name(opts.test)}*."
            ),
            title="Introduction",
        )

    try:
        core = _compute_power_core(
            opts.test,
            opts.calculation,
            opts.alternative,
            opts.effectDirection,
            opts.alpha,
            opts.power,
            opts.sampleSize,
            opts.sampleSizeRatio,
            opts.effectSize,
            opts.baselineProportion,
            opts.comparisonProportion,
            opts.varianceRatio,
        )
    except Exception as exc:
        report.callout(
            "power_compute_error",
            f"Unable to compute the power results. Try to enter less extreme values for the input parameters. ({exc})",
            level="error",
            title="Computation Error",
        )
        return report

    cols, rows, footnotes = _build_power_table(opts, core)
    report.table(
        "powertab",
        title="A Priori Power Analysis",
        columns=cols,
        rows=rows,
        footnotes=footnotes,
    )

    eff_dir = opts.effectDirection
    if opts.alternative == "twoSided":
        if opts.test in _PROP_TESTS and math.isfinite(core["es"]):
            eff_dir = "less" if core["es"] < core["p0"] else "greater"
        elif opts.test in _VAR_TESTS and math.isfinite(core["es"]):
            eff_dir = "less" if core["es"] < 1.0 else "greater"

    if opts.text:
        n1, n2 = core["n1"], core["n2"]
        if opts.test in _TWO_SAMPLE_TESTS:
            n_text = (
                f"a sample size of {n1} in each group"
                if n1 == n2
                else f"group sample sizes of {n1} and {n2} respectively"
            )
        else:
            n_text = f"a sample size of {n1}"
        tail_text = "two-sided" if opts.alternative == "twoSided" else "one-sided"
        es_sym = _es_symbol(opts.test)
        es_disp = format_num(_effect_to_plot_scalar(opts.test, core["es"], core["p0"]), 3)
        pow_disp = format_num(core["power"], 3)
        alpha_disp = format_num(core["alpha"], 4)

        if opts.calculation == "sampleSize":
            summary_txt = (
                f"We would need {n_text} to reliably (with probability greater than or equal to {pow_disp}) "
                f"detect an effect size of {es_sym} ≥ {es_disp}, assuming a {tail_text} criterion for detection "
                f"that allows for a maximum Type I error rate of α = {alpha_disp}."
            )
        elif opts.calculation == "effectSize":
            summary_txt = (
                f"A design with {n_text} will reliably (with probability greater than or equal to {pow_disp}) "
                f"detect effect sizes of {es_sym} ≥ {es_disp}, assuming a {tail_text} criterion for detection "
                f"that allows for a maximum Type I error rate of α = {alpha_disp}."
            )
        else:
            summary_txt = (
                f"A design with {n_text} can detect effect sizes of {es_sym} ≥ {es_disp} with a probability of "
                f"at least {pow_disp}, assuming a {tail_text} criterion for detection that allows for a maximum "
                f"Type I error rate of α = {alpha_disp}."
            )
        report.text("tab_text", summary_txt)

        try:
            es_info = _compute_power_es_thresholds(
                opts.test,
                core["n1"],
                core["n2"],
                core["alpha"],
                opts.alternative,
                eff_dir,
                core["p0"],
                core["es"],
            )
            es_title, es_cols, es_rows = _build_power_es_table(opts.test, es_info)
            report.table("power_es_tab", title=es_title, columns=es_cols, rows=es_rows)
        except Exception:
            report.callout(
                "power_es_tab_error",
                "The specified design leads to unsolvable equations while computing the Power by Effect Size table.",
                level="warning",
                title="Power by Effect Size",
            )

    if opts.powerContour and math.isfinite(core["es"]):
        grid = _compute_power_contour_grid(
            opts.test,
            core["n1"],
            core["n2"],
            core["n_ratio"],
            core["es"],
            core["alpha"],
            opts.alternative,
            eff_dir,
            core["p0"],
        )
        if grid["power"]:
            chart = _build_power_contour_chart(grid, opts.test, opts.plotWidth, opts.plotHeight)
            report.plot("power_contour", "Power Contour", chart, width=opts.plotWidth, height=opts.plotHeight)
            if opts.text:
                report.text(
                    "contour_text",
                    (
                        "The power contour plot shows how the sensitivity of the test changes with the hypothetical "
                        "effect size and the sample sizes in the design. As we increase the sample sizes, smaller "
                        "effect sizes become reliably detectable. The point shows the specified design and effect size."
                    ),
                )

    if opts.powerByEffectSize and math.isfinite(core["es"]):
        curve_es = _compute_power_curve_es_data(
            opts.test,
            core["n1"],
            core["n2"],
            core["es"],
            core["actual_power"],
            core["alpha"],
            opts.alternative,
            eff_dir,
            core["p0"],
        )
        if curve_es["x"]:
            es_plot_title = (
                "Power Curve by Variance Ratio"
                if opts.test in _VAR_TESTS
                else "Power Curve by Effect Size"
            )
            chart = _build_power_curve_es_chart(curve_es, opts.test, opts.plotWidth, opts.plotHeight)
            report.plot("power_curve_es", es_plot_title, chart, width=opts.plotWidth, height=opts.plotHeight)
            if opts.text:
                report.text(
                    "curve_es_text",
                    (
                        "The power curve above shows how the sensitivity of the test and design is larger for larger "
                        "effect sizes. If we obtained the planned sample size, our test would detect the target effect "
                        f"size with probability {format_fixed(core['actual_power'], 3)}."
                    ),
                )

    if opts.powerBySampleSize and math.isfinite(core["es"]):
        curve_n = _compute_power_curve_n_data(
            opts.test,
            core["n1"],
            core["n_ratio"],
            core["es"],
            core["actual_power"],
            core["alpha"],
            opts.alternative,
            core["p0"],
            opts.logSampleSize,
        )
        if curve_n["x"]:
            chart = _build_power_curve_n_chart(curve_n, opts.test, opts.logSampleSize, opts.plotWidth, opts.plotHeight)
            report.plot("power_curve_n", "Power Curve by N", chart, width=opts.plotWidth, height=opts.plotHeight)
            if opts.text:
                report.text(
                    "curve_n_text",
                    (
                        "The power curve above shows how the sensitivity of the test and design is larger for larger "
                        "sample sizes. The dashed lines highlight the planned sample size and corresponding power."
                    ),
                )

    if opts.powerDemonstration and math.isfinite(core["es"]):
        dist_data = _compute_power_dist_data(
            opts.test,
            core["n1"],
            core["n2"],
            core["es"],
            core["alpha"],
            opts.alternative,
            core["p0"],
        )
        if dist_data["x0"] and dist_data["x1"]:
            chart = _build_power_dist_chart(dist_data, opts.test, opts.plotWidth, opts.plotHeight)
            report.plot("power_dist", "Power Demonstration", chart, width=opts.plotWidth, height=opts.plotHeight)
            if opts.text:
                report.text(
                    "dist_text",
                    (
                        "The figure above shows two sampling distributions: the sampling distribution of the estimated "
                        "effect size when H₀ is true (Null) and when H₁ is true (Alternative). The shaded region "
                        "marks the non-rejection region between the critical thresholds."
                    ),
                )

    if opts.saveDataset:
        _emit_synthetic_dataset(opts, core, report)

    return report
