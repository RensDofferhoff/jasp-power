"""Shared options, prior specification, formatting, observed-data analysis, and prior plots
for `BayesFactorDesign` and `BayesFactorSequentialDesign`."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import field_validator
from scipy import special, stats

import jasp

from ._bfpwr_engine import (
    log_bf01_z,
    log_binbf01,
    log_dirbf01_z,
    log_nmbf01_z,
    log_tbf01,
)
from ._common import (
    AlternativeQML,
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_pairs,
    coerce_str,
    filter_finite_xy,
    format_bf_value,
    format_num,
    make_footnotes,
    resolve_jasp_palette,
    vl_legend,
)

BFTestType = Literal[
    "independentSamplesTTest",
    "pairedSamplesTTest",
    "oneSampleTTest",
    "independentSamplesZTest",
    "pairedSamplesZTest",
    "oneSampleZTest",
    "oneSampleProportion",
    "generalZApproximation",
]
BFCalcTarget = Literal["sampleSize", "evidenceProbability"]
BFSampleSizeBasis = Literal["eachHypothesis", "bothHypotheses", "alternativeHypothesis", "nullHypothesis"]
ZTestScaleType = Literal["standardized", "raw"]
NullPriorType = Literal["point", "normal", "beta"]
AnalysisPriorType = Literal[
    "cauchy",
    "t",
    "normal",
    "point",
    "normalMomentMode",
    "normalMomentSpread",
    "beta",
]
DesignPriorType = Literal["point", "normal", "beta"]
ObservedInputMode = Literal["summaryStatistics", "columns"]
ObservedSummaryInputType = Literal["tAndN", "cohensD", "meansAndSDs", "meanDiffAndSD", "meanAndSD"]
TSearchRangeMode = Literal["adaptive", "custom"]


class BaseBayesFactorOptions(jasp.OptionsModel):
    """All shared QML options across `BayesFactorDesign` and `BayesFactorSequentialDesign`."""

    statisticalTest: BFTestType = "oneSampleTTest"
    explanatoryText: bool = True
    generateReport: bool = False
    generateReportLatexFormattedOutput: bool = False
    sampleSizeAllocationRatio: float = 1.0
    designSummary: bool = True
    evidenceProbabilities: bool = True
    designSpecification: bool = True
    combineH1H0Figures: bool = False
    generateRCode: bool = False
    curvePoints: int = 100

    # BayesFactorCalculationControls.qml
    calculationTarget: BFCalcTarget = "evidenceProbability"
    conclusiveEvidenceThresholdH1: float = 10.0
    conclusiveEvidenceThresholdH0: float = 10.0
    probabilityOfConclusiveEvidenceUnderH1: float = 0.8
    probabilityOfConclusiveEvidenceUnderH0: float = 0.8
    sampleSizeBasis: BFSampleSizeBasis = "eachHypothesis"
    zTestScale: ZTestScaleType = "standardized"
    knownStandardDeviation: float = 1.0
    unitInformationSd: float = 1.0

    # BayesFactorAnalysisPriorSection.qml
    nullPriorDistribution: NullPriorType = "point"
    nullValue: float = 0.0
    nullProportion: float = 0.5
    analysisPriorDistribution: AnalysisPriorType = "cauchy"
    analysisPriorDirection: AlternativeQML = "greater"
    analysisPriorLocation: float = 0.5
    analysisPriorMean: float = 0.0
    analysisPriorScale: float = 0.707
    analysisPriorSpread: float = 0.354
    analysisPriorMode: float = 0.5
    tPriorLocation: float = 0.0
    tPriorScale: float = 0.707
    tPriorDegreesOfFreedom: float = 1.0
    analysisPriorSuccesses: float = 1.0
    analysisPriorFailures: float = 1.0

    # BayesFactorDesignPriorSection.qml
    designNullPriorDistribution: DesignPriorType = "point"
    designNullPriorMean: float = 0.0
    designNullPriorStandardDeviation: float = 0.1
    binomialDesignNullPriorDistribution: DesignPriorType = "point"
    designNullProportion: float = 0.5
    designNullPriorSuccesses: float = 1.0
    designNullPriorFailures: float = 1.0
    designNullPriorLowerTruncation: float = 0.0
    designNullPriorUpperTruncation: float = 0.5

    designPriorDistribution: DesignPriorType = "point"
    designPriorMean: float = 0.5
    designPriorStandardDeviation: float = 0.1
    binomialDesignPriorDistribution: DesignPriorType = "point"
    designProportion: float = 0.6
    designPriorSuccesses: float = 1.0
    designPriorFailures: float = 1.0
    designPriorLowerTruncation: float = 0.0
    designPriorUpperTruncation: float = 1.0

    # BayesFactorPriorPlot.qml + BayesFactorPlotSettings.qml
    designPriorDistributionFigure: bool = True
    analysisPriorDistributionFigure: bool = True
    combineDesignAnalysisPriorFigures: bool = False
    legendPosition: str = "right"
    colorPalette: str = "colorblind"

    # BayesFactorTSearchRangeControls.qml
    tSearchRangeMode: TSearchRangeMode = "adaptive"
    tSearchRangeLower: float = -5.0
    tSearchRangeUpper: float = 5.0

    # BayesFactorAnalysisSection.qml (Observed Data)
    observedDataAnalysisInput: ObservedInputMode = "summaryStatistics"
    observedSuccesses: int = 0
    observedFailures: int = 0
    observedEffectSize: float = 0.0
    observedStandardError: float = 0.0
    observedT: float = 0.0
    observedCohensD: float = 0.0
    observedMean1: float = 0.0
    observedSd1: float = 1.0
    observedMean2: float = 0.0
    observedSd2: float = 1.0
    observedMean: float = 0.0
    observedMeanDifference: float = 0.0
    observedSd: float = 1.0
    observedSdDifference: float = 1.0
    observedSampleSize: int = 0
    observedSampleSizeGroup1: int = 0
    observedSampleSizeGroup2: int = 0
    observedInputType: ObservedSummaryInputType = "tAndN"
    observedVariable: str = ""
    observedVariablePairs: list[tuple[str, str]] = jasp.Vars(min_numeric_levels=2)
    observedDependentVariable: str = ""
    observedGroupingVariable: str = ""
    observedProportionVariable: str = ""
    observedSuccessValue: str = "1"

    plotWidth: int = 480
    plotHeight: int = 340

    @field_validator(
        "statisticalTest",
        "calculationTarget",
        "sampleSizeBasis",
        "zTestScale",
        "nullPriorDistribution",
        "analysisPriorDistribution",
        "analysisPriorDirection",
        "designNullPriorDistribution",
        "binomialDesignNullPriorDistribution",
        "designPriorDistribution",
        "binomialDesignPriorDistribution",
        "legendPosition",
        "colorPalette",
        "tSearchRangeMode",
        "observedDataAnalysisInput",
        "observedInputType",
        "observedVariable",
        "observedDependentVariable",
        "observedGroupingVariable",
        "observedProportionVariable",
        "observedSuccessValue",
        mode="before",
    )
    @classmethod
    def _v_bf_str(cls, v: Any) -> str:
        return coerce_str(v)

    @field_validator(
        "sampleSizeAllocationRatio",
        "conclusiveEvidenceThresholdH1",
        "conclusiveEvidenceThresholdH0",
        "probabilityOfConclusiveEvidenceUnderH1",
        "probabilityOfConclusiveEvidenceUnderH0",
        "knownStandardDeviation",
        "unitInformationSd",
        "nullValue",
        "nullProportion",
        "analysisPriorLocation",
        "analysisPriorMean",
        "analysisPriorScale",
        "analysisPriorSpread",
        "analysisPriorMode",
        "tPriorLocation",
        "tPriorScale",
        "tPriorDegreesOfFreedom",
        "analysisPriorSuccesses",
        "analysisPriorFailures",
        "designNullPriorMean",
        "designNullPriorStandardDeviation",
        "designNullProportion",
        "designNullPriorSuccesses",
        "designNullPriorFailures",
        "designNullPriorLowerTruncation",
        "designNullPriorUpperTruncation",
        "designPriorMean",
        "designPriorStandardDeviation",
        "designProportion",
        "designPriorSuccesses",
        "designPriorFailures",
        "designPriorLowerTruncation",
        "designPriorUpperTruncation",
        "tSearchRangeLower",
        "tSearchRangeUpper",
        "observedEffectSize",
        "observedStandardError",
        "observedT",
        "observedCohensD",
        "observedMean1",
        "observedSd1",
        "observedMean2",
        "observedSd2",
        "observedMean",
        "observedMeanDifference",
        "observedSd",
        "observedSdDifference",
        mode="before",
    )
    @classmethod
    def _v_bf_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator(
        "observedSuccesses",
        "observedFailures",
        "observedSampleSize",
        "observedSampleSizeGroup1",
        "observedSampleSizeGroup2",
        "curvePoints",
        "plotWidth",
        "plotHeight",
        mode="before",
    )
    @classmethod
    def _v_bf_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "explanatoryText",
        "generateReport",
        "generateReportLatexFormattedOutput",
        "designSummary",
        "evidenceProbabilities",
        "designSpecification",
        "combineH1H0Figures",
        "generateRCode",
        "designPriorDistributionFigure",
        "analysisPriorDistributionFigure",
        "combineDesignAnalysisPriorFigures",
        mode="before",
    )
    @classmethod
    def _v_bf_bool(cls, v: Any) -> bool:
        return coerce_bool(v)

    @field_validator("observedVariablePairs", mode="before")
    @classmethod
    def _v_bf_pairs(cls, v: Any) -> list[tuple[str, str]]:
        return coerce_pairs(v)


# ---------------------------------------------------------------------------
# Prior & Test Specification Resolver
# ---------------------------------------------------------------------------


def _fmt_sig4(x: float) -> str:
    return f"{float(x):.4g}"


def resolve_bf_spec(opts: BaseBayesFactorOptions) -> dict[str, Any]:
    """Normalize options into a clean, serializable statistical specification dict."""
    st = opts.statisticalTest
    is_t = st in ("independentSamplesTTest", "pairedSamplesTTest", "oneSampleTTest")
    is_z_named = st in ("independentSamplesZTest", "pairedSamplesZTest", "oneSampleZTest")
    is_gen_z = st == "generalZApproximation"
    is_z = is_z_named or is_gen_z
    is_bin = st == "oneSampleProportion"
    is_ind = st in ("independentSamplesTTest", "independentSamplesZTest")
    is_paired = st in ("pairedSamplesTTest", "pairedSamplesZTest")

    if opts.conclusiveEvidenceThresholdH1 <= 1.0 or opts.conclusiveEvidenceThresholdH0 <= 1.0:
        raise ValueError("Conclusive evidence thresholds must be greater than 1.")
    if not (0.0 < opts.probabilityOfConclusiveEvidenceUnderH1 < 1.0):
        raise ValueError("Target probability under H₁ must be strictly between 0 and 1.")
    if not (0.0 < opts.probabilityOfConclusiveEvidenceUnderH0 < 1.0):
        raise ValueError("Target probability under H₀ must be strictly between 0 and 1.")
    if opts.sampleSizeAllocationRatio <= 0.0:
        raise ValueError("Sample size allocation ratio must be positive.")

    k1 = 1.0 / float(opts.conclusiveEvidenceThresholdH1)  # BF01 <= k1 <=> BF10 >= thresholdH1
    k0 = float(opts.conclusiveEvidenceThresholdH0)        # BF01 >= k0

    # Unit information standard deviation for Z-tests
    ratio = float(opts.sampleSizeAllocationRatio)
    if is_gen_z:
        usd = float(opts.unitInformationSd)
    elif is_z_named:
        sd_base = 1.0 if opts.zTestScale == "standardized" else float(opts.knownStandardDeviation)
        usd = sd_base * math.sqrt(1.0 + 1.0 / ratio) if is_ind else sd_base
    else:
        usd = 1.0
    if usd <= 0.0:
        raise ValueError("Unit-information / known standard deviation must be positive.")

    # Analysis prior & alternative direction
    ap = opts.analysisPriorDistribution
    raw_dir = opts.analysisPriorDirection
    if is_t:
        t_type = "two.sample" if is_ind else ("paired" if is_paired else "one.sample")
        pdf = 1.0 if ap == "cauchy" else float(opts.tPriorDegreesOfFreedom)
        if opts.tPriorScale <= 0.0 or pdf <= 0.0:
            raise ValueError("Prior scale and degrees of freedom must be positive.")
        alt = raw_dir
        is_dir_z = False
        prior_kind = "t"
        pm = float(opts.tPriorLocation)
        psd = float(opts.tPriorScale)
        null_val = float(opts.nullValue)
    elif is_z:
        t_type = "z"
        pdf = 1.0
        null_val = float(opts.nullValue)
        if ap == "point":
            prior_kind = "point"
            alt = "twoSided"  # Point alternative ignores saved direction!
            is_dir_z = False
            pm = float(opts.analysisPriorLocation)
            psd = 0.0
            if abs(pm - null_val) < 1e-12:
                raise ValueError("Point analysis prior location must differ from the null value.")
        elif ap in ("normalMomentMode", "normalMomentSpread"):
            prior_kind = "moment"
            alt = raw_dir
            is_dir_z = False
            pm = null_val
            psd = (float(opts.analysisPriorMode) / math.sqrt(2.0)) if ap == "normalMomentMode" else float(opts.analysisPriorSpread)
            if psd <= 0.0:
                raise ValueError("Normal-moment prior spread/mode must be positive.")
        else:
            # Normal analysis prior (point null or directional normal null)
            alt = raw_dir
            is_dir_z = (opts.nullPriorDistribution == "normal" and alt in ("greater", "less"))
            prior_kind = "directional" if is_dir_z else "normal"
            pm = float(opts.analysisPriorMean)
            psd = float(opts.analysisPriorScale)
            if psd <= 0.0:
                raise ValueError("Normal analysis prior SD must be positive.")
    elif is_bin:
        t_type = "binomial"
        pdf = 1.0
        null_val = float(opts.nullProportion)
        if not (0.0 < null_val < 1.0):
            raise ValueError("Null proportion must be strictly between 0 and 1.")
        if opts.analysisPriorSuccesses <= 0.0 or opts.analysisPriorFailures <= 0.0:
            raise ValueError("Beta prior parameters must be positive.")
        is_dir_z = False
        alt = raw_dir if opts.nullPriorDistribution == "beta" else "twoSided"
        prior_kind = "beta_dir" if opts.nullPriorDistribution == "beta" else "beta_point"
        pm = float(opts.analysisPriorSuccesses)
        psd = float(opts.analysisPriorFailures)
    else:
        raise ValueError(f"Unsupported statisticalTest: {st}")

    # Design priors (under H1 and H0)
    if is_bin:
        dp_h1 = float(opts.designProportion) if opts.binomialDesignPriorDistribution == "point" else None
        dp_h0 = float(opts.designNullProportion) if opts.binomialDesignNullPriorDistribution == "point" else None
        if dp_h1 is not None and not (0.0 < dp_h1 < 1.0):
            raise ValueError("Design prior proportion under H₁ must be in (0, 1).")
        if dp_h0 is not None and not (0.0 < dp_h0 < 1.0):
            raise ValueError("Design prior proportion under H₀ must be in (0, 1).")
        dpm_h1, dpsd_h1 = float(opts.designProportion), 0.0
        dpm_h0, dpsd_h0 = float(opts.designNullProportion), 0.0
    else:
        dp_h1, dp_h0 = None, None
        dpm_h1 = float(opts.designPriorMean)
        dpsd_h1 = float(opts.designPriorStandardDeviation) if opts.designPriorDistribution == "normal" else 0.0
        dpm_h0 = float(opts.designNullPriorMean)
        dpsd_h0 = float(opts.designNullPriorStandardDeviation) if opts.designNullPriorDistribution == "normal" else 0.0
        if dpsd_h1 < 0.0 or dpsd_h0 < 0.0:
            raise ValueError("Design prior standard deviation must be non-negative.")

    return {
        "statisticalTest": st,
        "is_t": is_t,
        "is_z": is_z,
        "is_z_named": is_z_named,
        "is_gen_z": is_gen_z,
        "is_bin": is_bin,
        "is_ind": is_ind,
        "is_paired": is_paired,
        "t_type": t_type,
        "ratio": ratio,
        "usd": usd,
        "k1": k1,
        "k0": k0,
        "thresh_h1": float(opts.conclusiveEvidenceThresholdH1),
        "thresh_h0": float(opts.conclusiveEvidenceThresholdH0),
        "target_h1": float(opts.probabilityOfConclusiveEvidenceUnderH1),
        "target_h0": float(opts.probabilityOfConclusiveEvidenceUnderH0),
        "prior_kind": prior_kind,
        "is_dir_z": is_dir_z,
        "alternative": alt,
        "null_val": null_val,
        "pm": pm,
        "psd": psd,
        "pdf": pdf,
        "a": float(opts.analysisPriorSuccesses),
        "b": float(opts.analysisPriorFailures),
        "bin_null_type": "direction" if (is_bin and opts.nullPriorDistribution == "beta") else "point",
        "dpm_h1": dpm_h1,
        "dpsd_h1": dpsd_h1,
        "dpm_h0": dpm_h0,
        "dpsd_h0": dpsd_h0,
        "dp_h1": dp_h1,
        "dp_h0": dp_h0,
        "da_h1": float(opts.designPriorSuccesses),
        "db_h1": float(opts.designPriorFailures),
        "dl_h1": float(opts.designPriorLowerTruncation),
        "du_h1": float(opts.designPriorUpperTruncation),
        "da_h0": float(opts.designNullPriorSuccesses),
        "db_h0": float(opts.designNullPriorFailures),
        "dl_h0": float(opts.designNullPriorLowerTruncation),
        "du_h0": float(opts.designNullPriorUpperTruncation),
        "t_range_mode": opts.tSearchRangeMode,
        "t_lo": float(opts.tSearchRangeLower),
        "t_hi": float(opts.tSearchRangeUpper),
    }


# ---------------------------------------------------------------------------
# Design Specification String Formatting (Exact Classic Parity)
# ---------------------------------------------------------------------------


def _dir_sub(direction: str) -> str:
    if direction == "greater":
        return "₊"
    if direction == "less":
        return "₋"
    return ""


def format_prior_strings(opts: BaseBayesFactorOptions, spec: dict[str, Any]) -> dict[str, str]:
    """Return formatted strings for `Design Specification` table (H1/H0 design & analysis priors)."""
    alt = spec["alternative"]
    sub = _dir_sub(alt)
    null_val = spec["null_val"]

    # Analysis Prior (H1) & Null Prior (H0)
    if spec["is_t"]:
        if opts.analysisPriorDistribution == "cauchy":
            ap_h1 = f"Cauchy{sub}(location = {_fmt_sig4(spec['pm'])}, scale = {_fmt_sig4(spec['psd'])})"
        else:
            ap_h1 = f"t{sub}(location = {_fmt_sig4(spec['pm'])}, scale = {_fmt_sig4(spec['psd'])}, df = {_fmt_sig4(spec['pdf'])})"
        ap_h0 = f"Point(location = {_fmt_sig4(null_val)})"
    elif spec["is_z"]:
        pk = spec["prior_kind"]
        if pk == "point":
            ap_h1 = f"Point(location = {_fmt_sig4(spec['pm'])})"
            ap_h0 = f"Point(location = {_fmt_sig4(null_val)})"
        elif pk == "moment":
            spread = spec["psd"]
            mode_dist = spread * math.sqrt(2.0)
            if alt == "greater":
                ap_h1 = f"Normal-moment₊(spread = {_fmt_sig4(spread)}, mode = {_fmt_sig4(null_val + mode_dist)})"
            elif alt == "less":
                ap_h1 = f"Normal-moment₋(spread = {_fmt_sig4(spread)}, mode = {_fmt_sig4(null_val - mode_dist)})"
            else:
                ap_h1 = f"Normal-moment(spread = {_fmt_sig4(spread)}, modes = {_fmt_sig4(null_val - mode_dist)}, {_fmt_sig4(null_val + mode_dist)})"
            ap_h0 = f"Point(location = {_fmt_sig4(null_val)})"
        elif pk == "directional":
            ap_h1 = f"Normal{sub}(mean = {_fmt_sig4(spec['pm'])}, sd = {_fmt_sig4(spec['psd'])})"
            ineq = "≥" if alt == "less" else "≤"
            ap_h0 = f"Normal(mean = {_fmt_sig4(spec['pm'])}, sd = {_fmt_sig4(spec['psd'])}, θ {ineq} {_fmt_sig4(null_val)})"
        else:
            ap_h1 = f"Normal{sub}(mean = {_fmt_sig4(spec['pm'])}, sd = {_fmt_sig4(spec['psd'])})"
            ap_h0 = f"Point(location = {_fmt_sig4(null_val)})"
    else:
        # Binomial
        if spec["bin_null_type"] == "direction":
            ineq_h1 = "<" if alt == "less" else ">"
            ineq_h0 = "≥" if alt == "less" else "≤"
            ap_h1 = f"Beta(a = {_fmt_sig4(spec['a'])}, b = {_fmt_sig4(spec['b'])}, p {ineq_h1} {_fmt_sig4(null_val)})"
            ap_h0 = f"Beta(a = {_fmt_sig4(spec['a'])}, b = {_fmt_sig4(spec['b'])}, p {ineq_h0} {_fmt_sig4(null_val)})"
        else:
            ap_h1 = f"Beta(a = {_fmt_sig4(spec['a'])}, b = {_fmt_sig4(spec['b'])})"
            ap_h0 = f"Point(location = {_fmt_sig4(null_val)})"

    # Design Priors (H1 and H0)
    if spec["is_bin"]:
        if spec["dp_h1"] is not None:
            dp_h1 = f"Point(location = {_fmt_sig4(spec['dp_h1'])})"
        else:
            dp_h1 = f"Beta(a = {_fmt_sig4(spec['da_h1'])}, b = {_fmt_sig4(spec['db_h1'])}, lower = {_fmt_sig4(spec['dl_h1'])}, upper = {_fmt_sig4(spec['du_h1'])})"
        if spec["dp_h0"] is not None:
            dp_h0 = f"Point(location = {_fmt_sig4(spec['dp_h0'])})"
        else:
            dp_h0 = f"Beta(a = {_fmt_sig4(spec['da_h0'])}, b = {_fmt_sig4(spec['db_h0'])}, lower = {_fmt_sig4(spec['dl_h0'])}, upper = {_fmt_sig4(spec['du_h0'])})"
    else:
        if spec["dpsd_h1"] <= 0.0:
            dp_h1 = f"Point(location = {_fmt_sig4(spec['dpm_h1'])})"
        else:
            dp_h1 = f"Normal(mean = {_fmt_sig4(spec['dpm_h1'])}, sd = {_fmt_sig4(spec['dpsd_h1'])})"
        if spec["dpsd_h0"] <= 0.0:
            dp_h0 = f"Point(location = {_fmt_sig4(spec['dpm_h0'])})"
        else:
            dp_h0 = f"Normal(mean = {_fmt_sig4(spec['dpm_h0'])}, sd = {_fmt_sig4(spec['dpsd_h0'])})"

    return {
        "analysis_h1": ap_h1,
        "analysis_h0": ap_h0,
        "design_h1": dp_h1,
        "design_h0": dp_h0,
    }


def emit_priors_table(
    table_id: str,
    opts: BaseBayesFactorOptions,
    spec: dict[str, Any],
    report: jasp.Report,
) -> None:
    ps = format_prior_strings(opts, spec)
    report.table(
        table_id,
        title="Design Specification",
        columns=[
            jasp.TableColumn(key="hypothesis", label="Hypothesis", type="string"),
            jasp.TableColumn(key="designPrior", label="Design Prior", type="string"),
            jasp.TableColumn(key="analysisPrior", label="Analysis Prior", type="string"),
        ],
        rows=[
            {"hypothesis": "H₁", "designPrior": ps["design_h1"], "analysisPrior": ps["analysis_h1"]},
            {"hypothesis": "H₀", "designPrior": ps["design_h0"], "analysisPrior": ps["analysis_h0"]},
        ],
    )


# ---------------------------------------------------------------------------
# Prior Distribution VL6 Plot Builders
# ---------------------------------------------------------------------------


def _eval_continuous_prior_pdf(
    x: np.ndarray,
    kind: str,
    *,
    null_val: float,
    loc: float,
    scale: float,
    df: float = 1.0,
    direction: str = "twoSided",
    a: float = 1.0,
    b: float = 1.0,
    lower: float = 0.0,
    upper: float = 1.0,
) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    if kind == "t":
        y = stats.t.pdf(x, df=df, loc=loc, scale=scale)
        if direction == "greater":
            mass = max(float(stats.t.sf(null_val, df=df, loc=loc, scale=scale)), 1e-300)
            y = np.where(x >= null_val, y / mass, 0.0)
        elif direction == "less":
            mass = max(float(stats.t.cdf(null_val, df=df, loc=loc, scale=scale)), 1e-300)
            y = np.where(x <= null_val, y / mass, 0.0)
    elif kind == "normal":
        y = stats.norm.pdf(x, loc=loc, scale=scale)
        if direction == "greater":
            mass = max(float(stats.norm.sf(null_val, loc=loc, scale=scale)), 1e-300)
            y = np.where(x >= null_val, y / mass, 0.0)
        elif direction == "less":
            mass = max(float(stats.norm.cdf(null_val, loc=loc, scale=scale)), 1e-300)
            y = np.where(x <= null_val, y / mass, 0.0)
    elif kind == "moment":
        dx = x - null_val
        y = ((dx ** 2) / (scale ** 2)) * stats.norm.pdf(dx, loc=0.0, scale=scale)
        if direction == "greater":
            y = np.where(x >= null_val, 2.0 * y, 0.0)
        elif direction == "less":
            y = np.where(x <= null_val, 2.0 * y, 0.0)
    elif kind == "beta":
        xc = np.clip(x, 1e-6, 1.0 - 1e-6)
        raw = stats.beta.pdf(xc, a, b)
        mass = max(float(special.betainc(a, b, upper) - special.betainc(a, b, lower)), 1e-300)
        y = np.where((x >= lower) & (x <= upper), raw / mass, 0.0)
    return np.where(np.isfinite(y), y, 0.0)


def _prior_curve_specs(opts: BaseBayesFactorOptions, spec: dict[str, Any], which: str) -> list[dict[str, Any]]:
    """Return list of curve/point descriptors for `which in ('analysis', 'design', 'combined')`."""
    entries: list[dict[str, Any]] = []
    null_val = spec["null_val"]
    alt = spec["alternative"]

    if which in ("analysis", "combined"):
        lbl_h1 = "Analysis prior (H₁)" if which == "combined" else "H₁"
        lbl_h0 = "Analysis prior (H₀)" if which == "combined" else "H₀"
        if spec["is_t"]:
            entries.append({"label": lbl_h1, "kind": "t", "loc": spec["pm"], "scale": spec["psd"], "df": spec["pdf"], "dir": alt})
            entries.append({"label": lbl_h0, "kind": "point", "loc": null_val})
        elif spec["is_z"]:
            pk = spec["prior_kind"]
            if pk == "point":
                entries.append({"label": lbl_h1, "kind": "point", "loc": spec["pm"]})
                entries.append({"label": lbl_h0, "kind": "point", "loc": null_val})
            elif pk == "moment":
                entries.append({"label": lbl_h1, "kind": "moment", "loc": null_val, "scale": spec["psd"], "dir": alt})
                entries.append({"label": lbl_h0, "kind": "point", "loc": null_val})
            elif pk == "directional":
                entries.append({"label": lbl_h1, "kind": "normal", "loc": spec["pm"], "scale": spec["psd"], "dir": alt})
                opp = "greater" if alt == "less" else "less"
                entries.append({"label": lbl_h0, "kind": "normal", "loc": spec["pm"], "scale": spec["psd"], "dir": opp})
            else:
                entries.append({"label": lbl_h1, "kind": "normal", "loc": spec["pm"], "scale": spec["psd"], "dir": alt})
                entries.append({"label": lbl_h0, "kind": "point", "loc": null_val})
        else:
            if spec["bin_null_type"] == "direction":
                if alt == "less":
                    entries.append({"label": lbl_h1, "kind": "beta", "a": spec["a"], "b": spec["b"], "lower": 0.0, "upper": null_val})
                    entries.append({"label": lbl_h0, "kind": "beta", "a": spec["a"], "b": spec["b"], "lower": null_val, "upper": 1.0})
                else:
                    entries.append({"label": lbl_h1, "kind": "beta", "a": spec["a"], "b": spec["b"], "lower": null_val, "upper": 1.0})
                    entries.append({"label": lbl_h0, "kind": "beta", "a": spec["a"], "b": spec["b"], "lower": 0.0, "upper": null_val})
            else:
                entries.append({"label": lbl_h1, "kind": "beta", "a": spec["a"], "b": spec["b"], "lower": 0.0, "upper": 1.0})
                entries.append({"label": lbl_h0, "kind": "point", "loc": null_val})

    if which in ("design", "combined"):
        lbl_h1 = "Design prior (H₁)" if which == "combined" else "H₁"
        lbl_h0 = "Design prior (H₀)" if which == "combined" else "H₀"
        if spec["is_bin"]:
            if spec["dp_h1"] is not None:
                entries.append({"label": lbl_h1, "kind": "point", "loc": spec["dp_h1"]})
            else:
                entries.append({"label": lbl_h1, "kind": "beta", "a": spec["da_h1"], "b": spec["db_h1"], "lower": spec["dl_h1"], "upper": spec["du_h1"]})
            if spec["dp_h0"] is not None:
                entries.append({"label": lbl_h0, "kind": "point", "loc": spec["dp_h0"]})
            else:
                entries.append({"label": lbl_h0, "kind": "beta", "a": spec["da_h0"], "b": spec["db_h0"], "lower": spec["dl_h0"], "upper": spec["du_h0"]})
        else:
            if spec["dpsd_h1"] <= 0.0:
                entries.append({"label": lbl_h1, "kind": "point", "loc": spec["dpm_h1"]})
            else:
                entries.append({"label": lbl_h1, "kind": "normal", "loc": spec["dpm_h1"], "scale": spec["dpsd_h1"], "dir": "twoSided"})
            if spec["dpsd_h0"] <= 0.0:
                entries.append({"label": lbl_h0, "kind": "point", "loc": spec["dpm_h0"]})
            else:
                entries.append({"label": lbl_h0, "kind": "normal", "loc": spec["dpm_h0"], "scale": spec["dpsd_h0"], "dir": "twoSided"})

    return entries


def build_prior_chart(
    opts: BaseBayesFactorOptions,
    spec: dict[str, Any],
    which: str,
) -> alt.LayerChart:
    """Build theme-free Vega-Lite v6 prior distribution plot supporting curves & point spikes."""
    entries = _prior_curve_specs(opts, spec, which)
    null_val = spec["null_val"]
    x_label = "Proportion (p)" if spec["is_bin"] else ("Effect size (δ)" if spec["is_t"] else "Parameter (θ)")

    # Determine x-axis domain
    if spec["is_bin"]:
        x_lo, x_hi = 0.0, 1.0
    else:
        xs_ref: list[float] = []
        for e in entries:
            loc = float(e["loc"])
            if e["kind"] == "point":
                xs_ref.append(loc)
            else:
                sc = float(e.get("scale", 1.0))
                xs_ref.extend([loc - 3.0 * sc, loc + 3.0 * sc])
        x_lo = min(xs_ref) if xs_ref else -2.0
        x_hi = max(xs_ref) if xs_ref else 2.0
        if abs(x_hi - x_lo) < 1e-6:
            x_lo -= 0.5
            x_hi += 0.5
        else:
            pad = (x_hi - x_lo) * 0.08
            x_lo -= pad
            x_hi += pad
        # Leave room for rightInside legend if a point prior sits near the right edge
        if opts.legendPosition == "rightInside":
            point_locs = [float(e["loc"]) for e in entries if e["kind"] == "point"]
            if point_locs and (max(point_locs) - x_lo) / max(x_hi - x_lo, 1e-9) > 0.6:
                span = max(point_locs) - x_lo
                x_hi = x_lo + span / 0.55

    xx = np.linspace(x_lo, x_hi, 250)
    curve_rows: list[dict[str, Any]] = []
    spike_rows: list[dict[str, Any]] = []
    y_max = 0.0

    for e in entries:
        if e["kind"] == "point":
            spike_rows.append({"x": float(e["loc"]), "label": e["label"]})
        else:
            yy = _eval_continuous_prior_pdf(
                xx,
                e["kind"],
                null_val=null_val,
                loc=float(e.get("loc", 0.0)),
                scale=float(e.get("scale", 1.0)),
                df=float(e.get("df", 1.0)),
                direction=str(e.get("dir", "twoSided")),
                a=float(e.get("a", 1.0)),
                b=float(e.get("b", 1.0)),
                lower=float(e.get("lower", 0.0)),
                upper=float(e.get("upper", 1.0)),
            )
            xc, yc = filter_finite_xy(xx, yy)
            if yc:
                y_max = max(y_max, max(yc))
            for xv, yv in zip(xc, yc):
                curve_rows.append({"x": xv, "y": yv, "label": e["label"]})

    spike_h = y_max if y_max > 0.0 else 1.0
    y_top = spike_h * 1.12
    y_title = "Density" if curve_rows else "Probability"

    domain_labels = [e["label"] for e in entries]
    colors = resolve_jasp_palette(opts.colorPalette, len(domain_labels))
    legend = vl_legend(opts.legendPosition, title="Prior")
    color_enc = alt.Color(
        "label:N",
        title="Prior",
        scale=alt.Scale(domain=domain_labels, range=colors),
        legend=legend,
    )
    x_scale = alt.Scale(domain=[x_lo, x_hi], nice=False)
    y_scale = alt.Scale(domain=[0.0, y_top], nice=False)

    layers: list[alt.Chart] = []
    if curve_rows:
        df_c = pl.DataFrame(curve_rows)
        layers.append(
            alt.Chart(df_c)
            .mark_line(strokeWidth=2.2, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                color=color_enc,
                tooltip=[
                    alt.Tooltip("label:N", title="Prior"),
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title=y_title),
                ],
            )
        )
    if spike_rows:
        df_s = pl.DataFrame(
            [{"x": r["x"], "y0": 0.0, "y": spike_h, "label": r["label"]} for r in spike_rows]
        )
        layers.append(
            alt.Chart(df_s)
            .mark_rule(strokeWidth=2.4, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y0:Q", title=y_title, scale=y_scale),
                y2="y:Q",
                color=color_enc,
            )
        )
        layers.append(
            alt.Chart(df_s)
            .mark_point(filled=True, size=90, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                color=color_enc,
                tooltip=[
                    alt.Tooltip("label:N", title="Prior"),
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                ],
            )
        )

    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=opts.plotWidth, height=opts.plotHeight)
    )


def emit_prior_plots(
    prefix: str,
    opts: BaseBayesFactorOptions,
    spec: dict[str, Any],
    report: jasp.Report,
) -> None:
    if opts.combineDesignAnalysisPriorFigures and (
        opts.analysisPriorDistributionFigure or opts.designPriorDistributionFigure
    ):
        chart = build_prior_chart(opts, spec, "combined")
        report.plot(
            f"{prefix}_combined_priors_plot",
            "Analysis and Design Priors",
            chart,
            width=opts.plotWidth,
            height=opts.plotHeight,
        )
        return

    if opts.analysisPriorDistributionFigure:
        chart = build_prior_chart(opts, spec, "analysis")
        report.plot(
            f"{prefix}_analysis_prior_plot",
            "Analysis Prior",
            chart,
            width=opts.plotWidth,
            height=opts.plotHeight,
        )
    if opts.designPriorDistributionFigure:
        chart = build_prior_chart(opts, spec, "design")
        report.plot(
            f"{prefix}_design_prior_plot",
            "Design Prior",
            chart,
            width=opts.plotWidth,
            height=opts.plotHeight,
        )


# ---------------------------------------------------------------------------
# Observed Data Analysis (Summary Statistics OR D11-Safe Dataset Columns)
# ---------------------------------------------------------------------------


def _safe_exp_bf(log_val: float) -> float:
    if not math.isfinite(log_val):
        return float("inf") if log_val > 0 else 0.0
    if log_val > 700.0:
        return float("inf")
    if log_val < -700.0:
        return 0.0
    return math.exp(log_val)


def _classify_evidence(log_bf10: float, thresh_h1: float, thresh_h0: float) -> str:
    if log_bf10 >= math.log(thresh_h1):
        return "BF supports H₁"
    if -log_bf10 >= math.log(thresh_h0):
        return "BF supports H₀"
    return "Inconclusive"


def _compute_observed_from_summary(
    opts: BaseBayesFactorOptions,
    spec: dict[str, Any],
) -> dict[str, Any] | None:
    """Compute observed BF from summary-statistics fields; returns None if not entered."""
    st = opts.statisticalTest
    footnotes: list[str] = []

    if spec["is_bin"]:
        succ = int(opts.observedSuccesses)
        fail = int(opts.observedFailures)
        n = succ + fail
        if n <= 0:
            return None
        log_bf01 = log_binbf01(
            succ,
            n,
            p0=spec["null_val"],
            a=spec["a"],
            b=spec["b"],
            null_type=spec["bin_null_type"],
            alternative=spec["alternative"],
        )
        return {
            "stat_label": "Successes",
            "stat_type": "int",
            "statistic": succ,
            "n1": n,
            "n2": None,
            "log_bf01": log_bf01,
            "summary_rows": None,
            "footnotes": footnotes,
        }

    if spec["is_gen_z"]:
        se = float(opts.observedStandardError)
        if se <= 0.0:
            return None
        est = float(opts.observedEffectSize)
        log_bf01 = _eval_z_log_bf01(est, se, spec)
        z_stat = (est - spec["null_val"]) / se
        return {
            "stat_label": "z",
            "stat_type": "number",
            "statistic": z_stat,
            "n1": None,
            "n2": None,
            "log_bf01": log_bf01,
            "summary_rows": None,
            "footnotes": footnotes,
        }

    if spec["is_t"]:
        inp = opts.observedInputType
        if spec["is_ind"]:
            n1, n2 = int(opts.observedSampleSizeGroup1), int(opts.observedSampleSizeGroup2)
            if n1 < 2 or n2 < 2:
                return None
            eff_n = (n1 * n2) / (n1 + n2)
            if inp == "cohensD":
                t_val = (float(opts.observedCohensD) - spec["null_val"]) * math.sqrt(eff_n)
            elif inp == "meansAndSDs":
                s1, s2 = float(opts.observedSd1), float(opts.observedSd2)
                if s1 <= 0.0 or s2 <= 0.0:
                    return None
                s_pool = math.sqrt(((n1 - 1) * s1 * s1 + (n2 - 1) * s2 * s2) / (n1 + n2 - 2))
                d_obs = (float(opts.observedMean1) - float(opts.observedMean2)) / s_pool
                t_val = (d_obs - spec["null_val"]) * math.sqrt(eff_n)
            else:
                t_val = float(opts.observedT)
            log_bf01 = log_tbf01(
                t_val,
                n1,
                n2,
                null=spec["null_val"],
                plocation=spec["pm"],
                pscale=spec["psd"],
                pdf=spec["pdf"],
                alternative=spec["alternative"],
            )
            return {
                "stat_label": "t",
                "stat_type": "number",
                "statistic": t_val,
                "n1": n1,
                "n2": n2,
                "log_bf01": log_bf01,
                "summary_rows": None,
                "footnotes": footnotes,
            }
        else:
            n = int(opts.observedSampleSize)
            if n < 2:
                return None
            if inp == "cohensD":
                t_val = (float(opts.observedCohensD) - spec["null_val"]) * math.sqrt(n)
            elif inp == "meanDiffAndSD" and spec["is_paired"]:
                if opts.observedSdDifference <= 0.0:
                    return None
                d_obs = float(opts.observedMeanDifference) / float(opts.observedSdDifference)
                t_val = (d_obs - spec["null_val"]) * math.sqrt(n)
            elif inp == "meanAndSD" and not spec["is_paired"]:
                if opts.observedSd <= 0.0:
                    return None
                d_obs = float(opts.observedMean) / float(opts.observedSd)
                t_val = (d_obs - spec["null_val"]) * math.sqrt(n)
            else:
                t_val = float(opts.observedT)
            log_bf01 = log_tbf01(
                t_val,
                n,
                None,
                null=spec["null_val"],
                plocation=spec["pm"],
                pscale=spec["psd"],
                pdf=spec["pdf"],
                alternative=spec["alternative"],
            )
            return {
                "stat_label": "t",
                "stat_type": "number",
                "statistic": t_val,
                "n1": n,
                "n2": None,
                "log_bf01": log_bf01,
                "summary_rows": None,
                "footnotes": footnotes,
            }

    # Named Z-tests (independentSamplesZTest, pairedSamplesZTest, oneSampleZTest)
    inp = opts.observedInputType
    is_std = opts.zTestScale == "standardized"
    if spec["is_ind"]:
        n1, n2 = int(opts.observedSampleSizeGroup1), int(opts.observedSampleSizeGroup2)
        if n1 < 1 or n2 < 1:
            return None
        if is_std:
            se = math.sqrt(1.0 / n1 + 1.0 / n2)
            if inp == "meansAndSDs":
                if n1 < 2 or n2 < 2 or opts.observedSd1 <= 0.0 or opts.observedSd2 <= 0.0:
                    return None
                s_pool = math.sqrt(
                    ((n1 - 1) * opts.observedSd1 ** 2 + (n2 - 1) * opts.observedSd2 ** 2) / (n1 + n2 - 2)
                )
                est = (float(opts.observedMean1) - float(opts.observedMean2)) / s_pool
                footnotes.append(
                    f"Standardized scale: the observed pooled standard deviation (SD = {_fmt_sig4(s_pool)}) is used."
                )
            elif inp == "cohensD":
                est = float(opts.observedCohensD)
            else:
                est = spec["null_val"] + float(opts.observedT) * se
        else:
            se = float(opts.knownStandardDeviation) * math.sqrt(1.0 / n1 + 1.0 / n2)
            est = float(opts.observedMean1) - float(opts.observedMean2)
        log_bf01 = _eval_z_log_bf01(est, se, spec)
        z_stat = (est - spec["null_val"]) / se
        return {
            "stat_label": "z",
            "stat_type": "number",
            "statistic": z_stat,
            "n1": n1,
            "n2": n2,
            "log_bf01": log_bf01,
            "summary_rows": None,
            "footnotes": footnotes,
        }
    else:
        n = int(opts.observedSampleSize)
        if n < 1:
            return None
        if is_std:
            se = 1.0 / math.sqrt(n)
            if inp == "cohensD":
                est = float(opts.observedCohensD)
            elif inp == "meanDiffAndSD" and spec["is_paired"]:
                if opts.observedSdDifference <= 0.0:
                    return None
                est = float(opts.observedMeanDifference) / float(opts.observedSdDifference)
                footnotes.append(
                    f"Standardized scale: the observed standard deviation (SD = {_fmt_sig4(opts.observedSdDifference)}) is used."
                )
            elif inp == "meanAndSD" and not spec["is_paired"]:
                if opts.observedSd <= 0.0:
                    return None
                est = float(opts.observedMean) / float(opts.observedSd)
                footnotes.append(
                    f"Standardized scale: the observed standard deviation (SD = {_fmt_sig4(opts.observedSd)}) is used."
                )
            else:
                est = spec["null_val"] + float(opts.observedT) * se
        else:
            se = float(opts.knownStandardDeviation) / math.sqrt(n)
            est = float(opts.observedMeanDifference) if spec["is_paired"] else float(opts.observedMean)
        log_bf01 = _eval_z_log_bf01(est, se, spec)
        z_stat = (est - spec["null_val"]) / se
        return {
            "stat_label": "z",
            "stat_type": "number",
            "statistic": z_stat,
            "n1": n,
            "n2": None,
            "log_bf01": log_bf01,
            "summary_rows": None,
            "footnotes": footnotes,
        }


def _eval_z_log_bf01(est: float, se: float, spec: dict[str, Any]) -> float:
    pk = spec["prior_kind"]
    if pk == "directional":
        return log_dirbf01_z(est, se, null=spec["null_val"], pm=spec["pm"], psd=spec["psd"], alternative=spec["alternative"])
    if pk == "moment":
        return log_nmbf01_z(est, se, null=spec["null_val"], psd=spec["psd"], alternative=spec["alternative"])
    return log_bf01_z(
        est,
        se,
        null=spec["null_val"],
        pm=spec["pm"],
        psd=0.0 if pk == "point" else spec["psd"],
        alternative=spec["alternative"],
    )


def _compute_observed_from_columns(
    data: jasp.Dataset | None,
    opts: BaseBayesFactorOptions,
    spec: dict[str, Any],
) -> dict[str, Any] | None:
    """Compute observed BF directly from D11-encoded dataset columns."""
    if data is None:
        return None
    footnotes: list[str] = []

    if spec["is_bin"]:
        col = opts.observedProportionVariable.strip()
        if not col or col not in data.columns:
            return None
        df = data.select([col]).to_polars().drop_nulls()
        n = int(df.height)
        if n <= 0:
            return None
        s = df[col].cast(pl.String)
        target_val = opts.observedSuccessValue.strip()
        succ = int((s == target_val).sum())
        log_bf01 = log_binbf01(
            succ,
            n,
            p0=spec["null_val"],
            a=spec["a"],
            b=spec["b"],
            null_type=spec["bin_null_type"],
            alternative=spec["alternative"],
        )
        disp = data.display_name(col)
        return {
            "stat_label": "Successes",
            "stat_type": "int",
            "statistic": succ,
            "n1": n,
            "n2": None,
            "log_bf01": log_bf01,
            "summary_rows": [{"variable": disp, "n": n, "mean": succ / n, "sd": None, "estimate": succ / n}],
            "footnotes": footnotes,
        }

    if spec["is_ind"]:
        dv = opts.observedDependentVariable.strip()
        gv = opts.observedGroupingVariable.strip()
        if not dv or not gv or dv not in data.columns or gv not in data.columns:
            return None
        df = data.select([dv, gv]).to_polars().drop_nulls()
        levels = jasp.factor_levels(df[gv])
        if len(levels) < 2:
            return None
        g1_lbl, g2_lbl = levels[0], levels[1]
        y1 = df.filter(pl.col(gv).cast(pl.String) == str(g1_lbl))[dv].cast(pl.Float64).to_numpy()
        y2 = df.filter(pl.col(gv).cast(pl.String) == str(g2_lbl))[dv].cast(pl.Float64).to_numpy()
        y1 = y1[np.isfinite(y1)]
        y2 = y2[np.isfinite(y2)]
        n1, n2 = int(len(y1)), int(len(y2))
        if n1 < 2 or n2 < 2:
            return None
        m1, m2 = float(np.mean(y1)), float(np.mean(y2))
        s1, s2 = float(np.std(y1, ddof=1)), float(np.std(y2, ddof=1))
        s_pool = math.sqrt(((n1 - 1) * s1 * s1 + (n2 - 1) * s2 * s2) / (n1 + n2 - 2))
        if s_pool <= 0.0:
            return None
        eff_n = (n1 * n2) / (n1 + n2)
        d_obs = (m1 - m2) / s_pool
        dv_name = data.display_name(dv)
        if spec["is_t"]:
            t_val = (d_obs - spec["null_val"]) * math.sqrt(eff_n)
            log_bf01 = log_tbf01(
                t_val, n1, n2, null=spec["null_val"], plocation=spec["pm"], pscale=spec["psd"], pdf=spec["pdf"], alternative=spec["alternative"]
            )
            stat_lbl, stat_val, est_disp = "t", t_val, d_obs
        else:
            if opts.zTestScale == "standardized":
                est_disp = d_obs
                se = math.sqrt(1.0 / n1 + 1.0 / n2)
                footnotes.append(f"Standardized scale: the observed pooled standard deviation (SD = {_fmt_sig4(s_pool)}) is used.")
            else:
                est_disp = m1 - m2
                se = float(opts.knownStandardDeviation) * math.sqrt(1.0 / n1 + 1.0 / n2)
            log_bf01 = _eval_z_log_bf01(est_disp, se, spec)
            stat_lbl, stat_val = "z", (est_disp - spec["null_val"]) / se

        return {
            "stat_label": stat_lbl,
            "stat_type": "number",
            "statistic": stat_val,
            "n1": n1,
            "n2": n2,
            "log_bf01": log_bf01,
            "summary_rows": [
                {"variable": f"{dv_name} ({g1_lbl})", "n": n1, "mean": m1, "sd": s1, "estimate": est_disp},
                {"variable": f"{dv_name} ({g2_lbl})", "n": n2, "mean": m2, "sd": s2, "estimate": None},
            ],
            "footnotes": footnotes,
        }

    if spec["is_paired"]:
        if not opts.observedVariablePairs:
            return None
        c1, c2 = opts.observedVariablePairs[0]
        if c1 not in data.columns or c2 not in data.columns:
            return None
        df = data.select([c1, c2]).to_polars().drop_nulls()
        x1 = df[c1].cast(pl.Float64).to_numpy()
        x2 = df[c2].cast(pl.Float64).to_numpy()
        diff = x1 - x2
        diff = diff[np.isfinite(diff)]
        n = int(len(diff))
        if n < 2:
            return None
        md = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        if sd <= 0.0:
            return None
        d_obs = md / sd
        pair_lbl = f"{data.display_name(c1)} - {data.display_name(c2)}"
        if spec["is_t"]:
            t_val = (d_obs - spec["null_val"]) * math.sqrt(n)
            log_bf01 = log_tbf01(
                t_val, n, None, null=spec["null_val"], plocation=spec["pm"], pscale=spec["psd"], pdf=spec["pdf"], alternative=spec["alternative"]
            )
            stat_lbl, stat_val, est_disp = "t", t_val, d_obs
        else:
            if opts.zTestScale == "standardized":
                est_disp = d_obs
                se = 1.0 / math.sqrt(n)
                footnotes.append(f"Standardized scale: the observed standard deviation (SD = {_fmt_sig4(sd)}) is used.")
            else:
                est_disp = md
                se = float(opts.knownStandardDeviation) / math.sqrt(n)
            log_bf01 = _eval_z_log_bf01(est_disp, se, spec)
            stat_lbl, stat_val = "z", (est_disp - spec["null_val"]) / se
        return {
            "stat_label": stat_lbl,
            "stat_type": "number",
            "statistic": stat_val,
            "n1": n,
            "n2": None,
            "log_bf01": log_bf01,
            "summary_rows": [{"variable": pair_lbl, "n": n, "mean": md, "sd": sd, "estimate": est_disp}],
            "footnotes": footnotes,
        }

    # One-sample t or z
    col = opts.observedVariable.strip()
    if not col or col not in data.columns:
        return None
    df = data.select([col]).to_polars().drop_nulls()
    y = df[col].cast(pl.Float64).to_numpy()
    y = y[np.isfinite(y)]
    n = int(len(y))
    if n < 2:
        return None
    m = float(np.mean(y))
    sd = float(np.std(y, ddof=1))
    if sd <= 0.0:
        return None
    d_obs = m / sd
    disp = data.display_name(col)
    if spec["is_t"]:
        t_val = (d_obs - spec["null_val"]) * math.sqrt(n)
        log_bf01 = log_tbf01(
            t_val, n, None, null=spec["null_val"], plocation=spec["pm"], pscale=spec["psd"], pdf=spec["pdf"], alternative=spec["alternative"]
        )
        stat_lbl, stat_val, est_disp = "t", t_val, d_obs
    else:
        if opts.zTestScale == "standardized":
            est_disp = d_obs
            se = 1.0 / math.sqrt(n)
            footnotes.append(f"Standardized scale: the observed standard deviation (SD = {_fmt_sig4(sd)}) is used.")
        else:
            est_disp = m
            se = float(opts.knownStandardDeviation) / math.sqrt(n)
        log_bf01 = _eval_z_log_bf01(est_disp, se, spec)
        stat_lbl, stat_val = "z", (est_disp - spec["null_val"]) / se
    return {
        "stat_label": stat_lbl,
        "stat_type": "number",
        "statistic": stat_val,
        "n1": n,
        "n2": None,
        "log_bf01": log_bf01,
        "summary_rows": [{"variable": disp, "n": n, "mean": m, "sd": sd, "estimate": est_disp}],
        "footnotes": footnotes,
    }


def emit_observed_analysis(
    prefix: str,
    data: jasp.Dataset | None,
    opts: BaseBayesFactorOptions,
    spec: dict[str, Any],
    report: jasp.Report,
) -> None:
    """Compute and emit Observed Data Summary & Observed Bayes Factor tables when inputs are present."""
    if opts.observedDataAnalysisInput == "columns":
        obs = _compute_observed_from_columns(data, opts, spec)
    else:
        obs = _compute_observed_from_summary(opts, spec)
    if obs is None:
        return

    if obs["summary_rows"]:
        report.table(
            f"{prefix}_observed_summary",
            title="Observed Data Summary",
            columns=[
                jasp.TableColumn(key="variable", label="Variable", type="string"),
                jasp.TableColumn(key="n", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="estimate", label="Estimate", type="number"),
            ],
            rows=obs["summary_rows"],
        )

    log_bf01 = float(obs["log_bf01"])
    log_bf10 = -log_bf01
    bf10 = _safe_exp_bf(log_bf10)
    bf01 = _safe_exp_bf(log_bf01)
    evidence_lbl = _classify_evidence(log_bf10, spec["thresh_h1"], spec["thresh_h0"])

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="statistic", label=obs["stat_label"], type=obs["stat_type"]),
    ]
    row: dict[str, Any] = {"statistic": obs["statistic"]}
    if obs["n2"] is not None:
        cols.extend([
            jasp.TableColumn(key="n1", label="N₁", type="int"),
            jasp.TableColumn(key="n2", label="N₂", type="int"),
        ])
        row["n1"] = obs["n1"]
        row["n2"] = obs["n2"]
    elif obs["n1"] is not None:
        cols.append(jasp.TableColumn(key="n", label="N", type="int"))
        row["n"] = obs["n1"]

    cols.extend([
        jasp.TableColumn(key="bf10", label="BF₁₀", type="number"),
        jasp.TableColumn(key="bf01", label="BF₀₁", type="number"),
        jasp.TableColumn(key="logBf10", label="log(BF₁₀)", type="number"),
        jasp.TableColumn(key="evidence", label="Evidence", type="string"),
    ])
    row.update({"bf10": bf10, "bf01": bf01, "logBf10": log_bf10, "evidence": evidence_lbl})

    report.table(
        f"{prefix}_observed_result",
        title="Observed Data Analysis",
        columns=cols,
        rows=[row],
        footnotes=make_footnotes(obs["footnotes"]),
    )


def evidence_threshold_label(threshold: float, target: str) -> str:
    if target == "h1":
        return f"BF₁₀ ≥ {format_bf_value(threshold)}"
    return f"BF₀₁ ≥ {format_bf_value(threshold)}"
