"""Classical Group Sequential Design (`GroupSequentialDesign`) matching Classic JASP / `gsDesign`."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import field_validator
from scipy import stats

import jasp

from ._common import (
    CITATIONS,
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_str,
    format_fixed,
    format_num,
    make_footnotes,
    parse_number_csv,
    resolve_jasp_palette,
    vl_legend,
)
from ._gsdesign_engine import (
    gs_design,
    gs_surv,
    n_binomial,
    n_events,
    n_normal,
    n_survival,
)

DesignTypeQML = Literal[
    "oneSided",
    "twoSidedSymmetric",
    "twoSidedAsymmetricBinding",
    "twoSidedAsymmetricNonBinding",
]
SampleSizeModeQML = Literal["generic", "fixedDesign", "effectSize"]
EffectScaleQML = Literal[
    "canonicalDelta",
    "oneSamplePairedSmd",
    "independentSamplesSmd",
    "meanDifferenceOneSamplePaired",
    "meanDifferenceIndependentSamples",
    "twoSampleBinary",
    "survivalHazardRatio",
]
BinaryInputModeQML = Literal["baselineEffect", "eventRates"]
BinaryEffectScaleQML = Literal["riskDifference", "riskRatio", "oddsRatio"]
SurvivalInfoMethodQML = Literal["events", "nSurvival", "gsSurv"]
SurvivalEntryQML = Literal["unif", "expo"]
SurvivalGsSurvMethodQML = Literal["LachinFoulkes", "Schoenfeld", "Freedman", "BernsteinLagakos"]
TimingModeQML = Literal["even", "custom"]
BoundaryFamilyQML = Literal[
    "obrienFleming",
    "pocock",
    "wangTsiatis",
    "hwangShihDeCani",
    "kimDeMetsPower",
]


class GroupSequentialDesignOptions(jasp.OptionsModel):
    # Top-level GroupSequentialDesign.qml
    designType: DesignTypeQML = "twoSidedAsymmetricNonBinding"
    text: bool = True
    designSummary: bool = True
    sampleSizeSummary: bool = True
    stoppingBoundariesTable: bool = True
    crossingProbabilitiesTable: bool = False
    boundariesPlot: bool = True
    crossingProbabilitiesPlot: bool = False
    generateRCode: bool = False
    gridPoints: int = 18

    # GroupSequentialParameterControls.qml
    alpha: float = 0.025
    power: float = 0.9
    sampleSizeMode: SampleSizeModeQML = "generic"
    fixedSampleSize: float = 100.0
    effectScale: EffectScaleQML = "canonicalDelta"
    effectSize: float = 0.5
    naturalEffectSize: float = 0.5
    effectStandardDeviation: float = 1.0
    sampleSizeAllocationRatio: float = 1.0
    binaryInputMode: BinaryInputModeQML = "baselineEffect"
    binaryEventRateGroup1: float = 0.5
    binaryEventRateGroup2: float = 0.4
    binaryBaselineEventRate: float = 0.5
    binaryEffectScale: BinaryEffectScaleQML = "riskDifference"
    binaryAlternativeEffect: float = 0.1
    binaryNullRiskDifference: float = 0.0
    binaryNullRiskRatio: float = 1.0
    binaryNullOddsRatio: float = 1.0
    hazardRatio: float = 1.3
    nullHazardRatio: float = 1.0
    survivalInformationMethod: SurvivalInfoMethodQML = "events"
    survivalControlHazard: float = 0.1155
    survivalDropoutHazard: float = 0.0
    survivalAccrualDuration: float = 12.0
    survivalMinimumFollowup: float = 12.0
    survivalEntry: SurvivalEntryQML = "unif"
    survivalEntryGamma: float = 0.1
    survivalAccrualRate: float = 1.0
    survivalGsSurvMethod: SurvivalGsSurvMethodQML = "LachinFoulkes"
    numberOfLooks: int = 3
    timingMode: TimingModeQML = "even"
    timing: str = "0.33, 0.67, 1"

    # GroupSequentialBoundaryControls.qml
    upperBoundary: BoundaryFamilyQML = "obrienFleming"
    upperBoundaryParameter: float = -4.0
    lowerBoundary: BoundaryFamilyQML = "hwangShihDeCani"
    lowerBoundaryParameter: float = -2.0

    # BayesFactorPlotSettings.qml
    legendPosition: str = "right"
    colorPalette: str = "colorblind"

    plotWidth: int = 500
    plotHeight: int = 350

    @field_validator(
        "designType",
        "sampleSizeMode",
        "effectScale",
        "binaryInputMode",
        "binaryEffectScale",
        "survivalInformationMethod",
        "survivalEntry",
        "survivalGsSurvMethod",
        "timingMode",
        "timing",
        "upperBoundary",
        "lowerBoundary",
        "legendPosition",
        "colorPalette",
        mode="before",
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_str(v)

    @field_validator(
        "alpha",
        "power",
        "fixedSampleSize",
        "effectSize",
        "naturalEffectSize",
        "effectStandardDeviation",
        "sampleSizeAllocationRatio",
        "binaryEventRateGroup1",
        "binaryEventRateGroup2",
        "binaryBaselineEventRate",
        "binaryAlternativeEffect",
        "binaryNullRiskDifference",
        "binaryNullRiskRatio",
        "binaryNullOddsRatio",
        "hazardRatio",
        "nullHazardRatio",
        "survivalControlHazard",
        "survivalDropoutHazard",
        "survivalAccrualDuration",
        "survivalMinimumFollowup",
        "survivalEntryGamma",
        "survivalAccrualRate",
        "upperBoundaryParameter",
        "lowerBoundaryParameter",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator("numberOfLooks", "gridPoints", "plotWidth", "plotHeight", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "text",
        "designSummary",
        "sampleSizeSummary",
        "stoppingBoundariesTable",
        "crossingProbabilitiesTable",
        "boundariesPlot",
        "crossingProbabilitiesPlot",
        "generateRCode",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


# ---------------------------------------------------------------------------
# Mapping helpers & granular cached compute step
# ---------------------------------------------------------------------------


_TEST_TYPE_MAP: dict[str, int] = {
    "oneSided": 1,
    "twoSidedSymmetric": 2,
    "twoSidedAsymmetricBinding": 3,
    "twoSidedAsymmetricNonBinding": 4,
}


def _map_boundary_family(boundary: str, test_type: int) -> str:
    if boundary == "obrienFleming":
        return "sfLDOF" if test_type in (3, 4) else "OF"
    if boundary == "pocock":
        return "sfLDPocock" if test_type in (3, 4) else "Pocock"
    if boundary == "wangTsiatis":
        if test_type in (3, 4):
            raise ValueError("Wang-Tsiatis boundaries are supported only for one-sided and two-sided symmetric designs.")
        return "WT"
    if boundary == "hwangShihDeCani":
        return "sfHSD"
    if boundary == "kimDeMetsPower":
        return "sfPower"
    raise ValueError(f"Unsupported boundary family: {boundary}")


def _resolve_binary_rates(
    binary_input_mode: str,
    p1_in: float,
    p2_in: float,
    baseline_p: float,
    alt_eff: float,
    binary_scale: str,
) -> tuple[float, float]:
    if binary_input_mode == "eventRates":
        if not (0.0 < p1_in < 1.0):
            raise ValueError("The group 1 event probability must be greater than 0 and less than 1.")
        if not (0.0 < p2_in < 1.0):
            raise ValueError("The group 2 event probability must be greater than 0 and less than 1.")
        return p1_in, p2_in

    p1 = baseline_p
    if not (0.0 < p1 < 1.0):
        raise ValueError("The baseline event probability must be greater than 0 and less than 1.")
    if not math.isfinite(alt_eff):
        raise ValueError("The alternative binary effect must be finite.")
    if binary_scale in ("riskRatio", "oddsRatio") and alt_eff <= 0.0:
        raise ValueError("Alternative risk ratios and odds ratios must be greater than 0.")
    if binary_scale == "riskDifference":
        p2 = p1 - alt_eff
    elif binary_scale == "riskRatio":
        p2 = p1 / alt_eff
    else:
        o2 = (p1 / (1.0 - p1)) / alt_eff
        p2 = o2 / (1.0 + o2)
    if not math.isfinite(p2) or p2 <= 0.0 or p2 >= 1.0:
        raise ValueError(
            "The baseline event probability and alternative binary effect imply a group 2 event probability outside (0, 1)."
        )
    return p1, p2


@jasp.step(cache="auto")
def _compute_gs_design_step(
    design_type: str,
    number_of_looks: int,
    timing_mode: str,
    timing_str: str,
    alpha: float,
    power: float,
    sample_size_mode: str,
    fixed_sample_size: float,
    effect_scale: str,
    effect_size: float,
    natural_effect_size: float,
    effect_sd: float,
    allocation_ratio: float,
    binary_input_mode: str,
    binary_p1: float,
    binary_p2: float,
    binary_baseline_p: float,
    binary_effect_scale: str,
    binary_alt_effect: float,
    binary_null_rd: float,
    binary_null_rr: float,
    binary_null_or: float,
    hazard_ratio: float,
    null_hazard_ratio: float,
    survival_info_method: str,
    survival_control_hazard: float,
    survival_dropout_hazard: float,
    survival_accrual_duration: float,
    survival_min_followup: float,
    survival_entry: str,
    survival_entry_gamma: float,
    survival_accrual_rate: float,
    survival_gssurv_method: str,
    upper_boundary: str,
    upper_boundary_param: float,
    lower_boundary: str,
    lower_boundary_param: float,
    grid_points: int,
) -> dict[str, Any]:
    """Granular cached Group Sequential Design solver (depends ONLY on statistical parameters)."""
    if design_type not in _TEST_TYPE_MAP:
        raise ValueError(f"Unknown designType: {design_type}")
    test_type = _TEST_TYPE_MAP[design_type]

    if number_of_looks < 1:
        raise ValueError("Number of looks must be at least 1.")
    if not (0.0 < alpha < 0.5):
        raise ValueError("One-sided Type I error rate α must be strictly between 0 and 0.5.")
    if not (0.0 < power < 1.0):
        raise ValueError("Power must be strictly between 0 and 1.")
    beta = 1.0 - power
    if beta >= 1.0 - alpha:
        raise ValueError("Power must exceed the Type I error rate α.")
    if allocation_ratio <= 0.0:
        raise ValueError("Sample size allocation ratio must be positive.")

    if timing_mode == "custom":
        t_vals = parse_number_csv(timing_str, "timing")
        if len(t_vals) != number_of_looks:
            raise ValueError(
                f"Custom timing must provide exactly {number_of_looks} comma-separated information fractions."
            )
        if any(x <= 0.0 or x > 1.0 for x in t_vals):
            raise ValueError("Information fractions must be in (0, 1].")
        if any(t_vals[i] <= t_vals[i - 1] for i in range(1, len(t_vals))):
            raise ValueError("Information fractions must be strictly increasing.")
        if abs(t_vals[-1] - 1.0) > 1e-6:
            raise ValueError("The final information fraction must equal 1.")
        t_vals[-1] = 1.0
        timing_list: list[float] | None = t_vals
    else:
        timing_list = None

    sfu = _map_boundary_family(upper_boundary, test_type)
    sfupar = float(upper_boundary_param) if sfu in ("WT", "sfHSD", "sfPower") else None
    sfl = _map_boundary_family(lower_boundary, test_type) if test_type in (3, 4) else "sfHSD"
    sflpar = float(lower_boundary_param) if (test_type in (3, 4) and sfl in ("sfHSD", "sfPower")) else None

    sided = 2 if test_type == 2 else 1
    alpha_fixed = (2.0 * alpha) if test_type == 2 else alpha

    extra: dict[str, Any] = {
        "sfu": sfu,
        "sfupar": sfupar,
        "sfl": sfl,
        "sflpar": sflpar,
        "uses_gs_surv": False,
        "binary_p1": None,
        "binary_p2": None,
    }

    if sample_size_mode == "generic":
        des = gs_design(
            k=number_of_looks,
            test_type=test_type,
            alpha=alpha,
            beta=beta,
            delta=0.0,
            n_fix=1.0,
            timing=timing_list,
            sfu=sfu,
            sfupar=sfupar,
            sfl=sfl,
            sflpar=sflpar,
            r=grid_points,
        )
    elif sample_size_mode == "fixedDesign":
        if fixed_sample_size <= 0.0:
            raise ValueError("Fixed-design sample size must be positive.")
        des = gs_design(
            k=number_of_looks,
            test_type=test_type,
            alpha=alpha,
            beta=beta,
            delta=0.0,
            n_fix=fixed_sample_size,
            timing=timing_list,
            sfu=sfu,
            sfupar=sfupar,
            sfl=sfl,
            sflpar=sflpar,
            r=grid_points,
        )
    elif sample_size_mode == "effectSize":
        if effect_scale in ("canonicalDelta", "oneSamplePairedSmd", "meanDifferenceOneSamplePaired"):
            if effect_scale == "meanDifferenceOneSamplePaired":
                if effect_sd <= 0.0:
                    raise ValueError("Standard deviation must be positive.")
                delta_val = abs(natural_effect_size) / effect_sd
            else:
                delta_val = abs(effect_size)
            if delta_val <= 0.0:
                raise ValueError("Effect size must be non-zero.")
            des = gs_design(
                k=number_of_looks,
                test_type=test_type,
                alpha=alpha,
                beta=beta,
                delta=delta_val,
                n_fix=1.0,
                timing=timing_list,
                sfu=sfu,
                sfupar=sfupar,
                sfl=sfl,
                sflpar=sflpar,
                r=grid_points,
            )
        elif effect_scale in ("independentSamplesSmd", "meanDifferenceIndependentSamples"):
            d1 = effect_size if effect_scale == "independentSamplesSmd" else natural_effect_size
            sd_val = 1.0 if effect_scale == "independentSamplesSmd" else effect_sd
            n_fix = n_normal(
                delta1=d1,
                sd=sd_val,
                alpha=alpha_fixed,
                beta=beta,
                ratio=allocation_ratio,
                sided=sided,
            )
            des = gs_design(
                k=number_of_looks,
                test_type=test_type,
                alpha=alpha,
                beta=beta,
                delta=0.0,
                n_fix=n_fix,
                timing=timing_list,
                sfu=sfu,
                sfupar=sfupar,
                sfl=sfl,
                sflpar=sflpar,
                r=grid_points,
            )
        elif effect_scale == "twoSampleBinary":
            p1, p2 = _resolve_binary_rates(
                binary_input_mode,
                binary_p1,
                binary_p2,
                binary_baseline_p,
                binary_alt_effect,
                binary_effect_scale,
            )
            extra["binary_p1"] = p1
            extra["binary_p2"] = p2
            if binary_effect_scale == "riskDifference":
                d0 = binary_null_rd
                b_scale = "Difference"
            elif binary_effect_scale == "riskRatio":
                if binary_null_rr <= 0.0:
                    raise ValueError("Null risk ratio must be positive.")
                d0 = math.log(binary_null_rr)
                b_scale = "RR"
            else:
                if binary_null_or <= 0.0:
                    raise ValueError("Null odds ratio must be positive.")
                d0 = math.log(binary_null_or)
                b_scale = "OR"
            n_fix = n_binomial(
                p1=p1,
                p2=p2,
                alpha=alpha_fixed,
                beta=beta,
                delta0=d0,
                ratio=allocation_ratio,
                sided=sided,
                scale=b_scale,
            )
            des = gs_design(
                k=number_of_looks,
                test_type=test_type,
                alpha=alpha,
                beta=beta,
                delta=0.0,
                n_fix=n_fix,
                timing=timing_list,
                sfu=sfu,
                sfupar=sfupar,
                sfl=sfl,
                sflpar=sflpar,
                r=grid_points,
            )
        elif effect_scale == "survivalHazardRatio":
            if hazard_ratio <= 0.0 or null_hazard_ratio <= 0.0:
                raise ValueError("Hazard ratios must be positive.")
            if abs(hazard_ratio - null_hazard_ratio) < 1e-12:
                raise ValueError("The alternative hazard ratio must differ from the null hazard ratio.")
            if survival_info_method == "events":
                n_fix = n_events(
                    hr=hazard_ratio,
                    hr0=null_hazard_ratio,
                    alpha=alpha_fixed,
                    beta=beta,
                    ratio=allocation_ratio,
                    sided=sided,
                )
                des = gs_design(
                    k=number_of_looks,
                    test_type=test_type,
                    alpha=alpha,
                    beta=beta,
                    delta=0.0,
                    n_fix=n_fix,
                    timing=timing_list,
                    sfu=sfu,
                    sfupar=sfupar,
                    sfl=sfl,
                    sflpar=sflpar,
                    r=grid_points,
                )
            elif survival_info_method == "nSurvival":
                if abs(null_hazard_ratio - 1.0) > 1e-12:
                    raise ValueError(
                        "The subjects + events survival calculation supports only a null hazard ratio of 1. "
                        "Use events only or group sequential accrual for a non-null hazard-ratio margin."
                    )
                if survival_control_hazard <= 0.0:
                    raise ValueError("Control hazard rate must be positive.")
                if survival_accrual_duration <= 0.0 or survival_min_followup < 0.0:
                    raise ValueError("Accrual duration must be positive and minimum follow-up must be non-negative.")
                t_study = survival_accrual_duration + survival_min_followup
                fixed_surv = n_survival(
                    lambda1=survival_control_hazard,
                    lambda2=survival_control_hazard * hazard_ratio,
                    ts=t_study,
                    tr=survival_accrual_duration,
                    eta=survival_dropout_hazard,
                    ratio=allocation_ratio,
                    alpha=alpha_fixed,
                    beta=beta,
                    sided=sided,
                    entry=survival_entry,
                    gamma=survival_entry_gamma,
                )
                des = gs_design(
                    k=number_of_looks,
                    test_type=test_type,
                    alpha=alpha,
                    beta=beta,
                    delta=0.0,
                    n_fix=fixed_surv["nEvents"],
                    n_fix_surv=fixed_surv["n"],
                    timing=timing_list,
                    sfu=sfu,
                    sfupar=sfupar,
                    sfl=sfl,
                    sflpar=sflpar,
                    r=grid_points,
                )
            else:
                if survival_control_hazard <= 0.0:
                    raise ValueError("Control hazard rate must be positive.")
                if survival_accrual_duration <= 0.0 or survival_min_followup < 0.0 or survival_accrual_rate <= 0.0:
                    raise ValueError("Accrual duration, accrual rate must be positive and follow-up non-negative.")
                extra["uses_gs_surv"] = True
                des = gs_surv(
                    k=number_of_looks,
                    test_type=test_type,
                    alpha=alpha,
                    beta=beta,
                    timing=timing_list,
                    sfu=sfu,
                    sfupar=sfupar,
                    sfl=sfl,
                    sflpar=sflpar,
                    r=grid_points,
                    lambda_c=survival_control_hazard,
                    hr=hazard_ratio,
                    hr0=null_hazard_ratio,
                    eta=survival_dropout_hazard,
                    gamma=survival_accrual_rate,
                    r_acc=survival_accrual_duration,
                    minfup=survival_min_followup,
                    ratio=allocation_ratio,
                    method=survival_gssurv_method,
                )
        else:
            raise ValueError(f"Unsupported effectScale: {effect_scale}")
    else:
        raise ValueError(f"Unsupported sampleSizeMode: {sample_size_mode}")

    des.update(extra)
    return des


# ---------------------------------------------------------------------------
# Labels, Tables, Plots, and R Code
# ---------------------------------------------------------------------------


def _design_label(design_type: str) -> str:
    return {
        "oneSided": "One-sided",
        "twoSidedSymmetric": "Two-sided symmetric",
        "twoSidedAsymmetricBinding": "Two-sided asymmetric β-spending (binding futility)",
        "twoSidedAsymmetricNonBinding": "Two-sided asymmetric β-spending (non-binding futility)",
    }.get(design_type, design_type)


def _planning_metric_label(opts: GroupSequentialDesignOptions) -> str:
    if opts.sampleSizeMode == "generic":
        return "Generic information ratio"
    if opts.sampleSizeMode == "fixedDesign":
        return "Fixed-design sample size"
    return {
        "canonicalDelta": "Canonical δ",
        "oneSamplePairedSmd": "One-sample / paired SMD",
        "independentSamplesSmd": "Independent-samples SMD",
        "meanDifferenceOneSamplePaired": "Mean difference (one-sample / paired)",
        "meanDifferenceIndependentSamples": "Mean difference (independent samples)",
        "twoSampleBinary": "Two-sample binary endpoint",
        "survivalHazardRatio": "Survival hazard ratio",
    }.get(opts.effectScale, opts.effectScale)


def _info_labels(opts: GroupSequentialDesignOptions) -> dict[str, str]:
    if opts.sampleSizeMode == "generic":
        return {
            "fixed": "Fixed Information Ratio",
            "maximum": "Maximum Information Ratio",
            "expected": "Expected Information Ratio",
            "look": "Information Ratio",
            "prose": "information ratio",
        }
    if opts.sampleSizeMode == "effectSize" and opts.effectScale == "survivalHazardRatio":
        return {
            "fixed": "Fixed Design Events",
            "maximum": "Maximum Events",
            "expected": "Expected Events",
            "look": "Events",
            "prose": "events",
        }
    if opts.sampleSizeMode == "effectSize" and opts.effectScale in (
        "independentSamplesSmd",
        "meanDifferenceIndependentSamples",
        "twoSampleBinary",
    ):
        return {
            "fixed": "Fixed Design Total Sample Size",
            "maximum": "Maximum Total Sample Size",
            "expected": "Expected Total Sample Size",
            "look": "Total Sample Size",
            "prose": "total sample size",
        }
    return {
        "fixed": "Fixed Design Sample Size",
        "maximum": "Maximum Sample Size",
        "expected": "Expected Sample Size",
        "look": "Sample Size",
        "prose": "sample size",
    }


def _sf_label(sf: str, param: float | None) -> str:
    if sf == "OF":
        return "O'Brien-Fleming"
    if sf == "sfLDOF":
        return "O'Brien-Fleming spending"
    if sf == "Pocock":
        return "Pocock"
    if sf == "sfLDPocock":
        return "Pocock spending"
    if sf == "WT":
        return f"Wang-Tsiatis (Δ = {format_num(param, 3)})"
    if sf == "sfHSD":
        return f"Hwang-Shih-DeCani (γ = {format_num(param, 3)})"
    if sf == "sfPower":
        return f"Kim-DeMets power (ρ = {format_num(param, 3)})"
    return sf


def _build_boundaries_plot(
    des: dict[str, Any],
    opts: GroupSequentialDesignOptions,
) -> alt.LayerChart:
    timing = des["timing"]
    ub = des["upper_bound"]
    lb = des["lower_bound"]

    rows: list[dict[str, Any]] = []
    for t, z in zip(timing, ub):
        if math.isfinite(z):
            rows.append({"timing": float(t), "z": float(z), "boundary": "Upper"})
    if lb is not None:
        for t, z in zip(timing, lb):
            if math.isfinite(z):
                rows.append({"timing": float(t), "z": float(z), "boundary": "Lower"})

    df = pl.DataFrame(rows)
    domain_labels = ["Lower", "Upper"] if lb is not None else ["Upper"]
    colors = resolve_jasp_palette(opts.colorPalette, len(domain_labels))
    legend = vl_legend(opts.legendPosition, title="Boundary")

    z_vals = [r["z"] for r in rows] + [0.0]
    z_min, z_max = min(z_vals), max(z_vals)
    pad = max((z_max - z_min) * 0.08, 0.2)
    x_scale = alt.Scale(domain=[0.0, 1.02], nice=False)
    y_scale = alt.Scale(domain=[z_min - pad, z_max + pad], nice=True)

    color_enc = alt.Color(
        "boundary:N",
        title="Boundary",
        scale=alt.Scale(domain=domain_labels, range=colors),
        legend=legend,
    )

    zero_rule = (
        alt.Chart(pl.DataFrame([{"y": 0.0}]))
        .mark_rule(strokeDash=[3, 3], strokeWidth=1.0, opacity=0.6, clip=True)
        .encode(y=alt.Y("y:Q", title="Z", scale=y_scale))
    )
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2, clip=True)
        .encode(
            x=alt.X("timing:Q", title="Information fraction", scale=x_scale),
            y=alt.Y("z:Q", title="Z", scale=y_scale),
            color=color_enc,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=65, clip=True)
        .encode(
            x=alt.X("timing:Q", title="Information fraction", scale=x_scale),
            y=alt.Y("z:Q", title="Z", scale=y_scale),
            color=color_enc,
            tooltip=[
                alt.Tooltip("boundary:N", title="Boundary"),
                alt.Tooltip("timing:Q", format=".3f", title="Information fraction"),
                alt.Tooltip("z:Q", format=".3f", title="Z"),
            ],
        )
    )

    return (
        alt.layer(zero_rule, lines, pts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=opts.plotWidth, height=opts.plotHeight)
    )


def _build_crossing_plot(
    des: dict[str, Any],
    opts: GroupSequentialDesignOptions,
) -> alt.LayerChart:
    k = des["k"]
    looks = list(range(1, k + 1))

    rows: list[dict[str, Any]] = []
    h0_up_cum = np.cumsum(des["h0_upper"]).tolist()
    h1_up_cum = np.cumsum(des["h1_upper"]).tolist()
    for lk, p0, p1 in zip(looks, h0_up_cum, h1_up_cum):
        rows.append({"look": lk, "prob": float(p0), "boundary": "Upper", "under": "H₀"})
        rows.append({"look": lk, "prob": float(p1), "boundary": "Upper", "under": "H₁"})

    domain_b = ["Upper"]
    if des["h0_lower"] is not None and des["h1_lower"] is not None:
        domain_b = ["Lower", "Upper"]
        h0_lo_cum = np.cumsum(des["h0_lower"]).tolist()
        h1_lo_cum = np.cumsum(des["h1_lower"]).tolist()
        for lk, p0, p1 in zip(looks, h0_lo_cum, h1_lo_cum):
            rows.append({"look": lk, "prob": float(p0), "boundary": "Lower", "under": "H₀"})
            rows.append({"look": lk, "prob": float(p1), "boundary": "Lower", "under": "H₁"})

    if des["falseposnb"] is not None:
        domain_b.append("Upper (non-binding)")
        nb_cum = np.cumsum(des["falseposnb"]).tolist()
        for lk, p0 in zip(looks, nb_cum):
            rows.append({"look": lk, "prob": float(p0), "boundary": "Upper (non-binding)", "under": "H₀"})

    df = pl.DataFrame(rows)
    colors = resolve_jasp_palette(opts.colorPalette, len(domain_b))
    color_legend = vl_legend(opts.legendPosition, title="Boundary")
    dash_legend = vl_legend(opts.legendPosition, title="Under")

    x_scale = alt.Scale(domain=[1, max(k, 2)], nice=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)
    x_axis = alt.Axis(values=looks, format="d")
    y_axis = alt.Axis(format="%")

    color_enc = alt.Color(
        "boundary:N",
        title="Boundary",
        scale=alt.Scale(domain=domain_b, range=colors),
        legend=color_legend,
    )
    dash_enc = alt.StrokeDash(
        "under:N",
        title="Under",
        scale=alt.Scale(domain=["H₀", "H₁"], range=[[6, 4], [1, 0]]),
        legend=dash_legend,
    )

    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2, clip=True)
        .encode(
            x=alt.X("look:Q", title="Look", scale=x_scale, axis=x_axis),
            y=alt.Y("prob:Q", title="Cumulative probability", scale=y_scale, axis=y_axis),
            color=color_enc,
            strokeDash=dash_enc,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=60, clip=True)
        .encode(
            x=alt.X("look:Q", title="Look", scale=x_scale, axis=x_axis),
            y=alt.Y("prob:Q", title="Cumulative probability", scale=y_scale, axis=y_axis),
            color=color_enc,
            tooltip=[
                alt.Tooltip("under:N", title="Under"),
                alt.Tooltip("boundary:N", title="Boundary"),
                alt.Tooltip("look:Q", format="d", title="Look"),
                alt.Tooltip("prob:Q", format=".3f", title="Cumulative probability"),
            ],
        )
    )

    return (
        alt.layer(lines, pts)
        .resolve_scale(color="shared", strokeDash="shared")
        .resolve_legend(color="shared", strokeDash="shared")
        .properties(width=opts.plotWidth, height=opts.plotHeight)
    )


def _sf_r_expr(sf: str) -> str:
    if sf in ("OF", "Pocock", "WT"):
        return f'"{sf}"'
    return f"gsDesign::{sf}"


def _build_gs_r_code(opts: GroupSequentialDesignOptions, des: dict[str, Any]) -> str:
    tt = des["test_type"]
    beta = 1.0 - opts.power
    timing_vec = "c(" + ", ".join(f"{t:.6g}" for t in des["timing"]) + ")"
    sfu_expr = _sf_r_expr(des["sfu"])
    lines: list[str] = []

    if des["uses_gs_surv"]:
        args = [
            f"k = {opts.numberOfLooks}",
            f"test.type = {tt}",
            f"alpha = {opts.alpha:g}",
            f"beta = {beta:g}",
            f"timing = {timing_vec}",
            f"sfu = {sfu_expr}",
        ]
        if des["sfupar"] is not None:
            args.append(f"sfupar = {des['sfupar']:g}")
        if tt in (3, 4):
            args.append(f"sfl = {_sf_r_expr(des['sfl'])}")
            if des["sflpar"] is not None:
                args.append(f"sflpar = {des['sflpar']:g}")
        args.extend([
            f"lambdaC = {opts.survivalControlHazard:g}",
            f"hr = {opts.hazardRatio:g}",
            f"hr0 = {opts.nullHazardRatio:g}",
            f"eta = {opts.survivalDropoutHazard:g}",
            f"gamma = {opts.survivalAccrualRate:g}",
            f"R = {opts.survivalAccrualDuration:g}",
            f"T = {opts.survivalAccrualDuration + opts.survivalMinimumFollowup:g}",
            f"minfup = {opts.survivalMinimumFollowup:g}",
            f"ratio = {opts.sampleSizeAllocationRatio:g}",
            f'method = "{opts.survivalGsSurvMethod}"',
            f"r = {opts.gridPoints}",
        ])
        return "gsDesign::gsSurv(\n  " + ",\n  ".join(args) + "\n)"

    nfix_expr = f"{des['n_fix']:.6g}"
    nfix_surv_expr: str | None = None
    alpha_h = (2.0 * opts.alpha) if tt == 2 else opts.alpha
    sided = 2 if tt == 2 else 1

    if opts.sampleSizeMode == "effectSize":
        if opts.effectScale in ("independentSamplesSmd", "meanDifferenceIndependentSamples"):
            d1 = opts.effectSize if opts.effectScale == "independentSamplesSmd" else opts.naturalEffectSize
            sd = 1.0 if opts.effectScale == "independentSamplesSmd" else opts.effectStandardDeviation
            lines.append(
                f"fixedInformation <- gsDesign::nNormal(delta1 = {d1:g}, sd = {sd:g}, "
                f"alpha = {alpha_h:g}, beta = {beta:g}, ratio = {opts.sampleSizeAllocationRatio:g}, sided = {sided})"
            )
            nfix_expr = "fixedInformation"
        elif opts.effectScale == "twoSampleBinary":
            scale_r = {"riskDifference": "Difference", "riskRatio": "RR", "oddsRatio": "OR"}[opts.binaryEffectScale]
            d0 = {
                "riskDifference": opts.binaryNullRiskDifference,
                "riskRatio": math.log(opts.binaryNullRiskRatio),
                "oddsRatio": math.log(opts.binaryNullOddsRatio),
            }[opts.binaryEffectScale]
            lines.append(
                f"fixedInformation <- gsDesign::nBinomial(p1 = {des['binary_p1']:.6g}, p2 = {des['binary_p2']:.6g}, "
                f"alpha = {alpha_h:g}, beta = {beta:g}, delta0 = {d0:g}, ratio = {opts.sampleSizeAllocationRatio:g}, "
                f'sided = {sided}, scale = "{scale_r}")'
            )
            nfix_expr = "fixedInformation"
        elif opts.effectScale == "survivalHazardRatio":
            if opts.survivalInformationMethod == "events":
                lines.append(
                    f"fixedInformation <- gsDesign::nEvents(hr = {opts.hazardRatio:g}, hr0 = {opts.nullHazardRatio:g}, "
                    f"alpha = {alpha_h:g}, beta = {beta:g}, ratio = {opts.sampleSizeAllocationRatio:g}, sided = {sided})"
                )
                nfix_expr = "fixedInformation"
            elif opts.survivalInformationMethod == "nSurvival":
                ts = opts.survivalAccrualDuration + opts.survivalMinimumFollowup
                lines.append(
                    f"fixedInformation <- gsDesign::nSurvival(lambda1 = {opts.survivalControlHazard:g}, "
                    f"lambda2 = {opts.survivalControlHazard * opts.hazardRatio:g}, Ts = {ts:g}, "
                    f"Tr = {opts.survivalAccrualDuration:g}, eta = {opts.survivalDropoutHazard:g}, "
                    f"ratio = {opts.sampleSizeAllocationRatio:g}, alpha = {alpha_h:g}, beta = {beta:g}, "
                    f'sided = {sided}, entry = "{opts.survivalEntry}", gamma = {opts.survivalEntryGamma:g})'
                )
                nfix_expr = 'fixedInformation[["nEvents"]]'
                nfix_surv_expr = 'fixedInformation[["n"]]'

    gs_args = [
        f"k = {opts.numberOfLooks}",
        f"test.type = {tt}",
        f"alpha = {opts.alpha:g}",
        f"beta = {beta:g}",
        f"timing = {timing_vec}",
        f"sfu = {sfu_expr}",
    ]
    if des["sfupar"] is not None:
        gs_args.append(f"sfupar = {des['sfupar']:g}")
    if tt in (3, 4):
        gs_args.append(f"sfl = {_sf_r_expr(des['sfl'])}")
        if des["sflpar"] is not None:
            gs_args.append(f"sflpar = {des['sflpar']:g}")
    if opts.sampleSizeMode == "effectSize" and opts.effectScale in (
        "canonicalDelta",
        "oneSamplePairedSmd",
        "meanDifferenceOneSamplePaired",
    ):
        gs_args.append(f"delta = {des['delta']:.6g}")
    else:
        gs_args.append(f"n.fix = {nfix_expr}")
    if nfix_surv_expr is not None:
        gs_args.append(f"nFixSurv = {nfix_surv_expr}")
    gs_args.append(f"r = {opts.gridPoints}")

    lines.append("gsDesign::gsDesign(\n  " + ",\n  ".join(gs_args) + "\n)")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Registered NEO Analysis Entry Point
# ---------------------------------------------------------------------------


@jasp.analysis("GroupSequentialDesign", options_model=GroupSequentialDesignOptions)
def run_group_sequential_design(opts: GroupSequentialDesignOptions) -> jasp.Report:
    report = jasp.Report()

    try:
        des = _compute_gs_design_step(
            opts.designType,
            opts.numberOfLooks,
            opts.timingMode,
            opts.timing,
            opts.alpha,
            opts.power,
            opts.sampleSizeMode,
            opts.fixedSampleSize,
            opts.effectScale,
            opts.effectSize,
            opts.naturalEffectSize,
            opts.effectStandardDeviation,
            opts.sampleSizeAllocationRatio,
            opts.binaryInputMode,
            opts.binaryEventRateGroup1,
            opts.binaryEventRateGroup2,
            opts.binaryBaselineEventRate,
            opts.binaryEffectScale,
            opts.binaryAlternativeEffect,
            opts.binaryNullRiskDifference,
            opts.binaryNullRiskRatio,
            opts.binaryNullOddsRatio,
            opts.hazardRatio,
            opts.nullHazardRatio,
            opts.survivalInformationMethod,
            opts.survivalControlHazard,
            opts.survivalDropoutHazard,
            opts.survivalAccrualDuration,
            opts.survivalMinimumFollowup,
            opts.survivalEntry,
            opts.survivalEntryGamma,
            opts.survivalAccrualRate,
            opts.survivalGsSurvMethod,
            opts.upperBoundary,
            opts.upperBoundaryParameter,
            opts.lowerBoundary,
            opts.lowerBoundaryParameter,
            opts.gridPoints,
        )
    except Exception as exc:
        report.callout(
            "gsd_error",
            f"Unable to compute the group sequential design: {exc}",
            level="error",
            title="Group Sequential Design",
        )
        return report

    tt = des["test_type"]
    k = des["k"]
    info = _info_labels(opts)
    has_lower = des["lower_bound"] is not None
    lower_cross_title = "Cross Lower Efficacy Bound" if tt == 2 else "Cross Futility Bound"

    # 1. Design Summary
    if opts.designSummary:
        sum_notes: list[str] = []
        if opts.sampleSizeMode == "effectSize" and opts.effectScale in (
            "independentSamplesSmd",
            "meanDifferenceIndependentSamples",
        ):
            sum_notes.append(
                "For independent-samples normal designs, values labeled total sample size are total observations "
                "across both groups; the allocation ratio determines the group split."
            )
        sum_notes.append(
            "α is the one-sided Type I error rate. For symmetric two-sided designs, the total Type I error rate is 2α."
        )
        report.table(
            "classical_sequential_summary",
            title="Group Sequential Design",
            columns=[
                jasp.TableColumn(key="design", label="Design", type="string"),
                jasp.TableColumn(key="looks", label="Looks", type="int"),
                jasp.TableColumn(key="alpha", label="α", type="number"),
                jasp.TableColumn(key="power", label="Power (1 - β)", type="number"),
                jasp.TableColumn(key="planningMetric", label="Planning Metric", type="string"),
                jasp.TableColumn(key="fixedN", label=info["fixed"], type="number"),
                jasp.TableColumn(key="maximumN", label=info["maximum"], type="number"),
                jasp.TableColumn(key="expectedH0", label="Under H₀", type="number", overtitle=info["expected"]),
                jasp.TableColumn(key="expectedH1", label="Under H₁", type="number", overtitle=info["expected"]),
                jasp.TableColumn(key="inflation", label="Inflation Ratio", type="number"),
            ],
            rows=[
                {
                    "design": _design_label(opts.designType),
                    "looks": k,
                    "alpha": opts.alpha,
                    "power": opts.power,
                    "planningMetric": _planning_metric_label(opts),
                    "fixedN": des["n_fix"],
                    "maximumN": des["n_max"],
                    "expectedH0": des["en_h0"],
                    "expectedH1": des["en_h1"],
                    "inflation": des["inflation"],
                }
            ],
            footnotes=make_footnotes(sum_notes),
        )

        # Effect Scale Conversions table
        if opts.sampleSizeMode == "effectSize" and opts.effectScale != "canonicalDelta":
            conv_rows: list[dict[str, Any]] = [
                {
                    "quantity": "Canonical δ under H₁",
                    "value": format_num(des["delta"], 6),
                    "description": "Derived canonical information-scale effect used by the sequential calculations.",
                }
            ]
            if opts.effectScale in ("meanDifferenceOneSamplePaired", "meanDifferenceIndependentSamples"):
                conv_rows.append(
                    {
                        "quantity": "Standardized mean difference",
                        "value": format_num(opts.naturalEffectSize / opts.effectStandardDeviation, 6),
                        "description": "Mean difference divided by the standard deviation.",
                    }
                )
            elif opts.effectScale == "twoSampleBinary":
                if opts.binaryInputMode == "baselineEffect":
                    alt_lbl = {
                        "riskDifference": "Alternative risk difference",
                        "riskRatio": "Alternative risk ratio",
                        "oddsRatio": "Alternative odds ratio",
                    }[opts.binaryEffectScale]
                    conv_rows.append(
                        {
                            "quantity": alt_lbl,
                            "value": format_num(opts.binaryAlternativeEffect, 6),
                            "description": "Alternative effect used to derive the group 2 event probability.",
                        }
                    )
                conv_rows.append(
                    {
                        "quantity": "Group 1 event probability",
                        "value": format_num(des["binary_p1"], 6),
                        "description": "Event probability in group 1 under the alternative hypothesis.",
                    }
                )
                conv_rows.append(
                    {
                        "quantity": "Group 2 event probability",
                        "value": format_num(des["binary_p2"], 6),
                        "description": "Event probability in group 2 under the alternative hypothesis.",
                    }
                )
            report.table(
                "classical_sequential_effect_scale_conversions",
                title="Effect Scale Conversions",
                columns=[
                    jasp.TableColumn(key="quantity", label="Quantity", type="string"),
                    jasp.TableColumn(key="value", label="Value", type="string"),
                    jasp.TableColumn(key="description", label="Description", type="string"),
                ],
                rows=conv_rows,
            )

    # 2. Sample Size / Event Details
    if opts.sampleSizeSummary and opts.sampleSizeMode == "effectSize":
        det_rows: list[dict[str, Any]] = []
        det_notes: list[str] = []
        include_expected = False
        if opts.effectScale in (
            "independentSamplesSmd",
            "meanDifferenceIndependentSamples",
            "twoSampleBinary",
        ):
            r = opts.sampleSizeAllocationRatio
            f1 = 1.0 / (1.0 + r)
            f2 = r / (1.0 + r)
            include_expected = True
            det_rows.extend([
                {
                    "quantity": "Group 1 sample size",
                    "fixedDesign": des["n_fix"] * f1,
                    "maximum": des["n_max"] * f1,
                    "expectedH0": des["en_h0"] * f1,
                    "expectedH1": des["en_h1"] * f1,
                },
                {
                    "quantity": "Group 2 sample size",
                    "fixedDesign": des["n_fix"] * f2,
                    "maximum": des["n_max"] * f2,
                    "expectedH0": des["en_h0"] * f2,
                    "expectedH1": des["en_h1"] * f2,
                },
            ])
            det_notes.append(
                "Group sample sizes are split from the total sample size using the allocation ratio N₂/N₁. "
                "Expected values are probability-weighted expected total sample sizes split by the same ratio."
            )
        elif opts.effectScale == "survivalHazardRatio" and opts.survivalInformationMethod in ("nSurvival", "gsSurv"):
            if des["n_fix_surv"] is not None or des["max_n_surv"] is not None:
                det_rows.append(
                    {
                        "quantity": "Enrolled subjects",
                        "fixedDesign": des["n_fix_surv"],
                        "maximum": des["max_n_surv"],
                    }
                )
            study_dur = opts.survivalAccrualDuration + opts.survivalMinimumFollowup
            if opts.survivalInformationMethod == "gsSurv":
                det_rows.append(
                    {
                        "quantity": "Expected analysis time",
                        "fixedDesign": des["gs_surv_fixed_time"] or study_dur,
                        "maximum": des["gs_surv_times"][-1] if des["gs_surv_times"] else study_dur,
                    }
                )
            else:
                det_rows.append(
                    {
                        "quantity": "Study duration",
                        "fixedDesign": study_dur,
                        "maximum": study_dur,
                    }
                )
            det_notes.append(
                "Survival subject and analysis-time quantities are derived from the accrual assumptions."
            )

        if det_rows:
            det_cols = [
                jasp.TableColumn(key="quantity", label="Quantity", type="string"),
                jasp.TableColumn(key="fixedDesign", label="Fixed Design", type="number"),
                jasp.TableColumn(key="maximum", label="Maximum / Final", type="number"),
            ]
            if include_expected:
                det_cols.extend([
                    jasp.TableColumn(key="expectedH0", label="Under H₀", type="number", overtitle="Expected"),
                    jasp.TableColumn(key="expectedH1", label="Under H₁", type="number", overtitle="Expected"),
                ])
            report.table(
                "classical_sequential_planning_details",
                title="Sample Size / Event Details",
                columns=det_cols,
                rows=det_rows,
                footnotes=make_footnotes(det_notes),
            )

    # 3. Overall Boundary Crossing Probabilities
    if opts.crossingProbabilitiesTable:
        h0_up_tot = float(sum(des["h0_upper"]))
        h1_up_tot = float(sum(des["h1_upper"]))
        h0_lo_tot = float(sum(des["h0_lower"])) if has_lower else 0.0
        h1_lo_tot = float(sum(des["h1_lower"])) if has_lower else 0.0
        final_cols = [jasp.TableColumn(key="under", label="Under", type="string")]
        if has_lower:
            final_cols.append(jasp.TableColumn(key="lower", label=lower_cross_title, type="number"))
        final_cols.extend([
            jasp.TableColumn(key="upper", label="Cross Efficacy Bound", type="number"),
            jasp.TableColumn(key="noCrossing", label="No Boundary Crossing", type="number"),
        ])
        final_rows = [
            {
                "under": "H₀",
                **({"lower": h0_lo_tot} if has_lower else {}),
                "upper": h0_up_tot,
                "noCrossing": max(0.0, 1.0 - h0_lo_tot - h0_up_tot),
            },
            {
                "under": "H₁",
                **({"lower": h1_lo_tot} if has_lower else {}),
                "upper": h1_up_tot,
                "noCrossing": max(0.0, 1.0 - h1_lo_tot - h1_up_tot),
            },
        ]
        report.table(
            "classical_sequential_final_crossing_probabilities",
            title="Overall Boundary Crossing Probabilities",
            columns=final_cols,
            rows=final_rows,
            footnotes=make_footnotes(["Probabilities summarize cumulative crossing across all planned looks."]),
        )

    # 4. Look Schedule & Stopping Boundaries
    if opts.stoppingBoundariesTable:
        ls_cols = [
            jasp.TableColumn(key="look", label="Look", type="int"),
            jasp.TableColumn(key="timing", label="Information Fraction", type="number"),
            jasp.TableColumn(key="information", label=info["look"], type="number"),
        ]
        has_gs_cal = des["gs_surv_times"] is not None
        if has_gs_cal:
            ls_cols.extend([
                jasp.TableColumn(key="analysisTime", label="Analysis Time", type="number"),
                jasp.TableColumn(key="expectedSubjects", label="Expected Subjects", type="number"),
                jasp.TableColumn(key="expectedEvents", label="Expected Events", type="number"),
            ])
        ls_rows: list[dict[str, Any]] = []
        for idx in range(k):
            r_dict: dict[str, Any] = {
                "look": idx + 1,
                "timing": des["timing"][idx],
                "information": des["n_i"][idx],
            }
            if has_gs_cal:
                r_dict["analysisTime"] = des["gs_surv_times"][idx]
                r_dict["expectedSubjects"] = des["gs_surv_enrolled"][idx]
                r_dict["expectedEvents"] = des["n_i"][idx]
            ls_rows.append(r_dict)
        report.table(
            "classical_sequential_look_schedule",
            title="Look Schedule",
            columns=ls_cols,
            rows=ls_rows,
        )

        bnd_cols = [
            jasp.TableColumn(key="look", label="Look", type="int"),
            jasp.TableColumn(key="timing", label="Information Fraction", type="number"),
            jasp.TableColumn(key="upperZ", label="Z", type="number", overtitle="Upper Efficacy Bound"),
            jasp.TableColumn(key="upperP", label="Upper-tail p", type="pvalue", overtitle="Upper Efficacy Bound"),
        ]
        lower_over = "Lower Efficacy Bound" if tt == 2 else "Futility Bound"
        if has_lower:
            bnd_cols.extend([
                jasp.TableColumn(key="lowerZ", label="Z", type="number", overtitle=lower_over),
                jasp.TableColumn(key="lowerP", label="Lower-tail p", type="pvalue", overtitle=lower_over),
            ])
        bnd_rows: list[dict[str, Any]] = []
        for idx in range(k):
            uz = float(des["upper_bound"][idx])
            row_b: dict[str, Any] = {
                "look": idx + 1,
                "timing": des["timing"][idx],
                "upperZ": uz,
                "upperP": float(stats.norm.sf(uz)),
            }
            if has_lower:
                lz = float(des["lower_bound"][idx])
                row_b["lowerZ"] = lz
                row_b["lowerP"] = float(stats.norm.cdf(lz))
            bnd_rows.append(row_b)

        bnd_notes = [
            f"Boundaries are based on the selected information fractions, α and β targets, and boundary families: "
            f"upper = {_sf_label(des['sfu'], des['sfupar'])}"
            + (f"; lower = {_sf_label(des['sfl'], des['sflpar'])}." if tt in (3, 4) else ".")
        ]
        if tt in (3, 4):
            bnd_notes.append(
                "For asymmetric designs, O'Brien-Fleming and Pocock selections are implemented as Lan-DeMets spending functions."
            )
            bnd_notes.append("For asymmetric designs, the lower bound is a futility boundary.")
        bnd_notes.append("Nominal p values are one-sided tail areas for crossing the displayed Z-boundary.")

        report.table(
            "classical_sequential_boundaries",
            title="Stopping Boundaries",
            columns=bnd_cols,
            rows=bnd_rows,
            footnotes=make_footnotes(bnd_notes),
        )

    # 5. Cumulative, Stagewise & Non-Binding Crossing Probabilities
    if opts.crossingProbabilitiesTable:
        h0_up_c = np.cumsum(des["h0_upper"]).tolist()
        h1_up_c = np.cumsum(des["h1_upper"]).tolist()
        h0_lo_c = np.cumsum(des["h0_lower"]).tolist() if has_lower else [0.0] * k
        h1_lo_c = np.cumsum(des["h1_lower"]).tolist() if has_lower else [0.0] * k

        cum_cols = [jasp.TableColumn(key="look", label="Look", type="int")]
        if has_lower:
            cum_cols.append(jasp.TableColumn(key="h0LowerCumulative", label=lower_cross_title, type="number", overtitle="Under H₀"))
        cum_cols.extend([
            jasp.TableColumn(key="h0UpperCumulative", label="Cross Efficacy Bound", type="number", overtitle="Under H₀"),
            jasp.TableColumn(key="h0NoCrossing", label="No Boundary Crossing Yet", type="number", overtitle="Under H₀"),
        ])
        if has_lower:
            cum_cols.append(jasp.TableColumn(key="h1LowerCumulative", label=lower_cross_title, type="number", overtitle="Under H₁"))
        cum_cols.extend([
            jasp.TableColumn(key="h1UpperCumulative", label="Cross Efficacy Bound", type="number", overtitle="Under H₁"),
            jasp.TableColumn(key="h1NoCrossing", label="No Boundary Crossing Yet", type="number", overtitle="Under H₁"),
        ])
        cum_rows: list[dict[str, Any]] = []
        for idx in range(k):
            r_c: dict[str, Any] = {
                "look": idx + 1,
                "h0UpperCumulative": h0_up_c[idx],
                "h0NoCrossing": max(0.0, 1.0 - h0_lo_c[idx] - h0_up_c[idx]),
                "h1UpperCumulative": h1_up_c[idx],
                "h1NoCrossing": max(0.0, 1.0 - h1_lo_c[idx] - h1_up_c[idx]),
            }
            if has_lower:
                r_c["h0LowerCumulative"] = h0_lo_c[idx]
                r_c["h1LowerCumulative"] = h1_lo_c[idx]
            cum_rows.append(r_c)
        report.table(
            "classical_sequential_cumulative_crossing_probabilities",
            title="Cumulative Boundary Crossing Probabilities by Look",
            columns=cum_cols,
            rows=cum_rows,
            footnotes=make_footnotes(
                ["Cumulative probabilities show the probability that a boundary has been crossed by each look."]
            ),
        )

        st_cols = [jasp.TableColumn(key="look", label="Look", type="int")]
        if has_lower:
            st_cols.append(jasp.TableColumn(key="h0Lower", label=lower_cross_title, type="number", overtitle="Under H₀"))
        st_cols.append(jasp.TableColumn(key="h0Upper", label="Cross Efficacy Bound", type="number", overtitle="Under H₀"))
        if has_lower:
            st_cols.append(jasp.TableColumn(key="h1Lower", label=lower_cross_title, type="number", overtitle="Under H₁"))
        st_cols.append(jasp.TableColumn(key="h1Upper", label="Cross Efficacy Bound", type="number", overtitle="Under H₁"))
        st_rows: list[dict[str, Any]] = []
        for idx in range(k):
            r_s: dict[str, Any] = {
                "look": idx + 1,
                "h0Upper": des["h0_upper"][idx],
                "h1Upper": des["h1_upper"][idx],
            }
            if has_lower:
                r_s["h0Lower"] = des["h0_lower"][idx]
                r_s["h1Lower"] = des["h1_lower"][idx]
            st_rows.append(r_s)
        report.table(
            "classical_sequential_stagewise_crossing_probabilities",
            title="New Boundary Crossings by Look",
            columns=st_cols,
            rows=st_rows,
            footnotes=make_footnotes(
                ["New crossing probabilities isolate boundary crossings that first occur at the given look."]
            ),
        )

        if des["falseposnb"] is not None:
            nb_c = np.cumsum(des["falseposnb"]).tolist()
            report.table(
                "classical_sequential_non_binding_type_i_error",
                title="Non-Binding Type I Error Accounting",
                columns=[
                    jasp.TableColumn(key="look", label="Look", type="int"),
                    jasp.TableColumn(key="upperNonBinding", label="Stagewise Efficacy Crossing", type="number"),
                    jasp.TableColumn(key="upperNonBindingCumulative", label="Cumulative Efficacy Crossing", type="number"),
                ],
                rows=[
                    {
                        "look": idx + 1,
                        "upperNonBinding": des["falseposnb"][idx],
                        "upperNonBindingCumulative": nb_c[idx],
                    }
                    for idx in range(k)
                ],
                footnotes=make_footnotes(
                    [
                        "These probabilities evaluate Type I error for the efficacy rule when crossing "
                        "the futility bound would not force stopping."
                    ]
                ),
            )

    # 6. Explanatory text
    if opts.text:
        opening = {
            "oneSided": f"This is a one-sided classical group sequential design with {k} planned looks, including the final analysis.",
            "twoSidedSymmetric": f"This is a two-sided symmetric classical group sequential design with {k} planned looks, including the final analysis.",
            "twoSidedAsymmetricBinding": f"This is a two-sided asymmetric β-spending (binding futility) classical group sequential design with {k} planned looks, including the final analysis.",
            "twoSidedAsymmetricNonBinding": f"This is a two-sided asymmetric β-spending (non-binding futility) classical group sequential design with {k} planned looks, including the final analysis.",
        }[opts.designType]
        report.text(
            "classical_sequential_text",
            (
                f"{opening}\n\n"
                f"Maximum {info['prose']}: {format_fixed(des['n_max'], 3)} "
                f"(corresponding fixed design: {format_fixed(des['n_fix'], 3)})."
            ),
            title="Explanation",
        )

    # 7. Plots
    if opts.boundariesPlot:
        chart_b = _build_boundaries_plot(des, opts)
        report.plot(
            "classical_sequential_boundaries_plot",
            "Stopping Boundaries",
            chart_b,
            width=opts.plotWidth,
            height=opts.plotHeight,
        )

    if opts.crossingProbabilitiesPlot:
        chart_c = _build_crossing_plot(des, opts)
        report.plot(
            "classical_sequential_crossing_probabilities_plot",
            "Boundary Crossing Probabilities",
            chart_c,
            width=opts.plotWidth,
            height=opts.plotHeight,
        )

    # 8. R Code
    if opts.generateRCode:
        report.code(
            "classical_sequential_r_code",
            _build_gs_r_code(opts, des),
            language="r",
            title="R Code",
        )

    return report
