"""Shared QML coercion, formula parsing, formatting, and theme-free VL6 plot helpers for jasp-power."""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp
import jasp_graphs as jg

AlternativeQML = Literal["twoSided", "greater", "less"]

CITATIONS: dict[str, str] = {
    "Champely2020": (
        "Champely, S. (2020). pwr: Basic Functions for Power Analysis "
        "(R package version 1.3-0)."
    ),
    "Cohen1988": (
        "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences "
        "(2nd ed.). Lawrence Erlbaum Associates."
    ),
    "Anderson2025": (
        "Anderson, K. M. (2025). gsDesign: Group Sequential Design "
        "(R package)."
    ),
    "JennisonTurnbull2000": (
        "Jennison, C., & Turnbull, B. W. (2000). Group Sequential Methods with "
        "Applications to Clinical Trials. Chapman & Hall/CRC."
    ),
    "LachinFoulkes1986": (
        "Lachin, J. M., & Foulkes, M. A. (1986). Evaluation of sample size and "
        "power for analyses of survival with allowance for nonuniform patient "
        "entry, losses to follow-up, noncompliance, and stratification. "
        "Biometrics, 42(3), 507-519."
    ),
    "PawelHeld2025": (
        "Pawel, S., & Held, L. (2025). Power and sample size calculations for "
        "Bayes factor analyses with the bfpwr package."
    ),
    "SchonbrodtWagenmakers2018": (
        "Schönbrodt, F. D., & Wagenmakers, E.-J. (2018). Bayes factor design "
        "analysis: Planning for compelling evidence. Psychonomic Bulletin & "
        "Review, 25, 128-142."
    ),
    "StefanEtAl2019": (
        "Stefan, A. M., Gronau, Q. F., Schönbrodt, F. D., & Wagenmakers, E.-J. "
        "(2019). A tutorial on Bayes Factor Design Analysis using an informed "
        "prior. Behavior Research Methods, 51, 1042-1058."
    ),
    "JohnsonRossell2010": (
        "Johnson, V. E., & Rossell, D. (2010). On the use of non-local prior "
        "densities in Bayesian hypothesis tests. Journal of the Royal "
        "Statistical Society: Series B, 72(2), 143-170."
    ),
}


def unwrap_qml(val: Any) -> Any:
    """Unwrap Qt QML option envelopes and NEO wire float sentinels."""
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return float("inf")
            if tag in ("-inf", "-infinity"):
                return float("-inf")
            if tag == "nan":
                return float("nan")
        if "value" in val and ("types" in val or "optionKey" in val):
            return unwrap_qml(val["value"])
    return val


def coerce_str(val: Any, default: str = "") -> str:
    """Coerce QML string/1-element-list/envelope into a plain str."""
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, list):
        return str(unwrap_qml(v[0])) if v else default
    return str(v)


def coerce_bool(val: Any, default: bool = False) -> bool:
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, list):
        v = unwrap_qml(v[0]) if v else None
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no", ""):
        return False
    return bool(v)


def coerce_int(val: Any, default: int = 0) -> int:
    v = unwrap_qml(val)
    if isinstance(v, list):
        v = unwrap_qml(v[0]) if v else None
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(round(float(v))) if math.isfinite(float(v)) else default
    return int(round(parse_formula(v, float(default))))


def coerce_float(val: Any, default: float = 0.0, *, allow_inf: bool = False) -> float:
    if allow_inf:
        return parse_formula_allow_inf(val, default)
    return parse_formula(val, default)


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None or v == "":
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
            elif isinstance(u, list):
                for sub in u:
                    su = unwrap_qml(sub)
                    if isinstance(su, str) and su:
                        out.append(su)
        return out
    return [str(v)]


def coerce_pairs(val: Any) -> list[tuple[str, str]]:
    """Coerce QML `AssignedVariablesList` pairs (list of 2-element lists/tuples)."""
    v = unwrap_qml(val)
    if not isinstance(v, list):
        return []
    out: list[tuple[str, str]] = []
    for item in v:
        u = unwrap_qml(item)
        if isinstance(u, (list, tuple)) and len(u) >= 2:
            a = coerce_str(u[0], "")
            b = coerce_str(u[1], "")
            if a and b:
                out.append((a, b))
    return out


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    v = unwrap_qml(val)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        fv = float(v)
        if 1.0 < fv <= 100.0:
            return fv / 100.0
        if 0.0 < fv < 1.0:
            return fv
    return default


def parse_formula(val: Any, default: float = 0.0, name: str = "value") -> float:
    """Safely evaluate a QML numeric or `FormulaField` expression."""
    v = unwrap_qml(val)
    if isinstance(v, list):
        v = unwrap_qml(v[0]) if v else None
    if v is None or v == "":
        return float(default)
    if isinstance(v, bool):
        raise ValueError(f"Option '{name}' must be numeric, got boolean.")
    if isinstance(v, (int, float)):
        return float(v)
    return float(jasp.parse_formula_num(v, default, name))


def parse_formula_allow_inf(val: Any, default: float = 0.0, name: str = "value") -> float:
    """Evaluate a QML `FormulaField` allowing `-Inf`, `Inf`, `±∞`, `pi`, and R math."""
    v = unwrap_qml(val)
    if isinstance(v, list):
        v = unwrap_qml(v[0]) if v else None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if v is None:
        return float(default)
    s = str(v).strip().replace("\u2212", "-")
    if not s:
        return float(default)
    sl = s.lower()
    if sl in ("inf", "+inf", "infinity", "+infinity", "∞", "+∞"):
        return float("inf")
    if sl in ("-inf", "-infinity", "-∞"):
        return float("-inf")
    if sl == "nan":
        return float("nan")
    try:
        vals = jasp.eval_formula(s)
    except ValueError as exc:
        raise ValueError(f"Invalid expression for '{name}': {s!r} ({exc})") from exc
    if len(vals) != 1:
        raise ValueError(f"Option '{name}' must evaluate to a single number, got {s!r}.")
    return float(vals[0])


def parse_number_csv(expr: Any, name: str = "values") -> list[float]:
    """Parse a comma/semicolon/whitespace-separated list of numbers or R formulas."""
    v = unwrap_qml(expr)
    if isinstance(v, list):
        if len(v) == 1 and isinstance(unwrap_qml(v[0]), str):
            v = unwrap_qml(v[0])
        else:
            out: list[float] = []
            for item in v:
                fv = parse_formula(item, float("nan"), name)
                if not math.isfinite(fv):
                    raise ValueError(f"Option '{name}' must contain finite numbers.")
                out.append(fv)
            return out
    s = str(v or "").strip()
    if not s:
        return []
    parts = [p.strip() for p in re.split(r"[,;]+", s) if p.strip()]
    out = []
    for p in parts:
        vals = jasp.eval_formula(p)
        if len(vals) != 1 or not math.isfinite(float(vals[0])):
            raise ValueError(f"Could not parse '{p}' in '{name}' as a finite number.")
        out.append(float(vals[0]))
    return out


def clean_num(x: float | int | None) -> float | None:
    if x is None:
        return None
    fv = float(x)
    return fv


def clean_int(x: float | int | None) -> int | None:
    if x is None:
        return None
    fv = float(x)
    if not math.isfinite(fv):
        return None
    return int(round(fv))


def make_footnotes(items: Sequence[str | jasp.Footnote | None]) -> list[jasp.Footnote]:
    out: list[jasp.Footnote] = []
    idx = 0
    for item in items:
        if item is None:
            continue
        if isinstance(item, jasp.Footnote):
            out.append(item)
            continue
        text = str(item).strip()
        if text:
            idx += 1
            out.append(jasp.Footnote(id=f"fn_{idx}", text=text))
    return out


def format_num(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "NA"
    fv = float(x)
    if math.isnan(fv):
        return "NaN"
    if math.isinf(fv):
        return "∞" if fv > 0 else "-∞"
    return f"{fv:.{digits}f}".rstrip("0").rstrip(".") if digits > 0 else f"{fv:.0f}"


def format_fixed(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "NA"
    fv = float(x)
    if math.isnan(fv):
        return "NaN"
    if math.isinf(fv):
        return "∞" if fv > 0 else "-∞"
    return f"{fv:.{digits}f}"


def format_prob(p: float | None, digits: int = 3, *, latex: bool = False) -> str:
    """Format probability matching Classic `jaspPower` reports (`< 0.001`, `> 0.999`)."""
    if p is None or not math.isfinite(float(p)):
        return "NA"
    pv = float(p)
    thresh = 10.0 ** (-digits)
    if pv < thresh:
        return f"$< {thresh:.{digits}f}$" if latex else f"< {thresh:.{digits}f}"
    if pv > 1.0 - thresh:
        return f"$> {1.0 - thresh:.{digits}f}$" if latex else f"> {1.0 - thresh:.{digits}f}"
    s = f"{pv:.{digits}f}"
    return f"$= {s}$" if latex else f"= {s}"


def format_prob_bare(p: float | None, digits: int = 3) -> str:
    """Format probability without leading `=` (`< 0.001`, `> 0.999`, `0.800`)."""
    if p is None or not math.isfinite(float(p)):
        return "NA"
    pv = float(p)
    thresh = 10.0 ** (-digits)
    if pv < thresh:
        return f"< {thresh:.{digits}f}"
    if pv > 1.0 - thresh:
        return f"> {1.0 - thresh:.{digits}f}"
    return f"{pv:.{digits}f}"


def format_bf_value(bf: float | None) -> str:
    if bf is None:
        return "NA"
    fv = float(bf)
    if math.isnan(fv):
        return "NaN"
    if math.isinf(fv):
        return "∞" if fv > 0 else "-∞"
    if fv >= 1000.0 or (0.0 < fv < 0.001):
        return f"{fv:.3g}"
    if abs(fv - round(fv)) < 1e-9:
        return str(int(round(fv)))
    return f"{fv:.3g}"


def resolve_jasp_palette(palette: str | None, n: int | None = None) -> list[str]:
    """Resolve a JASP palette name (e.g. `colorblind`, `colorblindAlt`, `viridis`, `ggplot2`, `gray`)."""
    key = (palette or "colorblind").strip().lower()
    if key == "colorblindalt":
        key = "colorblindalt"
    elif key == "grey":
        key = "gray"
    colors = jg.resolve_palette(key)
    if not colors:
        colors = list(jg.JASP_PALETTES["colorblind"])
    if n is not None and n > 0:
        if len(colors) >= n:
            return colors[:n]
        reps = (n + len(colors) - 1) // len(colors)
        return (colors * reps)[:n]
    return colors


def vl_legend(position: str | None, title: str | None = None) -> alt.Legend | None:
    """Convert QML `legendPosition` into a valid Vega-Lite v6 `alt.Legend` (or `None` to hide)."""
    pos = (position or "right").strip()
    if pos == "none":
        return None
    mapping = {
        "right": "right",
        "left": "left",
        "top": "top",
        "bottom": "bottom",
        "rightInside": "top-right",
        "topRight": "top-right",
        "topLeft": "top-left",
        "bottomRight": "bottom-right",
        "bottomLeft": "bottom-left",
    }
    orient = mapping.get(pos, "right")
    return alt.Legend(orient=orient, title=title)


def finite_df(rows: Sequence[dict[str, Any]], numeric_keys: Sequence[str]) -> pl.DataFrame:
    """Build a Polars DataFrame dropping any row where a required numeric field is non-finite."""
    clean_rows: list[dict[str, Any]] = []
    for r in rows:
        ok = True
        for k in numeric_keys:
            v = r.get(k)
            if v is None or (isinstance(v, (int, float)) and not math.isfinite(float(v))):
                ok = False
                break
        if ok:
            clean_rows.append(r)
    return pl.DataFrame(clean_rows)


def filter_finite_xy(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> tuple[list[float], list[float]]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    return xa[mask].tolist(), ya[mask].tolist()
