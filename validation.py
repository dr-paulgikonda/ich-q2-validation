"""
validation.py - the statistics behind an ICH Q2(R2) analytical method
validation report.

Each function returns both the numbers and the verdict against the acceptance
criterion, because a validation report that states a %RSD without stating the
limit it was judged against is not a validation report.

Criteria default to the conventional pharmaceutical limits for an assay of a
drug substance or product. They are arguments, not constants: a cleaning
verification or a trace impurity method is judged differently, and the caller
is expected to say so.

Paul Gikonda
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------------

@dataclass
class Check:
    """One validation parameter: what was measured, the limit, the verdict."""

    parameter: str
    values: dict[str, float] = field(default_factory=dict)
    criteria: dict[str, str] = field(default_factory=dict)
    passes: bool = True
    notes: list[str] = field(default_factory=list)

    def report(self) -> str:
        head = f"{self.parameter}  [{'PASS' if self.passes else 'FAIL'}]"
        lines = [head, "-" * len(head)]
        width = max((len(k) for k in self.values), default=0)
        for k, v in self.values.items():
            crit = self.criteria.get(k, "")
            lines.append(f"  {k:<{width}}  {v:>12.4f}   {crit}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.report()


# ----------------------------------------------------------------------------
# Linearity
# ----------------------------------------------------------------------------

def linearity(concentration, response, min_r2: float = 0.995,
              max_intercept_pct: float = 2.0,
              target_concentration: float | None = None,
              replicates_per_level: int | None = None) -> Check:
    """Least-squares calibration with the checks that make it meaningful.

    ICH asks for at least five concentration levels. A correlation coefficient
    is reported but is deliberately not the deciding statistic: r can exceed
    0.999 on a line that is visibly curved. The residual pattern and the
    y-intercept as a percentage of the response at target concentration are
    what actually show whether the relationship is linear and proportional.
    """
    x = np.asarray(concentration, float)
    y = np.asarray(response, float)
    levels = np.unique(x)

    res = stats.linregress(x, y)
    slope, intercept, r = res.slope, res.intercept, res.rvalue
    fitted = slope * x + intercept
    residuals = y - fitted

    target = target_concentration if target_concentration is not None else float(x.mean())
    response_at_target = slope * target + intercept
    intercept_pct = 100.0 * intercept / response_at_target if response_at_target else float("inf")

    n = len(x)
    dof = n - 2
    s_yx = float(np.sqrt(np.sum(residuals ** 2) / dof))
    sxx = float(np.sum((x - x.mean()) ** 2))
    se_slope = s_yx / np.sqrt(sxx)
    t_crit = stats.t.ppf(0.975, dof)
    slope_ci = (slope - t_crit * se_slope, slope + t_crit * se_slope)
    se_intercept = s_yx * np.sqrt(1.0 / n + x.mean() ** 2 / sxx)
    intercept_ci = (intercept - t_crit * se_intercept,
                    intercept + t_crit * se_intercept)

    chk = Check("Linearity")
    chk.values = {
        "levels": float(len(levels)),
        "n": float(n),
        "slope": slope,
        "intercept": intercept,
        "r": r,
        "r2": r ** 2,
        "residual SD": s_yx,
        "intercept %of target": intercept_pct,
        "slope 95% CI low": slope_ci[0],
        "slope 95% CI high": slope_ci[1],
    }
    chk.criteria = {
        "levels": ">= 5 (ICH Q2)",
        "r2": f">= {min_r2}",
        "intercept %of target": f"|.| <= {max_intercept_pct}%",
        "slope 95% CI low": "CI must exclude zero",
    }

    chk.passes = (len(levels) >= 5
                  and r ** 2 >= min_r2
                  and abs(intercept_pct) <= max_intercept_pct
                  and slope_ci[0] * slope_ci[1] > 0)

    if len(levels) < 5:
        chk.notes.append(f"only {len(levels)} levels; ICH Q2 asks for five")
    if intercept_ci[0] <= 0 <= intercept_ci[1]:
        chk.notes.append("intercept CI includes zero, consistent with "
                         "proportional response")
    else:
        chk.notes.append("intercept differs significantly from zero; check for "
                         "a blank contribution or a matrix effect")

    # Lack-of-fit F test, available only with true replicates per level.
    if replicates_per_level and replicates_per_level > 1 and len(levels) >= 3:
        lof = lack_of_fit(x, y)
        if lof is not None:
            chk.values["lack-of-fit p"] = lof
            chk.criteria["lack-of-fit p"] = "> 0.05 (no curvature)"
            if lof <= 0.05:
                chk.passes = False
                chk.notes.append("significant lack of fit: the relationship is "
                                 "not linear over this range")
    return chk


def lack_of_fit(x, y) -> float | None:
    """F test splitting residual variance into pure error and lack of fit."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    levels = np.unique(x)
    if len(levels) < 3:
        return None
    if not any(np.sum(x == lv) > 1 for lv in levels):
        return None                                  # no true replicates

    res = stats.linregress(x, y)
    fitted = res.slope * x + res.intercept

    ss_pure = 0.0
    df_pure = 0
    ss_lof = 0.0
    for lv in levels:
        mask = x == lv
        yi = y[mask]
        ss_pure += float(np.sum((yi - yi.mean()) ** 2))
        df_pure += len(yi) - 1
        ss_lof += len(yi) * (yi.mean() - fitted[mask][0]) ** 2
    df_lof = len(levels) - 2
    if df_pure == 0 or df_lof <= 0:
        return None
    f = (ss_lof / df_lof) / (ss_pure / df_pure)
    return float(stats.f.sf(f, df_lof, df_pure))


# ----------------------------------------------------------------------------
# Accuracy
# ----------------------------------------------------------------------------

def accuracy(spiked, recovered, low: float = 98.0, high: float = 102.0,
             max_rsd: float = 2.0) -> Check:
    """Per-level recovery from spiked samples.

    ICH Q2 asks for a minimum of nine determinations over three concentration
    levels, three replicates each. Both the mean recovery and the spread at
    each level are judged: a method can average 100% while swinging from 90 to
    110, and that method is not accurate.
    """
    spiked = np.asarray(spiked, float)
    recovered = np.asarray(recovered, float)
    rec = 100.0 * recovered / spiked

    chk = Check("Accuracy (recovery)")
    levels = np.unique(spiked)
    for lv in levels:
        r = rec[spiked == lv]
        chk.values[f"{lv:g} mean %"] = float(r.mean())
        chk.values[f"{lv:g} %RSD"] = float(100.0 * r.std(ddof=1) / r.mean()) if len(r) > 1 else 0.0
        chk.criteria[f"{lv:g} mean %"] = f"{low}-{high}%"
        chk.criteria[f"{lv:g} %RSD"] = f"<= {max_rsd}%"

    chk.values["overall mean %"] = float(rec.mean())
    chk.values["overall %RSD"] = float(100.0 * rec.std(ddof=1) / rec.mean())
    chk.criteria["overall mean %"] = f"{low}-{high}%"

    ci = stats.t.interval(0.95, len(rec) - 1, loc=rec.mean(),
                          scale=stats.sem(rec))
    chk.values["95% CI low"] = float(ci[0])
    chk.values["95% CI high"] = float(ci[1])
    chk.criteria["95% CI low"] = "CI should contain 100%"

    chk.passes = all(
        low <= chk.values[f"{lv:g} mean %"] <= high for lv in levels
    ) and chk.values["overall %RSD"] <= max_rsd

    if len(rec) < 9:
        chk.notes.append(f"{len(rec)} determinations; ICH Q2 asks for nine "
                         "across three levels")
    if not (ci[0] <= 100.0 <= ci[1]):
        chk.notes.append("95% CI excludes 100%: a systematic bias is present "
                         "even if the mean is within limits")
    return chk


# ----------------------------------------------------------------------------
# Precision
# ----------------------------------------------------------------------------

def repeatability(values, max_rsd: float = 2.0) -> Check:
    """Precision within one analyst, one day, one instrument."""
    v = np.asarray(values, float)
    rsd = float(100.0 * v.std(ddof=1) / v.mean())
    chk = Check("Repeatability")
    chk.values = {"n": float(len(v)), "mean": float(v.mean()),
                  "SD": float(v.std(ddof=1)), "%RSD": rsd}
    chk.criteria = {"%RSD": f"<= {max_rsd}%", "n": ">= 6"}
    chk.passes = rsd <= max_rsd and len(v) >= 6
    return chk


def intermediate_precision(groups: dict[str, list[float]],
                           max_rsd: float = 3.0) -> Check:
    """Nested one-way ANOVA across days, analysts or instruments.

    Returns the repeatability SD, the between-group SD, and the combined
    intermediate-precision SD. The between-group component is what matters:
    if it is large relative to repeatability, the method is sensitive to the
    thing that changed, and that belongs in the report.
    """
    names = list(groups)
    arrays = [np.asarray(groups[k], float) for k in names]
    grand = float(np.concatenate(arrays).mean())
    k = len(arrays)
    n_i = np.array([len(a) for a in arrays], float)

    ss_within = float(sum(np.sum((a - a.mean()) ** 2) for a in arrays))
    df_within = float(sum(n_i) - k)
    ms_within = ss_within / df_within

    ss_between = float(sum(len(a) * (a.mean() - grand) ** 2 for a in arrays))
    df_between = k - 1
    ms_between = ss_between / df_between

    f = ms_between / ms_within
    p = float(stats.f.sf(f, df_between, df_within))

    n0 = (float(n_i.sum()) - float((n_i ** 2).sum()) / float(n_i.sum())) / (k - 1)
    var_between = max(0.0, (ms_between - ms_within) / n0)
    sd_r = float(np.sqrt(ms_within))
    sd_between = float(np.sqrt(var_between))
    sd_ip = float(np.sqrt(ms_within + var_between))

    chk = Check("Intermediate precision")
    chk.values = {
        "grand mean": grand,
        "repeatability SD": sd_r,
        "repeatability %RSD": 100.0 * sd_r / grand,
        "between-group SD": sd_between,
        "intermediate SD": sd_ip,
        "intermediate %RSD": 100.0 * sd_ip / grand,
        "ANOVA F": f,
        "ANOVA p": p,
    }
    chk.criteria = {
        "intermediate %RSD": f"<= {max_rsd}%",
        "ANOVA p": "> 0.05 means groups are indistinguishable",
    }
    chk.passes = (100.0 * sd_ip / grand) <= max_rsd
    for name, a in zip(names, arrays):
        chk.values[f"  {name} mean"] = float(a.mean())
    if p <= 0.05:
        chk.notes.append("groups differ significantly; the method is sensitive "
                         "to this factor and the report should say which")
    return chk


# ----------------------------------------------------------------------------
# Detection and quantitation limits
# ----------------------------------------------------------------------------

def detection_limits(slope: float, sd_response: float,
                     basis: str = "residual SD") -> Check:
    """LOD and LOQ by the ICH Q2 slope method: 3.3 sigma/S and 10 sigma/S.

    sigma is the SD of the response. ICH permits the residual SD of the
    regression line, the SD of the y-intercept, or the SD of blank replicates.
    They do not give the same answer, so the one used must be stated, and it is
    recorded here as `basis`.
    """
    lod = 3.3 * sd_response / slope
    loq = 10.0 * sd_response / slope
    chk = Check("LOD and LOQ")
    chk.values = {"slope": slope, "sigma": sd_response, "LOD": lod, "LOQ": loq}
    chk.criteria = {"LOD": "3.3 sigma / S", "LOQ": "10 sigma / S"}
    chk.notes.append(f"sigma taken as the {basis}")
    chk.notes.append("ICH requires the calculated LOQ to be confirmed by "
                     "analysing samples prepared at that concentration")
    return chk


def confirm_loq(values_at_loq, nominal: float, max_rsd: float = 10.0,
                low: float = 80.0, high: float = 120.0) -> Check:
    """The confirmation run ICH asks for: precision and accuracy at the LOQ."""
    v = np.asarray(values_at_loq, float)
    rsd = float(100.0 * v.std(ddof=1) / v.mean())
    rec = float(100.0 * v.mean() / nominal)
    chk = Check("LOQ confirmation")
    chk.values = {"n": float(len(v)), "mean": float(v.mean()),
                  "%RSD": rsd, "recovery %": rec}
    chk.criteria = {"%RSD": f"<= {max_rsd}%", "recovery %": f"{low}-{high}%"}
    chk.passes = rsd <= max_rsd and low <= rec <= high
    return chk


def signal_to_noise(peak_height: float, noise_amplitude: float) -> float:
    """S/N = 2H/h, the USN <621> definition using peak-to-peak noise."""
    return 2.0 * peak_height / noise_amplitude


# ----------------------------------------------------------------------------
# Robustness
# ----------------------------------------------------------------------------

def robustness(design: dict[str, list[float]], response: list[float],
               max_effect_pct: float = 2.0) -> Check:
    """Main effects from a two-level screening design.

    `design` maps each factor to its coded level (-1 / +1) per run. The effect
    of a factor is the mean response at +1 minus the mean at -1, expressed as a
    percentage of the overall mean. A factor whose effect exceeds the limit is
    not robust and its control must be tightened in the method text.
    """
    y = np.asarray(response, float)
    overall = float(y.mean())
    chk = Check("Robustness")
    worst = 0.0
    for factor, levels in design.items():
        lv = np.asarray(levels, float)
        hi = y[lv > 0].mean()
        lo = y[lv < 0].mean()
        effect_pct = 100.0 * (hi - lo) / overall
        chk.values[factor] = float(effect_pct)
        chk.criteria[factor] = f"|effect| <= {max_effect_pct}%"
        worst = max(worst, abs(effect_pct))
        if abs(effect_pct) > max_effect_pct:
            chk.notes.append(f"{factor}: tighten the tolerance stated in the "
                             "method, or justify the wider range")
    chk.values["overall mean"] = overall
    chk.passes = worst <= max_effect_pct
    return chk


# ----------------------------------------------------------------------------
# System suitability
# ----------------------------------------------------------------------------

def system_suitability(areas=None, retention_times=None, tailing=None,
                       plates=None, resolution=None,
                       max_area_rsd: float = 2.0, max_rt_rsd: float = 1.0,
                       max_tailing: float = 2.0, min_plates: float = 2000.0,
                       min_resolution: float = 2.0) -> Check:
    """USP <621> system suitability, checked before any sample is injected."""
    chk = Check("System suitability")
    ok = True
    if areas is not None:
        a = np.asarray(areas, float)
        rsd = float(100.0 * a.std(ddof=1) / a.mean())
        chk.values["area %RSD"] = rsd
        chk.criteria["area %RSD"] = f"<= {max_area_rsd}%"
        ok &= rsd <= max_area_rsd
        if len(a) < 5:
            chk.notes.append("USP <621> asks for five replicate injections "
                             "when the limit is 2.0%")
    if retention_times is not None:
        t = np.asarray(retention_times, float)
        rsd = float(100.0 * t.std(ddof=1) / t.mean())
        chk.values["RT %RSD"] = rsd
        chk.criteria["RT %RSD"] = f"<= {max_rt_rsd}%"
        ok &= rsd <= max_rt_rsd
    if tailing is not None:
        chk.values["tailing"] = float(tailing)
        chk.criteria["tailing"] = f"<= {max_tailing}"
        ok &= tailing <= max_tailing
    if plates is not None:
        chk.values["plates"] = float(plates)
        chk.criteria["plates"] = f">= {min_plates:.0f}"
        ok &= plates >= min_plates
    if resolution is not None:
        chk.values["resolution"] = float(resolution)
        chk.criteria["resolution"] = f">= {min_resolution}"
        ok &= resolution >= min_resolution
    chk.passes = bool(ok)
    return chk


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def summary(checks: list[Check], method: str = "", analyte: str = "") -> str:
    """Assemble the checks into something that can be pasted into a report."""
    out = []
    title = "ANALYTICAL METHOD VALIDATION SUMMARY"
    out.append(title)
    out.append("=" * len(title))
    if method:
        out.append(f"Method : {method}")
    if analyte:
        out.append(f"Analyte: {analyte}")
    out.append(f"Guidance: ICH Q2(R2)")
    out.append("")
    for c in checks:
        out.append(c.report())
        out.append("")
    failed = [c.parameter for c in checks if not c.passes]
    out.append("-" * len(title))
    if failed:
        out.append("OVERALL: NOT VALIDATED")
        out.append("Parameters outside acceptance criteria: " + ", ".join(failed))
    else:
        out.append("OVERALL: all parameters within acceptance criteria")
    return "\n".join(out)
