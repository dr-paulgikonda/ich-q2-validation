"""
A complete ICH Q2(R2) validation of an HPLC assay, from calibration through to
the signed summary.

The data are simulated from a method with known properties so that every
statistic has a correct answer to be judged against. Replace each array with
your own worksheet values and nothing else changes.

    python examples/validate_assay.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import validation as v

rng = np.random.default_rng(42)

TARGET = 100.0          # % of label claim
SLOPE = 25400.0         # area units per % label claim
NOISE = 2600.0          # residual SD of the detector response


def main() -> None:
    checks = []

    # -- Linearity: five levels, 80 to 120% of target, triplicate -------------
    levels = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    conc = np.repeat(levels, 3)
    area = SLOPE * conc + 1800.0 + rng.normal(0, NOISE, len(conc))
    lin = v.linearity(conc, area, target_concentration=TARGET,
                      replicates_per_level=3)
    checks.append(lin)

    # -- Accuracy: three levels, three replicates each -------------------------
    spiked = np.repeat([80.0, 100.0, 120.0], 3)
    recovered = spiked * rng.normal(1.002, 0.006, len(spiked))
    checks.append(v.accuracy(spiked, recovered))

    # -- Repeatability: six determinations at target ---------------------------
    reps = rng.normal(99.8, 0.55, 6)
    checks.append(v.repeatability(reps))

    # -- Intermediate precision: two analysts, two days ------------------------
    groups = {
        "analyst A day 1": list(rng.normal(99.8, 0.55, 6)),
        "analyst A day 2": list(rng.normal(100.1, 0.55, 6)),
        "analyst B day 1": list(rng.normal(99.5, 0.60, 6)),
        "analyst B day 2": list(rng.normal(99.9, 0.60, 6)),
    }
    checks.append(v.intermediate_precision(groups))

    # -- LOD and LOQ from the calibration line ---------------------------------
    sigma = lin.values["residual SD"]
    slope = lin.values["slope"]
    lim = v.detection_limits(slope, sigma, basis="residual SD of the "
                                                 "regression line")
    checks.append(lim)

    # Confirm the LOQ by analysing six samples prepared at that level.
    loq = lim.values["LOQ"]
    at_loq = rng.normal(loq * 1.01, loq * 0.045, 6)
    checks.append(v.confirm_loq(at_loq, nominal=loq))

    # -- Robustness: a 2^(4-1) fractional factorial ----------------------------
    design = {
        "flow rate +/- 0.1 mL/min":   [-1, 1, -1, 1, -1, 1, -1, 1],
        "column temp +/- 2 C":        [-1, -1, 1, 1, -1, -1, 1, 1],
        "organic +/- 2%":             [-1, -1, -1, -1, 1, 1, 1, 1],
        "mobile phase pH +/- 0.2":    [-1, 1, 1, -1, 1, -1, -1, 1],
    }
    base = 100.0
    runs = []
    for i in range(8):
        y = base
        y += 0.35 * design["flow rate +/- 0.1 mL/min"][i]
        y += 0.20 * design["column temp +/- 2 C"][i]
        y += 2.60 * design["organic +/- 2%"][i]        # the fragile factor
        y += 0.15 * design["mobile phase pH +/- 0.2"][i]
        runs.append(y + rng.normal(0, 0.12))
    checks.append(v.robustness(design, runs))

    # -- System suitability ----------------------------------------------------
    checks.append(v.system_suitability(
        areas=rng.normal(2_540_000, 11_000, 6),
        retention_times=rng.normal(6.42, 0.015, 6),
        tailing=1.18, plates=8450, resolution=3.1))

    print(v.summary(checks,
                    method="HPLC-UV assay, C18, 25 cm, 254 nm",
                    analyte="Chloroquine phosphate tablets"))


if __name__ == "__main__":
    main()
