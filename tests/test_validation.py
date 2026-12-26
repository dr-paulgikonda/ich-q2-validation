"""Each test asserts against a case whose correct answer is known in advance."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import validation as v


def test_perfect_line_passes():
    x = np.repeat([80.0, 90, 100, 110, 120], 3)
    y = 1000.0 * x
    chk = v.linearity(x, y, target_concentration=100.0)
    assert chk.passes
    assert abs(chk.values["slope"] - 1000.0) < 1e-6
    assert abs(chk.values["intercept"]) < 1e-6


def test_curved_response_fails_lack_of_fit():
    x = np.repeat([10.0, 20, 30, 40, 50], 4)
    y = 2.0 * x ** 2 + np.random.default_rng(0).normal(0, 1.0, len(x))
    chk = v.linearity(x, y, target_concentration=30.0,
                      replicates_per_level=4)
    assert chk.values["lack-of-fit p"] < 0.05
    assert not chk.passes


def test_large_intercept_fails_even_with_high_r2():
    x = np.repeat([80.0, 90, 100, 110, 120], 3)
    y = 1000.0 * x + 25_000.0                  # 20% of the target response
    chk = v.linearity(x, y, target_concentration=100.0)
    assert chk.values["r2"] > 0.999            # r2 is perfect
    assert not chk.passes                      # and the method still fails


def test_biased_recovery_is_caught_by_the_confidence_interval():
    spiked = np.repeat([80.0, 100, 120], 3)
    recovered = spiked * 1.04                  # a flat 4% high
    chk = v.accuracy(spiked, recovered)
    assert not chk.passes
    assert chk.values["overall mean %"] > 103


def test_anova_detects_a_day_effect():
    rng = np.random.default_rng(3)
    groups = {"day 1": list(rng.normal(100.0, 0.3, 6)),
              "day 2": list(rng.normal(104.0, 0.3, 6))}
    chk = v.intermediate_precision(groups)
    assert chk.values["ANOVA p"] < 0.01
    assert chk.values["between-group SD"] > chk.values["repeatability SD"]


def test_loq_is_three_times_the_lod():
    chk = v.detection_limits(slope=1000.0, sd_response=5.0)
    assert abs(chk.values["LOQ"] / chk.values["LOD"] - 10.0 / 3.3) < 1e-9


def test_robustness_flags_only_the_fragile_factor():
    design = {"flow": [-1, 1, -1, 1], "pH": [-1, -1, 1, 1]}
    y = [100.0, 100.2, 105.0, 105.2]           # pH matters, flow does not
    chk = v.robustness(design, y)
    assert abs(chk.values["flow"]) < 2.0
    assert abs(chk.values["pH"]) > 2.0
    assert not chk.passes


def test_signal_to_noise_follows_usp_definition():
    assert v.signal_to_noise(peak_height=50.0, noise_amplitude=10.0) == 10.0


def test_summary_reports_failure():
    bad = v.repeatability([100.0, 90.0, 110.0, 95.0, 105.0, 100.0])
    assert not bad.passes
    assert "NOT VALIDATED" in v.summary([bad])


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)
