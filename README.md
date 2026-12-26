# ich-q2-validation

The statistics behind an ICH Q2(R2) analytical method validation report, with
the acceptance criterion attached to every number.

A validation report that states a %RSD without stating the limit it was judged
against is not a validation report. Every function here returns the measured
value, the criterion, and the verdict, and the summary refuses to sign off a
method with any parameter outside its limits.

## Install

```
git clone https://github.com/dr-paulgikonda/ich-q2-validation
cd ich-q2-validation
pip install numpy scipy
```

## Use

```python
import validation as v

checks = [
    v.linearity(concentration, area, target_concentration=100.0,
                replicates_per_level=3),
    v.accuracy(spiked, recovered),
    v.repeatability(six_determinations),
    v.intermediate_precision({"analyst A": [...], "analyst B": [...]}),
    v.detection_limits(slope, residual_sd),
    v.robustness(design, response),
    v.system_suitability(areas=..., tailing=1.2, plates=8450, resolution=3.1),
]

print(v.summary(checks, method="HPLC-UV assay", analyte="Chloroquine tablets"))
```

Run the worked example:

```
python examples/validate_assay.py
```

It validates a simulated HPLC-UV assay end to end and produces a report that
**fails** — the 2% organic modifier variation shifts the result by 5.3%, so
the method is not robust at the tolerance written into it. A validation example
where everything passes teaches nothing.

## What is covered

| ICH Q2 parameter | Function | What it computes |
|---|---|---|
| Linearity | `linearity` | Regression, 95% CI on slope and intercept, intercept as % of target response, lack-of-fit F test |
| Accuracy | `accuracy` | Per-level and overall recovery, %RSD, 95% CI on the mean |
| Repeatability | `repeatability` | %RSD with the n ≥ 6 check |
| Intermediate precision | `intermediate_precision` | Nested one-way ANOVA: repeatability SD, between-group SD, combined SD |
| LOD / LOQ | `detection_limits`, `confirm_loq`, `signal_to_noise` | 3.3σ/S and 10σ/S, plus the confirmation run ICH requires |
| Robustness | `robustness` | Main effects from a two-level screening design |
| System suitability | `system_suitability` | USP ⟨621⟩ area and RT %RSD, tailing, plate count, resolution |

## Three things this does that a spreadsheet usually does not

**A correlation coefficient does not decide linearity.** r can exceed 0.999 on
a response that is visibly curved. `linearity` reports r², but judges on the
intercept as a percentage of the response at target concentration and, where
true replicates exist, on a lack-of-fit F test that separates pure error from
curvature. `test_large_intercept_fails_even_with_high_r2` is exactly this case:
r² of 0.9999, and the method still fails.

**A mean recovery of 100% can hide a bias.** `accuracy` returns the 95%
confidence interval on mean recovery and flags it when the interval excludes
100%, which catches a systematic offset that the mean alone passes.

**Precision needs the variance decomposed, not just pooled.** Running six
samples across two analysts and two days and reporting one %RSD mixes
repeatability with the between-group effect. `intermediate_precision` runs the
nested ANOVA and reports both components separately, so a method that is
sensitive to the analyst says so in the report rather than hiding inside an
inflated pooled SD.

## Acceptance criteria

The defaults are the conventional limits for an assay of a drug substance or
product: 98–102% recovery, ≤ 2% RSD, r² ≥ 0.995, intercept within 2% of the
target response. **They are arguments, not constants.** A cleaning verification,
a dissolution method or a trace impurity determination is judged differently:

```python
v.accuracy(spiked, recovered, low=70.0, high=130.0, max_rsd=15.0)
```

The limits that apply to your method come from your specification and your
regulatory filing, not from this library's defaults.

## Tests

```
python tests/test_validation.py
```

Nine tests, each built around a case with a known correct answer: a perfect
line, a quadratic response, a flat 4% recovery bias, a genuine day effect, a
design where one factor matters and the other does not.

## Scope

Statistics only. Sample preparation, chromatographic conditions, specificity
against known degradants, forced degradation and the stability-indicating
argument are method development work and belong in the protocol, not in a
library. This computes what the protocol asks for once the data are in hand.

## Licence

MIT.
