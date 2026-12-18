# Version 2, 2026

The same task and the same 36 measurements as version 1, evaluated so that the number means
something. Full reasoning in `../report/REPORT.md`.

## What runs what

| file | what it does | cost |
|---|---|---|
| `src/build_features.py` | Assembles the 14,787 by 36 feature matrix from the PTB-XL+ feature sets, three extractors side by side, with `ecg_id`, `patient_id` and `strat_fold` kept alongside every row. | minutes |
| `src/evaluate.py` | The ten-fold classical evaluation. Three extractors by three decision rules, exact per-class intervals, two AUROCs. This produces the headline table. | minutes |
| `src/model_2022.py` | The 2022 Keras architecture ported to PyTorch layer for layer. Run it directly for a self-check. | seconds |
| `src/train_arms.py` | That architecture trained under three conditions, one change at a time. | hours on CPU |
| `src/confusion.py` | Separates the two reasons a recall can be 0%: the model predicts the class but always on the wrong records, or it never predicts the class at all. Also measures how often a wrong answer at least lands in the right territory. | minutes |
| `src/localisation_levels.py` | Three nested AUROCs, each printed beside the score an easier task would earn for free, so a number can be judged against what it is worth by accident. | minutes |
| `src/label_provenance.py` | What testing on all ten folds costs in label quality, and re-scores the same predictions on human-validated records only. | minutes |
| `src/make_figures.py` | Figures, light and dark. | seconds |

## The protocol, and why each piece is there

Every rule here exists because of a specific thing that went wrong in 2022.

**Split by patient.** PTB-XL ships ten `strat_fold` values that are patient-disjoint. Version 1
split over beats, so beats of one recording could straddle. The code asserts disjointness per fold
and does not trust it.

**Never resample before splitting.** Class imbalance is handled inside the training fold, by
weighting the loss. No copy of any row exists, so none can cross a split. This also keeps epochs
affordable: balancing 11,817 training rows by duplication would grow them to about 76,000.

**Fit transforms on training rows only.** Median imputation and scaling are fitted per training
fold. Fitting on everything would leak the test fold's distribution into training, which is a
smaller version of the mistake being corrected.

**Test every record exactly once.** Leave-one-fold-out over all ten folds, so PMI is scored on all
14 of its recordings and not the 2 a single split would give it.

**Report more than one number.** On a dataset that is 64.35% NORM, overall accuracy, balanced
accuracy and AUROC say different things. Quoting only the first is how 95.21% became misleading.

**Interval on every per-class figure.** Clopper-Pearson exact, because a percentile bootstrap is
degenerate at 0 of 14 and would print a false [0, 0].

## Why three feature extractors

`12sl` (GE, commercial clinical), `unig` (University of Glasgow) and `ecgdeli` (open source) were
written by unrelated groups from the same raw waveforms. Running all three tests the feature
extraction itself: a conclusion that survives three independent programs is a property of the
measurements, not of one vendor's software.

They agree. Overall accuracy spans 0.799 to 0.829 and macro AUROC 0.888 to 0.909. ECGDeli sits
slightly lower, which is expected, since it measures ST elevation where the other two measure ST
deviation.

## Why two AUROCs

One-vs-rest macro AUROC is contaminated by the NORM majority. Because 64% of any infarct class's
negatives are normal records, a model that perfectly separates "any infarction" from "normal" while
localising at chance still scores about 0.82. So within-MI AUROC is computed on non-NORM records
only. It asks the question the project is actually about: among patients who had an infarction,
does the model rank the correct territory above the others?

## Why three decision rules

`1nn` uses no class prior. `rf` uses the natural prior. `rf_bal` uses balanced class weights.

Under argmax with a 64% NORM prior, a 14-record class is almost never predicted at all. That is a
property of the decision threshold and not evidence that the class is inseparable. Reporting only
`rf` would understate the rare territories; reporting only `rf_bal` would understate overall
accuracy. Both appear, always together.

## The neural arms

`train_arms.py` trains the 2022 architecture under three conditions.

| arm | data | what changed | purpose |
|---|---|---|---|
| `control` | the committed 2022 arrays, untouched | nothing | instrument check, passes at the low 90s or above |
| `grouped` | the same arrays, re-split so no feature vector straddles | the split only | attributes the effect to the split |
| `clean` | PTB-XL+ features, patient-disjoint folds | everything fixed | honest estimate |

`control` is not a result. If the port does not reproduce roughly the 2022 regime then the port is
wrong and no other arm can be trusted, and a low corrected number would be indistinguishable from a
bug. The pass rule was fixed before the run and is stored in `arm_control.json`: the low 90s or
above, not 95.21% exactly, because the 2022 run had no recorded seed and its training cell was a
continuation of unknown length.

`clean` runs twice, weighted and unweighted, for the same reason `rf` and `rf_bal` both appear. It
is given every advantage that does not involve looking at the test fold: scaling fitted on training
rows, class weighting, and the stopping epoch chosen on fold 9 with fold 10 read once at the end.
Version 1 had none of these. That makes the comparison conservative, because the clean arm cannot
be accused of having been handicapped.

Output lands in `results_neural/arm_<name>.json`, written after every epoch, so an interrupted run still
leaves a usable training curve.

All four runs finished on 19 December 2026, about 12 hours on 6 CPU threads. Section 5.8 of
[`../report/REPORT.md`](../report/REPORT.md) reads the numbers; the table is here so that it is not
necessary to open the JSON to see them.

| arm | test records | overall | balanced | macro AUROC |
|---|---:|---:|---:|---:|
| `control` | 9,421 | 92.85% | 92.16% | 0.9936 |
| `grouped` | 9,402 | 74.56% | 74.99% | 0.9536 |
| `clean`, class weighted | 1,493 | 49.90% | 24.28% | 0.7480 |
| `clean`, unweighted | 1,493 | 78.43% | 22.91% | 0.8204 |

The port passes: 92.85% is inside the rule, 2.36 points under the 2022 figure, with four known
framework deviations listed in `src/model_2022.py` that were not isolated. Re-splitting the same
arrays so no feature vector straddles, and changing nothing else, costs 18.29 points of overall
accuracy. On the clean split the network is behind the random forest of
[`results/`](results/) on every matched figure.

One limit, stated here so it is not read as an excuse later: the clean test fold holds 2 PMI and 3
IPMI recordings. A per-class recall on 2 records carries no information, and such a cell means "not
measurable here". Per-class figures with intervals come from the ten-fold evaluation, not from
these arms.

## Reproducing

The classical scripts form a chain, and the order matters: `evaluate.py` writes the out-of-fold
probability arrays into `results/`, and four other scripts read them from there.

```
pip install -r ../requirements.txt

python src/model_2022.py                  # self-check on the port, seconds
python src/evaluate.py --task fine        # writes results/results.json AND the oof_proba_*.npy
python src/evaluate.py --task coarse      # the five-region grouping
python src/localisation_levels.py         # needs the oof_proba arrays from the step above
python src/label_provenance.py            # same
python src/confusion.py
python src/make_figures.py

python src/train_arms.py control          # hours; writes results_neural/
```

The committed `results/*.json` are the outputs of that chain, so the tables can be checked without
running anything. The `oof_proba_*.npy` arrays are not committed, because they are derived and
`evaluate.py` regenerates them in minutes; that is why the four scripts above need it to run first.

`features.npz` is committed, so `evaluate.py` runs without a PhysioNet download.
`build_features.py` is included so the matrix can be rebuilt from source if anyone wants to check
it.

Two directories, deliberately separate. `results/` is the classical ten-fold pipeline.
`results_neural/` is the 2022 architecture retrained. Keeping them apart stops one script's output
from silently becoming another's input.
