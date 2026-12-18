# What separates the two versions

Three scripts. The first is the one to run if you only run one.

## `leakage_proof.py`

```
python analysis/leakage_proof.py
```

Takes about 8 seconds. Reads only the four `.npy` files version 1 committed in 2022, which are in
`../v1_2022/committed_arrays/`. No PhysioNet download, no notebook execution, no network.

That self-containment is the point. Every claim this repository makes about leakage is computed
from bytes that were committed in 2022, before anyone knew to look at them, so a reader who
distrusts the conclusions can recompute them from the same evidence.

What it prints:

| | measured |
|---|---|
| Total rows | 37,685 |
| Distinct feature vectors | 14,611, so 38.8% unique |
| Rows belonging to some duplicate group | 27,018, so 71.7% |
| Test rows bitwise identical to a training row | 6,607 of 9,421, **70.1%** |
| Most-repeated single vector | 120 times |
| Duplicate groups carrying more than one label | **0** |
| 1-nearest-neighbour lookup on the original split | **95.49%** |
| Reported in 2022 for the CNN and Bi-LSTM | 95.21% |

Two of those rows deserve a note.

**Zero conflicting labels** is a control, not a nicety. If duplicate groups had carried different
labels, the duplication could have been an artefact of two genuinely distinct recordings colliding
in feature space. They do not. Every group of identical vectors carries one label, which is what
re-reading the same recording produces.

**The 1-NN result** is the whole argument in one number. A lookup table with no training scores
0.28 points above what the network reported. No interval is put on that gap, because the usual
binomial interval assumes independent test rows and 6,607 of them are copies.

It also writes `duplication_rates.json`, which `make_figure.py` consumes.

## `honest_split.py`

The same classical models under three conditions, holding the model fixed and varying only the
split:

| | |
|---|---|
| **A** original | train on `XTrain`, test on `XTest`, exactly as committed |
| **B** grouped | 5-fold stratified group CV, grouped by distinct feature vector, so no copy straddles |
| **C** deduplicated | one row per distinct vector (14,611 of 37,685), 5-fold stratified CV |

C is the honest one. B keeps the original's class balance, so it isolates the split while still
scoring each class on rows that repeat within a fold.

**Neither removes beat-level leakage.** Up to 16 beats were taken per recording, and sibling beats
are distinct vectors, so grouping by vector cannot catch them. The committed arrays carry no
`ecg_id` or `patient_id`, because `np.delete` removed the identifier column before saving, so this
residual is not measurable from them at all. Every number from this script is therefore an upper
bound, and is labelled as one wherever it appears.

Results in `results.json`.

## `make_figure.py`

Regenerates both figures, in light and dark variants.

`duplication_vs_accuracy_*.png` is the load-bearing one: per-class accuracy as reported in 2022,
against the share of that class's test rows that appear verbatim in training. **Pearson r = 0.9936,
Spearman rho = 0.944, p = 3.9e-5, n = 10.**

Read with the per-class table that `leakage_proof.py` prints:

| class | duplicated | distinct vectors | reported 2022 |
|---|---:|---:|---:|
| PMI | 100.0% | 70 | 100.00% |
| IPLMI | 100.0% | 181 | 100.00% |
| IPMI | 99.9% | 112 | 99.87% |
| LMI | 99.8% | 605 | 100.00% |
| ALMI | 99.0% | 765 | 99.73% |
| AMI | 92.3% | 1,083 | 97.63% |
| ILMI | 81.6% | 1,604 | 96.25% |
| ASMI | 0.3% | 3,184 | 84.07% |
| IMI | 0.0% | 3,876 | 84.00% |
| NORM | 0.0% | 3,131 | 86.46% |

The classes sort almost perfectly by duplication, and the reported accuracies sort with them. PMI
reported 100.00% on what the beats of at most 14 recordings can support.

One caution on reading the correlation. Duplication is confounded with class size in these arrays,
because the classes that were up-sampled are exactly the rare ones. So the correlation bounds the
effect without fully isolating it. The asymmetry is still informative: under deduplication the
seven duplicated classes fall by 11 to 19 points while the three without duplication move by +1,
+1 and +2, so deduplication is not simply making the task uniformly harder for everyone.
