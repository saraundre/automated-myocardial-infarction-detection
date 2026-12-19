# Myocardial infarction localisation from 12-lead ECG

Given a resting 12-lead ECG, decide which region of the heart an infarction affected, or that there
is none. PTB-XL labels ten outcomes: a normal record and nine infarct territories, named by where
the damage sits, from inferior through anteroseptal to posterior. Detecting that *an* infarction
happened is largely solved. Saying *where* is the harder question and is the one here.

The input is 36 numbers per record, not a waveform: Q-wave amplitude, T-wave amplitude and ST
deviation, each measured on all 12 leads of an averaged beat.

<details>
<summary>The ten labels, what they mean, and how many records each has</summary>

| code | infarct territory | five-region group | records |
|---|---|---|---:|
| NORM | normal ECG, no infarction | NORM | 9,516 |
| IMI | inferior | IMI | 2,321 |
| ASMI | anteroseptal | AMI | 1,879 |
| ILMI | inferolateral | IMI | 392 |
| AMI | anterior | AMI | 289 |
| ALMI | anterolateral | AMI | 164 |
| LMI | lateral | LMI | 132 |
| IPLMI | inferoposterolateral | IMI | 50 |
| IPMI | inferoposterior | IMI | 30 |
| PMI | posterior | PMI | 14 |

14,787 records in total. The right-hand column is why a single accuracy figure says so little
here, and the third is the five-region grouping used further down.

</details>

This repository holds two versions of the same project. Version 1 is graduate research practice
from 2022. Version 2 is a 2026 rebuild of the evaluation, on the same measurements, with the
leakage removed and every record tested once.

> [!WARNING]
> **Version 1 reported 95.21% accuracy. That number is an artefact and should not be cited.** The
> oversampling that balanced the ten classes ran before the train/test split, so 70.1% of the test
> rows are bitwise-identical copies of training rows. Both versions are kept here, unmodified, with
> the analysis that separates them.

You can confirm that in about ten seconds, using nothing but this repository:

```
pip install numpy scipy scikit-learn
python analysis/leakage_proof.py
```

It reads only the four `.npy` arrays version 1 committed in 2022. No PhysioNet download, no
notebook to run, no network, and no `torch`. It prints the duplicate count, the share of test rows that appear
verbatim in training, and the accuracy of a 1-nearest-neighbour lookup on the original split. That
last number is **95.49%**: a lookup table with no training at all scores slightly above what the
network reported.

[The corrected numbers](#the-corrected-numbers) ·
[How well does it localise](#how-well-does-it-localise) ·
[Where the 2022 number came from](#where-the-2022-number-came-from) ·
[Reproduce everything](#reproduce-everything) ·
[Full report](report/REPORT.md)

## The corrected numbers

Leave-one-fold-out over PTB-XL's ten official patient-disjoint folds, 14,787 records from 13,273
patients, every record tested exactly once.

Two configurations, reported together. Both use the GE 12SL feature set and a random forest; they
differ only in the decision rule. Picking whichever row looked better per metric would repeat the
error this repository is about, so both are given in full.

| | natural prior | balanced class weights | baseline |
|---|---:|---:|---|
| Overall accuracy | **82.94%** | 80.46% | 64.35% if you always answer NORM |
| Balanced accuracy | 26.97% | **34.11%** | 10.00% chance across ten classes |
| Macro AUROC | **0.9059** | 0.9036 | 0.500 |
| Within-MI AUROC | 0.8288 | **0.8520** | 0.500 |

Four numbers, not one, because they answer different questions when 64% of the data is a single
class. Overall accuracy is flattered by the NORM majority. Balanced accuracy weights every
territory equally. Within-MI AUROC drops the normal records entirely and asks the real localisation
question: among patients who did have an infarction, does the model rank the correct territory
above the others?

The decision rule is the trade: weighting the classes costs 2.5 points of overall accuracy and buys
7.1 points of balanced accuracy and 2.3 of within-MI AUROC. Neither column is the answer on its own.

The reading: these 36 measurements carry real signal about infarct territory, and ranking is where
it shows. AUROC near 0.91 overall and 0.85 within infarctions is well above chance. Balanced
accuracy in the thirties says that turning the ranking into a ten-way decision is much harder,
mostly because three of the ten territories have fewer than 60 records each in all of PTB-XL:
IPLMI has 50, IPMI has 30 and PMI has 14.

**95.21% and 82.94% are not comparable.** The 2022 test set held roughly equal numbers of all ten
classes, and that balance was manufactured by the duplication. PTB-XL actually holds 14 posterior
infarction records against 9,516 normal ones. The figure that compares against a balanced ten-class
claim is balanced accuracy, 34.11%.

## How well does it localise

A single accuracy figure hides the thing worth knowing, because each way of scoring this task can
be earned by an easier task than it appears to measure. So the rebuild scores three nested
questions and prints each beside what an easier task would earn for free.

| level | the question it asks | 12SL + RF |
|---|---|---:|
| one-vs-rest, all records | can it tell this territory from everything else? | 0.906 macro |
| within infarctions | with the normal records dropped, can it tell this territory from other infarctions? | 0.784 to 0.880 across 9 |
| within anatomical siblings | can it tell this territory from its immediate neighbours in the same region? | **0.606 to 0.846 across 7** |

Seven of the nine infarct territories have anatomical siblings. LMI and PMI have none, so for them
the within-infarction score is already the finest question available.

Level one is flattered badly. Because 64.4% of any rare territory's negatives are normal records, a
model that separates infarction from normal perfectly and localises at chance already scores about
0.82 here. Level three is the question that matters, and it is where the task gets hard: telling
inferior from infero-lateral, or anteroseptal from anterior, runs between 0.61 and 0.85 depending
on the territory.

### A recall of zero is not the same as noise

For the five rare classes that sit inside a larger territory, the ten-way model misses mostly into
that territory. Under the natural prior no IPMI record gets the IPMI label, yet 24 of the 30 are
called IMI, the inferior territory IPMI belongs to. Across those five, 54% to 80% of records land
in the right region while under 17% carry the exact code. Balanced class weights lift both ends:
IPMI then reaches 96.7% within territory.

LMI and PMI behave differently, because each is its own territory with nothing to be absorbed into.
Their records mostly become NORM, 65 of the 132 LMI records among them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="v2_2026/figures/territory_dark.png">
  <img alt="For seven rare infarct classes, the share of records given the exact label against the share landing anywhere in the correct anatomical territory. IPMI goes from 0% exact to 80% within territory, ILMI from 13.5% to 71.9%, ALMI from 16.5% to 64.6%, IPLMI from 0% to 58%, AMI from 1% to 54.3%. LMI and PMI are each their own territory and gain nothing." src="v2_2026/figures/territory_light.png">
</picture>

Read that as a property of the label set and not as localisation skill. The credit is mostly
absorption into whichever class of the territory is largest: 153 of the 289 AMI records are called
ASMI. The figure shows GE 12SL features with a random forest at the natural prior; the rebuild
measures the same thing for all seven rare infarct classes, meaning every one except IMI and ASMI.

### Five regions is the better-posed task

Because IPLMI and IPMI overlap anatomically with IMI and PMI, the ten-way split partly asks a
question about PTB-XL's annotation vocabulary and not about the heart. Grouping the ten statement
codes into five anatomical regions removes that, and it scores better.

| five regions: NORM, IMI, AMI, LMI, PMI | overall | balanced | macro AUROC |
|---|---:|---:|---:|
| 12SL + RF | **86.77%** | 47.70% | 0.9049 |
| UniG + RF, balanced weights | 85.32% | **50.67%** | **0.9105** |

Balanced accuracy of 50.67% against a 20% chance floor, with AUROC 0.9105, is the strongest result
in this repository.

One caveat on the ten-fold protocol, which the rebuild measures and does not ignore. PTB-XL's
canonical protocol tests on folds 9 and 10 only. Testing on all ten buys 14 PMI records instead of
2, and it costs label quality: 3,626 of the 14,787 records (24.5%) were never validated by a human,
every one of them was recorded on a single device, and folds 9 and 10 contain none of them. So
eight of the ten test folds carry labels no human checked, confounded with one recording device.
[`v2_2026/src/label_provenance.py`](v2_2026/src/label_provenance.py) re-scores the same predictions
on validated records only.

## Where the 2022 number came from

Three mechanisms, which compound. [The report](report/REPORT.md) covers each with the code that
shows it.

1. **Order of operations.** `SMOTENC` balanced all ten classes at cell 13 of the preprocessing
   notebook; the train/test split happened at cell 15. Any copy made at 13 could place one instance
   in training and another in test.

2. **What was duplicated.** SMOTENC was applied to record *identifiers*, with the filename column
   declared categorical. A synthetic row therefore inherited a filename that already existed, and
   feature extraction re-read that same recording. The minority classes were padded by re-reading
   whole recordings, which is why the duplicates are exact copies and not interpolated points.

3. **The test set was the validation set.** `fit()` received `validation_data=(X_test, y_test)` and
   ran for 70 epochs, so the held-out set was scored every epoch and the run was watched against
   it.

The strongest single piece of evidence is per-class. Across the ten classes, the accuracy reported
in 2022 tracks how heavily that class was duplicated at **Pearson r = 0.9936** (Spearman rho =
0.944, p = 3.9e-5). The five classes duplicated at 99% or above (ALMI, IPLMI, IPMI, LMI, PMI) all
reported between 99.73% and 100.00%. The three left essentially unduplicated reported 84.07%
(ASMI, 0.3% duplicated), 84.00% (IMI, 0%) and 86.46% (NORM, 0%).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/figures/duplication_vs_accuracy_dark.png">
  <img alt="Per-class accuracy reported in 2022 plotted against the share of that class's test rows appearing verbatim in training. Pearson r is 0.9936." src="analysis/figures/duplication_vs_accuracy_light.png">
</picture>

Holding the model fixed and changing only the split separates duplication from difficulty. One
nearest-neighbour classifier at both ends: the seven duplicated classes fall by 11 to 19 points,
and the three left essentially unduplicated move by +1, +1 and +2. Deduplication is not simply
making the task harder for everybody.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="analysis/figures/reported_vs_honest_dark.png">
  <img alt="Per-class recall of one nearest-neighbour classifier under the original 2022 split against a deduplicated 5-fold split, ordered by how many copies the resampler made. PMI, IPMI, IPLMI, LMI, ALMI, AMI and ILMI drop by 11 to 19 points; ASMI, IMI and NORM rise by 1 to 2." src="analysis/figures/reported_vs_honest_light.png">
</picture>

## What the 2022 network actually computed

Every `Conv1D` in the 2022 model uses `kernel_size=1` and every `MaxPooling1D` uses `pool_size=1`.
A width-1 kernel over a single input channel reads one feature at a time and cannot combine two, so
the eight convolutional layers are a position-wise perceptron applied to each of the 36 features
independently, and all four pooling layers are no-ops. The 2022 report describes those layers as
extracting "spatial features". They do not.

[`v2_2026/src/model_2022.py`](v2_2026/src/model_2022.py) demonstrates this instead of asserting it:
run the file and it permutes the 36 input positions, then checks that the convolutional stack's
output is permuted the same way.

## What the rebuild does differently

| | 2022 | 2026 |
|---|---|---|
| Split unit | beats, after oversampling | patients, PTB-XL official folds |
| Class imbalance | duplicate rows, before splitting | weight the loss, inside training only |
| Transforms | none applied | imputation and scaling, fitted on training rows only |
| Records tested | once per split | every record exactly once |
| Model selection | none; the test set was passed as `validation_data` and watched for 70 epochs | a separate validation fold, with the test fold read once |
| Per-class intervals | none | Clopper-Pearson exact |
| Feature extractors | one, written for the project | three independent programs, cross-checked |

The three extractors matter. GE 12SL, the University of Glasgow algorithm and ECGDeli were written
by unrelated groups, and the rebuild runs all three. Their overall accuracies agree within 0.3
points and their AUROCs within 0.003, so the result is a property of the measurements and not of
one vendor's software.

## Reproduce everything

```
pip install -r requirements.txt

# The leakage, from the 2022 arrays alone. Takes seconds.
python analysis/leakage_proof.py

# What the split change does to a fixed classical model.
python analysis/honest_split.py

# The ten-fold evaluation behind the headline table. This also writes the out-of-fold
# probability arrays into results/, which the next three scripts read, so it has
# to run before them.
python v2_2026/src/evaluate.py --task fine
python v2_2026/src/evaluate.py --task coarse     # the five regions

python v2_2026/src/localisation_levels.py        # the nested AUROCs
python v2_2026/src/label_provenance.py           # the validated-only rescoring
python v2_2026/src/confusion.py
python v2_2026/src/make_figures.py

# The 2022 architecture under each condition. Hours on a CPU. Writes
# results_neural/, kept separate so it cannot be confused with the above.
python v2_2026/src/train_arms.py control
python v2_2026/src/train_arms.py clean
```

Everything but `train_arms.py` and `model_2022.py` runs without `torch`. The feature matrix is
committed, so the evaluation, the nested AUROCs and the confusion analysis run as they stand. Two
steps read the PhysioNet download from a `data/` directory beside this repository, and will stop
without it: `build_features.py`, which builds that matrix, and `label_provenance.py`, which needs
`ptbxl_database.csv` for the human-validation flags.

## Layout

Start with [`report/REPORT.md`](report/REPORT.md) if you want the reasoning rather than the result.
The other three entry points are [`analysis/`](analysis/) for the leakage evidence,
[`v2_2026/`](v2_2026/) for the rebuild and [`v1_2022/`](v1_2022/) for the original.

```
report/REPORT.md        The full write-up: method, rationale, every number, and the limits.

NOTICE.md               Which files belong to PTB-XL and PTB-XL+ rather than to this project,
                        how to cite them, and what the data does and does not contain.

v1_2022/                The original, with three privacy exceptions its README lists in full.
  Code/                 Both notebooks, as submitted.
  committed_arrays/     The four .npy files from 2022. The evidence is in these.
  ptbxl_metadata/       The two PTB-XL CSVs the notebooks read, so labelling can be rerun.
  README_ORIGINAL_2022.md   The original README, kept as written, 95.21% included.

v2_2026/                The rebuild.
  src/model_2022.py     The 2022 architecture ported to PyTorch, layer for layer.
  src/train_arms.py     That architecture trained under three conditions.
  src/evaluate.py       The ten-fold classical evaluation behind the table above.
  src/build_features.py How the feature matrix was assembled, and from where.
  results/              The ten-fold tables: per-class recalls with exact intervals,
                        the five-region grouping, the three nested AUROC levels,
                        and the human-validated-only rescoring.
  results_neural/       Per-epoch training curves for each neural arm.

analysis/               What separates the two versions.
  leakage_proof.py      The ten-second check. Reads only the 2022 arrays.
  honest_split.py       The same classical model under three different splits.
  figures/              Per-class duplication against per-class reported accuracy.
```

## Limits

- The 2022 network's true accuracy cannot be recovered. The model was never saved, no seed was
  recorded, and the training cell carries `execution_count: 59` with a first-epoch training
  accuracy of 0.9975, so the saved log is a continuation of earlier runs of unknown length. It can
  only be rebuilt and retrained, which `train_arms.py` does.
- Beat-level leakage cannot be measured from the committed arrays, because the identifier column
  was deleted before saving. Every corrected number computed from those arrays is an upper bound.
- 82.94% is not claimed to be good. No clinical benchmark is cited, and the ten-class task is partly
  a question about PTB-XL's annotation, so it is not a clinical claim.
- Nothing here tests whether a model reading the raw waveform would do better. These are three
  measurements per lead from an averaged beat.

## Data, licence and citation

PTB-XL and PTB-XL+ are from PhysioNet, both under CC BY 4.0, and the three extraction programs
are independent of this work and of each other. Code and prose here are under the licence in
`LICENSE`, which is MIT. The dataset files and everything derived from them are not: they stay
under CC BY 4.0. [`NOTICE.md`](NOTICE.md) says which files those are, gives the citations the
licence requires, and records exactly what the redistributed metadata contains.

To cite this repository, use [`CITATION.cff`](CITATION.cff), which GitHub also renders as "Cite
this repository" in the sidebar.

The 2022 work was graduate research practice at the School of Computer Science and Engineering,
South China University of Technology, March to June 2022. It was assessed as coursework and was
never submitted for publication, so nothing was retracted or withdrawn.
