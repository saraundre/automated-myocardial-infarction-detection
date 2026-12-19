# Localising myocardial infarction from 12-lead ECG: two versions of one project

A technical report covering both versions in this repository: the 2022 original and the 2026
rebuild. It is written so that someone opening the repository years from now can follow why each
decision was made, and not only what the code does.

Sara Sajid Undre. Report dated 18 December 2026.

---

## 1. What the project does

Given a 12-lead resting ECG, decide which region of the heart muscle an infarction affected, or
that there is none. PTB-XL labels ten such outcomes: a normal record (NORM) and nine infarct
territories (IMI, ASMI, ILMI, AMI, ALMI, LMI, IPLMI, IPMI, PMI). Detecting that *an* infarction
happened is a two-class problem and is largely solved. Saying *where* is the harder question and is
the one here.

Both versions read the same three quantities per lead, giving 36 numbers. They do not read them the
same way, and the difference matters enough to state up front:

- **2022** measured them per BEAT, on each lead filtered with a second-order Butterworth at 0.5 Hz
  and 40 Hz corners, keeping up to 16 beats per recording. One recording produced up to 16 rows.
- **2026** uses the PTB-XL+ reference extractions, which are one row per RECORDING, from the
  averaged beat.

So the accurate description is "the same 36 quantities, a different extractor and a different
unit", and not "the same features". The ST feature in particular is not an identical measurement:
2022 computed it as the detrended signal at QRS onset minus the signal at QRS offset, while 12SL
reports its own ST amplitude and ECGDeli reports ST elevation.

| | Q wave amplitude | T wave amplitude | ST segment |
|---|---|---|---|
| per lead | yes | yes | yes |
| leads | I, II, III, aVR, aVL, aVF, V1 to V6 | same | same |

Those three are the measurements a cardiologist reads for infarct localisation, so the feature
design was never the weak part of the 2022 work and is kept unchanged in the rebuild.

## 2. Summary

The 2022 version reported 95.21% accuracy. That number is not reproducible and should not be
cited. The rebuild measures the same task on the same measurements with the leakage removed.

| | 2022 | 2026 rebuild |
|---|---|---|
| Records | 37,685 rows, 14,611 distinct | 14,787 records, 13,273 patients |
| Split unit | beats, after oversampling | patients, PTB-XL official folds |
| Test rows identical to a training row | **70.1%** | 0 |
| Every record tested once | no | yes |
| Per-class intervals | none | Clopper-Pearson exact |

Scores, with the rebuild shown as the two configurations it reports together. Both are 12SL
features with a random forest, differing only in the decision rule. Quoting the better cell of each
row would be the same error this report is about, so both columns are given.

| | 2022 | rebuild, natural prior | rebuild, balanced weights |
|---|---:|---:|---:|
| Overall accuracy | 95.21% | **82.94%** | 80.46% |
| Balanced accuracy | not reported | 26.97% | **34.11%** |
| Macro AUROC | not reported | **0.9059** | 0.9036 |
| Within-MI AUROC | not reported | 0.8288 | **0.8520** |

The two accuracy figures are not comparable, and the report returns to this in section 6 below. The 2022
test set had been made nearly balanced across ten classes by the duplication itself, so 95.21% was
measured against a 10% chance baseline. The rebuild's test set carries the real prior, 64.35% NORM,
so its 82.94% is measured against a 64.35% baseline. The quantity that compares against a balanced
ten-class claim is balanced accuracy, and that is 34.11%.

The honest reading of the rebuild: these 36 measurements carry real signal about infarct territory,
and it shows most clearly in ranking. Macro AUROC 0.9059 and within-MI AUROC 0.8520 are well above
the 0.500 floor, and within-MI AUROC is the strict test, since it discards the normal records that
flatter a one-vs-rest average. Turning that ranking into a ten-way decision is the harder step:
balanced accuracy of 34.11% against a 10% floor is three times chance and nowhere near a usable
classifier. Three of the ten territories have fewer than 60 records in all of PTB-XL, which bounds
what any method can show on them.

The 2022 network was also rebuilt and retrained, in section 5.8. On the committed 2022 arrays it
reproduces the old regime at 92.85% overall accuracy. Re-splitting those same arrays so that
identical feature vectors cannot sit on both sides, and changing nothing else, drops it to 74.56%.
Trained on the clean patient-disjoint split it reaches 78.43% overall at 22.91% balanced accuracy,
behind the random forest on every figure in the table above.

## 3. The 2022 version

Code in [`../v1_2022/Code/`](../v1_2022/Code/), unmodified. The original report and README are
beside it.

### 3.1 Labels

Records were selected by reading the *first* key of PTB-XL's `scp_codes` dictionary and keeping it
if it ended in `MI` or equalled `NORM`. That has two consequences worth recording, because they
carry forward into the rebuild for comparability:

- A record whose first key is NORM but which also carries an MI code is read as NORM.
- The ten classes are PTB-XL statement codes, not an anatomical partition agreed in advance. IPLMI
  and IPMI overlap anatomically with IMI and PMI.

Neither is wrong, but both mean the ten-way task is partly a question about PTB-XL's annotation
and not purely about the heart.

### 3.2 Feature extraction

Each record was band-pass filtered, beats were detected, and the 36 measurements were taken per
beat. Up to 16 beats were kept per record. This matters: the unit that reached the model is a
**beat**, while the unit a clinician diagnoses is a **recording**, and the unit that must not
straddle a split is a **patient**. The 2022 pipeline tracked only the first.

### 3.3 The architecture, and what it computes

Defined in cell 6 of `FR_MI_Localization.ipynb` and reproduced verbatim in
[`../v2_2026/src/model_2022.py`](../v2_2026/src/model_2022.py). Composition: eight `Conv1D`, four
`MaxPooling1D`, three `Bidirectional(LSTM)`, two `Dense(256)` with batch normalisation, and a
`Dense(10)` softmax. Roughly 4.81 million parameters.

Two properties of it are not what the 2022 report describes, and both are checkable in seconds.

**Every convolution has `kernel_size=1`.** A width-1 kernel reads one position at a time. With a
single input channel it cannot combine two of the 36 features, and stacking eight such layers does
not change that: the stack is a position-wise multi-layer perceptron, the same small network
applied independently to each feature slot. The 2022 report calls these layers an extractor of
"spatial features". They do not extract anything spatial. `model_2022.py` demonstrates this rather
than asserting it, by permuting the 36 input positions and checking that the convolutional stack's
output is permuted the same way. It is.

**Every pooling layer has `pool_size=1`.** The maximum of one element is that element, so all four
are no-ops. They are kept in the port, as `nn.Identity`, so the port stays a faithful copy.

The first operation in the network that mixes information across features is therefore the first
bidirectional LSTM, which reads the 36 slots as a sequence. This also means the **order** of the 36
features is part of the model. The rebuild asserts that order instead of assuming it.

A third property is worth flagging for anyone reading the training curves. The Keras `l2(0.01)`
regulariser was attached to the two `Dense(256)` layers. The first has 9216 inputs, so at
initialisation the penalty term is near 7.5 while cross-entropy at chance is ln(10) = 2.30. About
three quarters of the starting objective is the penalty, and early epochs are spent shrinking the
dense head.

### 3.4 What was reported

95.21% overall accuracy, with per-class accuracies from 84.00% (IMI) to 100.00% (PMI, IPLMI, LMI).

## 4. Why that number is wrong

Three mechanisms, which compound. The first is the one that matters most.

### 4.1 Oversampling ran before the split

In `FR_datapreprocessing.ipynb` the order is:

```
cell 13   gamma0, gamma1 = balance_dataset(beta0, beta1)    # SMOTENC, all classes to ~1000
cell 15   records_tt_split(gamma0, gamma1)                  # StratifiedKFold, 75/25
```

Balancing before splitting is the error. Any copy made at cell 13 can place one instance in train
and another in test, and the model is then asked to recognise a record it has already seen.

### 4.2 What SMOTENC actually duplicated

This is more specific than "oversampling", and the specificity matters because it explains why the
duplicates are *exact*.

```python
smote_nc = SMOTENC(categorical_features=[1], random_state=0)
X_res, Y_del = smote_nc.fit_resample(X, Y)
X_del = np.delete(X_res, 0, 1)      # drops the interpolated ecg_id
```

The array passed in held two columns: `ecg_id`, left continuous, and `filename_hr`, declared
categorical. SMOTE-NC interpolates continuous columns and gives a categorical column the majority
value among a sample's nearest neighbours. So a synthetic row received an interpolated `ecg_id`,
which is meaningless because an identifier halfway between two records points at no record, beside
a `filename_hr` that is necessarily a path that already existed. `np.delete` then removed the
interpolated column.

What reached feature extraction was a column of real file paths, and extraction re-read the
waveform at each. The minority classes were padded by **re-reading whole recordings**. Beat
extraction is deterministic, so a re-read recording yields bitwise-identical feature vectors.

### 4.3 Beats from one recording were split apart

Independently of the duplication, up to 16 beats were taken per record and the split was computed
over beats. Sibling beats of one recording are distinct vectors, so grouping by identical vector
does not catch them. This residual cannot be measured from the committed arrays at all, because
`np.delete` removed the identifier column, so no row can be traced back to its recording or
patient. Every corrected number computed from those arrays is therefore an upper bound.

### 4.4 The test set was also the validation set

```python
model.fit(x=X_train, y=y_train, validation_data=(X_test, y_test), batch_size=128, epochs=70)
```

The held-out set was scored every epoch and the run was watched against it, so it was not held out
in any meaningful sense. The cell carries `execution_count: 59`, and its saved output opens at
`Epoch 1/70 ... accuracy: 0.9975 - val_accuracy: 0.9414`. A fresh network does not reach 0.9975
training accuracy in its first epoch. Keras continues training an already-fitted model, so the
saved log is a continuation of earlier runs, not a fresh start. The number of epochs actually
trained is unknown.

### 4.5 How much duplication, and what it bought

Measured by [`../analysis/leakage_proof.py`](../analysis/leakage_proof.py), which reads only the
four committed `.npy` files.

| | |
|---|---|
| Total rows | 37,685 |
| Distinct feature vectors | 14,611 |
| Test rows bitwise identical to a training row | 6,607 of 9,421, **70.1%** |
| Most-repeated single vector | appears 120 times |
| Duplicate groups carrying more than one label | 0 |
| 1-nearest-neighbour lookup on the original split | **95.49%** |
| The CNN and Bi-LSTM, as reported | 95.21% |

A lookup table with no training scores slightly higher than the network. The gap is 26 predictions
out of 9,421 and no interval is put on it, because the usual binomial interval assumes independent
test rows and 6,607 of them are copies. Treat the two as indistinguishable.

Splitting that 95.49% by whether a test row was duplicated:

- on the 6,607 rows that also appear in training: **100.00%**
- on the 2,814 that do not: **84.90%**

The second figure is tempting to read as the honest ten-class number and it is not. The rows that
escaped duplication are overwhelmingly the three classes that were never up-sampled: ASMI, IMI and
NORM supply 2,547 of the 2,814, or 90.5%. PMI and IPLMI contribute none, IPMI one, LMI two. It is
close to a three-class score.

Per class, the accuracy reported in 2022 tracks how heavily that class was duplicated, with
**Pearson r = 0.9936** and Spearman rho = 0.944 (p = 3.9e-5, n = 10 classes). The five classes
duplicated at 99% or above (ALMI, IPLMI, IPMI, LMI, PMI) all reported between 99.73% and 100.00%.
The three left essentially unduplicated reported 84.07% (ASMI, 0.3% duplicated), 84.00% (IMI, 0%)
and 86.46% (NORM, 0%).

That correlation is the central evidence. It says the per-class scores were a measurement of the
resampling, not of the heart.

## 5. The 2026 rebuild

Code in [`../v2_2026/src/`](../v2_2026/src/).

### 5.1 Design rules

Each rule below exists because of a specific failure above.

1. **Split by patient, not by beat or record.** PTB-XL ships ten official `strat_fold` values that
   are patient-disjoint. The rebuild uses them and asserts the disjointness per fold instead of
   trusting it.
2. **Never resample before splitting.** Class imbalance is handled inside the training fold only,
   and by weighting the loss, not by duplicating rows, so no copy can exist to cross a
   split.
3. **Fit every transform on training rows only.** Imputation and scaling are fitted per training
   fold.
4. **Test every record exactly once.** Leave-one-fold-out over all ten folds, so the rarest class
   is scored on all 14 of its recordings, not the 2 a single split would give it.
5. **Report more than one number.** Overall accuracy, balanced accuracy and AUROC answer different
   questions on a 64% NORM dataset, and quoting only the first is how 95.21% became misleading.
6. **Put an interval on every per-class figure.** Clopper-Pearson exact, because a percentile
   bootstrap is degenerate at 0 of 14 and would print a false [0, 0].

### 5.2 Features

The rebuild does not re-derive the 36 measurements with new code. It uses the feature sets PTB-XL+
publishes, which were produced by three independent programs:

| set | source | notes |
|---|---|---|
| `12sl` | GE 12SL, a commercial clinical algorithm | used for the headline |
| `unig` | University of Glasgow algorithm | independent second opinion |
| `ecgdeli` | ECGDeli, open source | ST measured as elevation, so not identical |

Running all three is a check on the feature extraction itself: a conclusion that holds under three
unrelated extractors is not an artefact of one. Each supplies the same 36 measurements in the same
order as 2022, which `train_arms.py` asserts.

### 5.3 Protocol

14,787 records from 13,273 patients. Leave-one-fold-out over the ten official folds. Within each
fold, median imputation and scaling fitted on the training rows. Three decision rules, because the
rule matters as much as the features when one class is 64% of the data:

- `1nn`, which uses no class prior at all
- `rf`, a random forest under the natural prior
- `rf_bal`, the same with `class_weight="balanced"`

Under argmax with a 64% NORM prior, a 14-record class is almost never predicted. That is a property
of the decision threshold and not evidence that the class is inseparable, which is why `rf_bal` is
reported beside `rf` and why AUROC is reported at all.

Two AUROCs appear, and the difference between them is the point. One-vs-rest macro AUROC is
contaminated by the NORM majority, since 64% of any MI class's negatives are normal records: a
model that separates "any infarction" from "normal" perfectly while localising at chance still
scores about 0.82. So **within-MI AUROC** is also reported, computed on non-NORM records only. It
asks the actual localisation question: among patients who had an infarction, does the score rank
the correct territory above the others?

### 5.4 Results, leave-one-fold-out

Full tables in [`../v2_2026/results/results.json`](../v2_2026/results/results.json).

| features | rule | overall | balanced | macro AUROC | within-MI AUROC |
|---|---|---:|---:|---:|---:|
| majority baseline | predicts NORM | 0.6435 | 0.1000 | 0.500 | n/a |
| 12sl | 1nn | 0.7541 | 0.2791 | | |
| **12sl** | **rf** | **0.8294** | 0.2697 | **0.9059** | 0.8288 |
| 12sl | rf_bal | 0.8046 | **0.3411** | 0.9036 | 0.8520 |
| unig | 1nn | 0.7507 | 0.2717 | | |
| unig | rf | 0.8272 | 0.2602 | 0.9071 | 0.8312 |
| unig | rf_bal | 0.8030 | 0.3257 | 0.9088 | **0.8559** |
| ecgdeli | 1nn | 0.6993 | 0.2240 | | |
| ecgdeli | rf | 0.7990 | 0.2320 | 0.8879 | 0.7941 |
| ecgdeli | rf_bal | 0.7760 | 0.2861 | 0.9045 | 0.8520 |

The three extractors agree. 12SL and UniG are within 0.3 points of each other on overall accuracy
and within 0.003 on AUROC, and ECGDeli sits slightly lower, which is expected because it measures
ST elevation rather than the same ST deviation. A result that survives three unrelated extraction
programs is a property of the measurements, not of one vendor's software.

### 5.5 Three nested questions, because each score can be earned by an easier task

A single AUROC hides which question was actually answered. The rebuild scores three levels and
prints each beside what an easier task would earn for free. Computed by
`localisation_levels.py` and `label_provenance.py`, for 12SL with the random forest.

| class | n | siblings | within-MI AUROC | finest level | finest AUROC |
|---|---:|---:|---:|---|---:|
| IMI | 2,321 | 3 | 0.8299 | siblings | 0.6055 |
| ASMI | 1,879 | 2 | 0.8713 | siblings | 0.6894 |
| ILMI | 392 | 3 | 0.8280 | siblings | 0.7751 |
| AMI | 289 | 2 | 0.7835 | siblings | 0.6720 |
| ALMI | 164 | 2 | 0.8798 | siblings | 0.8463 |
| LMI | 132 | 0 | 0.8544 | within-MI, no siblings | 0.8544 |
| IPLMI | 50 | 3 | 0.8054 | siblings | 0.7899 |
| IPMI | 30 | 3 | 0.7948 | siblings | 0.7460 |
| PMI | 14 | 0 | 0.8123 | within-MI, no siblings | 0.8123 |

Reading down the levels:

1. **One-vs-rest over all records** gives macro 0.9059. It is contaminated: 64.4% of any rare
   territory's negatives are normal records, so a model that separates infarction from normal
   perfectly and localises at chance already scores about 0.82.
2. **Within-MI**, computed on the 5,271 non-NORM records, gives 0.7835 to 0.8798 across the nine
   territories. The NORM contamination is gone, but for a territory with a parent region the score
   is still helped by easy comparisons: roughly half of IPMI's within-MI negatives are
   anterior-territory records.
3. **Within anatomical siblings** is the real localisation question, and it is where the task gets
   hard. Seven of the nine territories have siblings, and their scores run 0.6055 to 0.8463.
   Telling inferior from its three inferior-group siblings is the hardest at 0.6055.

The honest summary of this project's localisation ability is that third column, not the first.

### 5.6 The five-region grouping, which is the better-posed task

The ten classes are PTB-XL statement codes, and IPLMI and IPMI overlap anatomically with IMI and
PMI. Grouping into five anatomical regions asks a cleaner question, and scores better.

| features | rule | overall | balanced | macro AUROC |
|---|---|---:|---:|---:|
| majority baseline | predicts NORM | 0.6435 | 0.2000 | 0.500 |
| **12sl** | **rf** | **0.8677** | 0.4770 | 0.9049 |
| 12sl | rf_bal | 0.8564 | 0.4974 | 0.9080 |
| unig | rf | 0.8647 | 0.4727 | 0.9042 |
| **unig** | **rf_bal** | 0.8532 | **0.5067** | **0.9105** |
| ecgdeli | rf | 0.8343 | 0.4426 | 0.8843 |
| ecgdeli | rf_bal | 0.8247 | 0.4671 | 0.8934 |

Balanced accuracy of 0.5067 against a 0.2000 floor, with macro AUROC 0.9105, is the strongest
honest result in this project. It is reported as a differently-posed question and not as an
improvement on the ten-way number, because collapsing classes makes any task easier and a reader
should not be invited to compare the two directly.

### 5.7 What the ten-fold protocol costs

Testing on all ten folds buys 14 PMI records instead of 2. It also has a price, and the rebuild
measures it instead of leaving it unstated.

PTB-XL's canonical protocol tests on folds 9 and 10 only. Of the 14,787 records here, **3,626
(24.5%) were never validated by a human, every one of them was recorded on a single device, and
folds 9 and 10 contain none of them.** So eight of the ten test folds carry labels no human
checked, and that gap is confounded with one recording device.

`label_provenance.py` re-scores the same out-of-fold predictions on the 11,161 validated records
only, so the cost of the choice can be read rather than argued about. The ten-fold protocol is
still the right call for a task whose rarest class has 14 examples, but it is a trade and not a
free improvement.

### 5.8 The same architecture under a fixed split

The tables above use classical models. They establish what the 36 measurements support, but they
cannot say what the 2022 *network* scores once the split is fixed, and that is the question a
reader of the 2022 report will ask.

So the architecture was rebuilt in PyTorch, layer for layer, and trained under three conditions
that change one thing at a time. The port is documented in `model_2022.py` with every place Keras
and PyTorch disagree on a default, and the deviations that could not be removed.

| arm | data | what changed | purpose |
|---|---|---|---|
| `control` | committed 2022 arrays, untouched | nothing | instrument check |
| `grouped` | same arrays, re-split so no vector straddles | the split only | attribution |
| `clean` | PTB-XL+ features, patient-disjoint folds | everything fixed | honest estimate |

The `control` arm is not a result. It is the check that the port is faithful, and its pass rule was
fixed before the run rather than after it: test accuracy must reach the low 90s or above, the
regime that a 70.1% duplicated test set makes available and which a 1-NN lookup attains at 95.49%.
Hitting 95.21% exactly was never required, because that run cannot be reproduced by anyone: its
seed was never recorded and its training cell carries `execution_count` 59 with a first-epoch
training accuracy of 0.9975, so it was a continuation of unknown length. A plateau well below the
high 80s would have meant a broken port or optimiser and would have invalidated the other arms.
The rule is stored in `arm_control.json`, written by the run script from the first epoch on.
Reporting a low corrected number without this check would be indistinguishable from reporting a
bug.

The `clean` arm is run twice, with and without class weighting, for the same reason `rf` and
`rf_bal` both appear above. Weighting maximises balanced accuracy and costs overall accuracy, and
quoting whichever came out higher would repeat the error this whole report is about.

The clean arm is deliberately given every advantage that does not involve looking at the test fold:
scaling fitted on training rows, class weighting, and an early-stopping epoch chosen on fold 9 with
fold 10 read once at the end. The 2022 run had none of these. This makes the comparison
conservative: if the clean arm still scores well below 95.21% while being better trained than the
original, the gap cannot be blamed on handicapping it.

**Results.** All four runs finished on 19 December 2026, about 12 hours of wall clock on 6 CPU
threads, on a laptop that was running other work at the same time. Full curves, per-class recalls
and confusion matrices are in `../v2_2026/results_neural/arm_*.json`.

| arm | test records | overall | balanced | macro AUROC | epochs |
|---|---:|---:|---:|---:|---|
| 2022, as reported | not stated | 95.21% | not reported | not reported | unknown, a continuation |
| `control`, 2022 arrays untouched | 9,421 | 92.85% | 92.16% | 0.9936 | 70 of 70, last epoch taken |
| `grouped`, same arrays, no vector straddles | 9,402 | 74.56% | 74.99% | 0.9536 | 70 of 70, last epoch taken |
| `clean`, patient folds, class weighted | 1,493 | 49.90% | 24.28% | 0.7480 | stopped at 30, epoch 20 restored |
| `clean`, patient folds, unweighted | 1,493 | 78.43% | 22.91% | 0.8204 | stopped at 63, epoch 53 restored |

**The port passes.** `control` reached 92.85% at epoch 70 and 93.17% at its best epoch, 65, which
clears the low-90s rule above. It is 2.36 points under the 2022 figure, and the known deviations
that could not be removed are listed in `model_2022.py`: Keras adds its L2 penalty to the loss
while PyTorch Adam applies decoupled weight decay, the two frameworks mean opposite things by
BatchNorm momentum, their Adam epsilons differ, and their default initialisers differ. None of the
four was isolated, so the residual gap is not attributed here, only bounded. The pass rule also
required a check that epoch 70 was not a cut on a rising curve: accuracy was flat to falling over
the last five epochs, 93.17% at 65 against 92.85% at 70, so the continuation clause did not fire
and `ckpt_control.pt` was not resumed.

**Changing only the split costs 18.29 points of overall accuracy.** `control` and `grouped` differ
in one thing: whether identical feature vectors may appear on both sides of the split. Same arrays,
same class balance, same architecture, same seed, same 70 epochs, same final-epoch rule. Overall
accuracy falls from 92.85% to 74.56%, balanced accuracy from 92.16% to 74.99%, macro AUROC from
0.9936 to 0.9536. That is the attribution this section was built for, and it is measured inside one
implementation, so the port's 2.36-point offset does not enter it. It remains an upper bound on the
correction: sibling beats from one recording still straddle the grouped split, because the
committed arrays carry no record identifiers to group by.

**On an honest split the network does not beat the random forest.** Against section 2's table, in
matched pairs: unweighted, the network scores 78.43% overall and 22.91% balanced at 0.8204 macro
AUROC, where the forest scores 82.94% and 26.97% at 0.9059; weighted, the network scores 49.90% and
24.28% at 0.7480, where the forest scores 80.46% and 34.11% at 0.9036. The network is behind on
every one of those six figures, and it was given three advantages the 2022 run never had: scaling
fitted on training folds, class weighting, and an epoch chosen on fold 9 with fold 10 read once.
Weighting also bought it much less than it bought the forest, 1.37 points of balanced accuracy
against the forest's 7.14, while costing 28.53 points of overall accuracy.

**What was available and not used.** Test-fold metrics were computed after every epoch and written
into the curve, for diagnosis only. Selection used fold 9 alone. Had the best test epoch been
quoted instead, the clean weighted arm would read 38.22% balanced accuracy at epoch 27 rather than
24.28%, and the unweighted arm 0.8963 macro AUROC at epoch 36 rather than 0.8204. Those are the
numbers this report declines to report, and they are named here so that the decision is visible
rather than implied.

One limit to state before the numbers arrive, so it is not read as an excuse afterwards: the clean
test fold holds 2 PMI and 3 IPMI recordings. A per-class recall on 2 records carries no
information, and such a cell means "not measurable here", not "0%". Per-class figures with
intervals come from the ten-fold evaluation in section 5.4, where every record is tested once.

## 6. Comparing the two versions

The single most important point in this report: **95.21% and 82.94% are not comparable, and putting
them side by side without this paragraph would be its own small dishonesty.**

The 2022 test set held between 745 and 1,128 rows of each of the ten classes. That balance was not
a property of PTB-XL. It was manufactured by the resampling, and PTB-XL actually holds 14 PMI
records against 9,516 normal ones. So 95.21% was measured on a near-uniform ten-class problem where
chance is 10%, while 82.94% is measured on the real distribution where answering NORM every time
scores 64.35%.

Three comparisons can be made honestly:

| question | 2022 | rebuild |
|---|---|---|
| Accuracy against its own chance baseline | 95.21% vs 10% | 82.94% vs 64.35% |
| Performance with every territory weighted equally | 95.21% (balanced by construction) | 34.11% |
| Does a lookup table do as well? | yes, 95.49% | no |

The second row is the like-for-like one, and the gap it shows is from roughly 95% to roughly 34%.

The third row is the one that says most about the 2022 model. On the original split a
1-nearest-neighbour lookup matched the network, which means the network's depth bought nothing that
a table of memorised rows did not already provide. Whether that remains true once the split is
fixed is what the `grouped` arm measures.

## 7. What this establishes, and what it does not

**Established.**

- Oversampling preceded the train/test split in the 2022 pipeline, from the notebook's own cell
  order.
- 70.1% of 2022 test rows appear verbatim in its training set, from the committed arrays.
- Per-class reported accuracy tracks per-class duplication at r = 0.9936.
- A 1-NN lookup matches the reported network accuracy on the original split.
- On patient-disjoint folds with no duplication, these 36 measurements give 82.94% overall accuracy
  and 0.9059 macro AUROC under the natural prior, or 34.11% balanced accuracy and 0.8520 within-MI
  AUROC under balanced class weights. These are two configurations of one model, not one result,
  and the gap between them is the decision rule. Both hold across three independent extraction
  programs.
- The 2022 convolutional stack cannot combine features, by construction and by direct test.
- Telling a territory from its anatomical siblings scores 0.6055 to 0.8463 AUROC across the seven
  territories that have siblings, well below the 0.9059 that one-vs-rest reports for the same
  model. The easier framings of this task are worth 0.1 to 0.3 AUROC for free.
- Grouping the ten statement codes into five anatomical regions gives 0.5067 balanced accuracy
  against a 0.2000 floor and 0.9105 macro AUROC.
- 3,626 of the 14,787 records (24.5%) carry labels no human validated, all recorded on one device,
  and PTB-XL's canonical folds 9 and 10 contain none of them.

**Not established.**

- The 2022 network's true accuracy. The model was never saved, the seed was never recorded, and
  the training log is a continuation of unknown length. It cannot be recovered, only rebuilt and
  retrained, which is what section 5.8 does and which answers a related but different question.
- How much of the residual is beat-level leakage. The committed arrays carry no identifiers, so
  this is unmeasurable from them and every corrected number derived from them is an upper bound.
- Whether 82.94% is good. No clinical benchmark is cited here, and the ten-class task as defined is
  partly a question about PTB-XL's annotation, so the number should not be read as a clinical
  claim.
- That the feature design is the ceiling. These are three measurements per lead from an averaged
  beat. A model reading the waveform might do better, and nothing here tests that.

## 8. Reproducing this

```
pip install -r requirements.txt

# The leakage, from the 2022 arrays alone. Takes seconds.
python analysis/leakage_proof.py

# What the split change does to a fixed classical model.
python analysis/honest_split.py

# The ten-fold evaluation behind section 5.4. This also writes the out-of-fold
# probability arrays into results/, which the next three scripts read, so it has
# to run before them.
python v2_2026/src/evaluate.py --task fine
python v2_2026/src/evaluate.py --task coarse     # the five regions, section 5.6

python v2_2026/src/localisation_levels.py        # the nested AUROCs, section 5.5
python v2_2026/src/label_provenance.py           # the validated-only rescoring, section 5.7
python v2_2026/src/confusion.py
python v2_2026/src/make_figures.py

# The 2022 architecture under each condition. Hours on a CPU. Writes
# results_neural/, kept separate so it cannot be confused with the above.
python v2_2026/src/train_arms.py control
python v2_2026/src/train_arms.py clean
```

`leakage_proof.py` needs nothing but the four committed `.npy` files, which are in this repository.
It does not touch PhysioNet and does not run a notebook, so it is the check a reader can run
without setting anything up. It imports only numpy, scipy and scikit-learn.

Two of the steps above need the PhysioNet download, in a `data/` directory beside this repository
holding `ptbxl/` and `ptbxl_plus/`. `build_features.py` reads both to build the feature matrix, and
`label_provenance.py` reads `ptbxl/ptbxl_database.csv` for the human-validation flags. The feature
matrix is committed as `v2_2026/features.npz`, so every other step runs without that download.

## 9. Provenance

The 2022 work was graduate research practice at the School of Computer Science and Engineering,
South China University of Technology, March to June 2022. It was assessed as coursework and was
never submitted for publication, so no paper was retracted and nothing was withdrawn. The 95.21%
figure appears in the original report and README, both kept unchanged in `v1_2022/`, and should not
be cited.

The 2022 code and the arrays it was evaluated on came from a public MIT licensed project by
Harsh Raj. All four files in `v1_2022/committed_arrays/` are byte-identical to that repository's
`EXTRACTED FEATURE-DATA/` files, compared by git blob hash, so the arrays were not regenerated in
2022; they were committed unchanged, and the 95.21% was computed on them. The two notebooks are
adapted from that project's notebooks. The first `Readme.txt` of the 2022 repository credited it
under "Code ref"; the 29 October 2023 rewrite of the README dropped that line, and
[`../NOTICE.md`](../NOTICE.md) restores it with the notice MIT requires. None of the measurements
in this report depend on who ran the pipeline, because every one of them is a statement about the
arrays as committed. The credit does.

PTB-XL is from PhysioNet under CC BY 4.0, and so is PTB-XL+. The three extraction programs
(GE 12SL, University of Glasgow, ECGDeli) are independent of this work and of each other. Which
files here are theirs rather than this project's, the citations their licence requires, and two
precisions about what the committed arrays can and cannot be traced to, are all in
[`../NOTICE.md`](../NOTICE.md).

Figures are generated by `analysis/make_figure.py` and `v2_2026/src/make_figures.py`, in light and
dark variants.
