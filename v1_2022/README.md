# Version 1, 2022, kept unmodified

Everything in this folder is as it was in 2022. Nothing has been corrected, rephrased or quietly
improved, including the parts that are wrong.

That is deliberate. The analysis in `../analysis/` and the report in `../report/REPORT.md` make
claims about this code, and a reader can only check those claims against the thing they describe.
Editing the original to look better would destroy the evidence and leave the corrections resting on
nothing but assertion.

## Contents

| file | what it is |
|---|---|
| `Code/FR_datapreprocessing.ipynb` | Record selection, labelling, SMOTENC balancing, the train/test split, beat detection and the 36-feature extraction. The ordering error is between cells 13 and 15. |
| `Code/FR_MI_Localization.ipynb` | The CNN and Bi-LSTM. The architecture is cell 6; the `fit()` call with `validation_data=(X_test, y_test)` is cell 7. |
| `committed_arrays/` | `XTrain.npy`, `XTest.npy`, `yTrain.npy`, `yTest.npy`, exactly as committed in 2022. |
| `README_ORIGINAL_2022.md` | The original README, 95.21% included. |
| `1_Research_Report-_Sara_Undre.doc` | The original report, as submitted. |

## The arrays are the evidence

`committed_arrays/` is the load-bearing part of this folder. Every claim about leakage is computed
from these four files and from nothing else, which is why `../analysis/leakage_proof.py` needs no
PhysioNet download and no notebook execution. A reader who distrusts the conclusions can recompute
them from the same bytes in about ten seconds.

| | |
|---|---|
| `XTrain.npy` | (28264, 36, 1) float64 |
| `XTest.npy` | (9421, 36, 1) float64 |
| `yTrain.npy` | (28264,) int32, ten classes, roughly 2,200 to 3,400 each |
| `yTest.npy` | (9421,) int32, roughly 745 to 1,128 each |

Two things to notice. The near-equal class counts are not a property of PTB-XL, which holds 14 PMI
records against 9,516 normal ones; that balance was manufactured by the resampling. And there is no
identifier column: `np.delete` removed `ecg_id` before saving, so no row here can be traced back to
its recording or its patient. That second point is why corrections computed from these arrays are
upper bounds.

## What is wrong, in one place

Short version, with the detail in `../report/REPORT.md` sections 3 and 4.

1. `balance_dataset` (SMOTENC) runs at cell 13 of the preprocessing notebook. `records_tt_split`
   runs at cell 15. Balancing before splitting lets copies of one recording land on both sides.
2. SMOTENC was applied to identifier columns, with the filename declared categorical, so synthetic
   rows inherited existing filenames and extraction re-read those same recordings. The duplicates
   are exact copies.
3. Up to 16 beats were taken per recording and the split was computed over beats, so sibling beats
   of one recording were also separated.
4. `fit()` received the test set as `validation_data`, so it was scored every epoch for 70 epochs.
5. Every `Conv1D` has `kernel_size=1` and every `MaxPooling1D` has `pool_size=1`, so the
   convolutional stack cannot combine features and the pooling layers do nothing. The original
   report describes these layers as extracting spatial features.

## The reported result

95.21% overall. Per class, from the original report:

| ALMI | AMI | ASMI | ILMI | IMI | IPLMI | IPMI | LMI | NORM | PMI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 99.73 | 97.63 | 84.07 | 96.25 | 84.00 | 100.00 | 99.87 | 100.00 | 86.46 | 100.00 |

Read that row against the duplication rates in `../analysis/duplication_rates.json`. The two track
each other at Pearson r = 0.9936.

**Do not cite these numbers.** They are kept here as the object of study.
