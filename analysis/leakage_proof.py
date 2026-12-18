"""Independently reproduce the ECG audit's three load-bearing numbers.

Reads ONLY the four .npy files committed to Sara's own repo. No PhysioNet data,
no notebook execution. This is the check any reviewer could run.
"""
import sys, os
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "v1_2022", "committed_arrays")
L = lambda n: np.load(os.path.join(d, n), allow_pickle=False)
Xtr, Xte, ytr, yte = L("XTrain.npy"), L("XTest.npy"), L("yTrain.npy"), L("yTest.npy")
print("XTrain %s %s | XTest %s | yTrain %s %s | yTest %s" % (
    Xtr.shape, Xtr.dtype, Xte.shape, ytr.shape, ytr.dtype, yte.shape))

# flatten trailing singleton dim -> (n, 36)
A, B = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
n_tr, n_te, tot = len(A), len(B), len(A) + len(B)
print("total rows: %d + %d = %d" % (n_tr, n_te, tot))

# ---------- 1. distinct vectors across the WHOLE dataset -------------------
allX = np.vstack([A, B])
allv = np.ascontiguousarray(allX).view([('', allX.dtype)] * allX.shape[1]).ravel()
uniq, first_idx, inverse, counts = np.unique(
    allv, return_index=True, return_inverse=True, return_counts=True)
print("\n[1] distinct feature vectors: %d of %d  (%.1f%% unique)"
      % (len(uniq), tot, 100.0 * len(uniq) / tot))
print("    most-repeated vector appears %d times" % counts.max())
print("    rows that are part of some duplicate group: %d (%.1f%%)"
      % (int(counts[counts > 1].sum()), 100.0 * counts[counts > 1].sum() / tot))

# ---------- 2. test rows that occur verbatim in train ---------------------
trv = np.ascontiguousarray(A).view([('', A.dtype)] * A.shape[1]).ravel()
tev = np.ascontiguousarray(B).view([('', B.dtype)] * B.shape[1]).ravel()
tr_set = np.unique(trv)
in_train = np.isin(tev, tr_set)
print("\n[2] test rows bitwise-identical to a training row: %d of %d (%.1f%%)"
      % (in_train.sum(), n_te, 100.0 * in_train.sum() / n_te))

# label conflicts: does any duplicated vector carry two different labels?
ally = np.concatenate([ytr, yte])
conflicts = 0
order = np.argsort(inverse, kind="stable")
starts = np.searchsorted(inverse[order], np.arange(len(uniq)))
ends = np.append(starts[1:], len(order))
for g in np.where(counts > 1)[0]:
    lab = ally[order[starts[g]:ends[g]]]
    if len(np.unique(lab)) > 1:
        conflicts += 1
print("    duplicate groups carrying MORE THAN ONE label: %d" % conflicts)

# ---------- 3. 1-NN lookup vs the reported 95.21% -------------------------
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=1, algorithm="brute").fit(A, ytr)
pred = knn.predict(B)
acc = (pred == yte).mean()
print("\n[3] 1-nearest-neighbour lookup, no training: %.2f%%" % (100 * acc))
print("    notebook 2 reported for the CNN+Bi-LSTM:    95.21%")
print("    difference: %+.2f pp" % (100 * acc - 95.21))

# ---------- 4. per-class duplication rate vs reported accuracy ------------
REPORTED = {"PMI": 100.00, "LMI": 100.00, "IPLMI": 100.00, "IPMI": 99.87,
            "ALMI": 99.73, "AMI": 97.63, "ILMI": 96.25, "NORM": 86.46,
            "ASMI": 84.07, "IMI": 84.00}
# LabelEncoder sorts class strings alphabetically
NAMES = sorted(REPORTED)
print("\n[4] per-class: duplication vs reported accuracy (label id = alphabetical)")
print("    %-7s %6s %7s %9s %9s %9s %9s" % (
    "class", "id", "testN", "dup-in-tr", "distinct", "ofrows", "reported"))
rows = []
for i, nm in enumerate(NAMES):
    m_te, m_all = (yte == i), (ally == i)
    if m_te.sum() == 0:
        continue
    dup = 100.0 * in_train[m_te].sum() / m_te.sum()
    cls_rows = allX[m_all]
    cv = np.ascontiguousarray(cls_rows).view([('', cls_rows.dtype)] * cls_rows.shape[1]).ravel()
    dist = len(np.unique(cv))
    rows.append((nm, dup, REPORTED[nm]))
    print("    %-7s %6d %7d %8.1f%% %9d %9d %8.2f%%" % (
        nm, i, m_te.sum(), dup, dist, m_all.sum(), REPORTED[nm]))
r = np.corrcoef([x[1] for x in rows], [x[2] for x in rows])[0, 1]
print("\n    Pearson r(duplication rate, reported accuracy) = %.4f over %d classes" % (r, len(rows)))
from scipy.stats import spearmanr
rho, p = spearmanr([x[1] for x in rows], [x[2] for x in rows])
print("    Spearman rho = %.4f  (p = %.2g)" % (rho, p))

# Hand the full-precision rates to make_figure.py, so the figure cannot print a
# different correlation from the one measured here. Rounding these to 1 dp before
# recomputing r moves the fourth decimal (0.9936 -> 0.9935), which is exactly the
# kind of silent divergence this repository exists to complain about.
import json as _json
_json.dump({"duplication_rate_pct": {nm: d for nm, d, _ in rows},
            "reported_accuracy_pct": {nm: a for nm, _, a in rows},
            "pearson_r": float(r), "spearman_rho": float(rho), "spearman_p": float(p)},
           open("duplication_rates.json", "w"), indent=1, sort_keys=True)
print("\n    wrote duplication_rates.json (full precision, consumed by make_figure.py)")
