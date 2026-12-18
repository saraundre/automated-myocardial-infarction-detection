"""What does the number become when duplicated records cannot straddle the split?

Uses ONLY the four .npy files committed to the original repository in 2022.

The comparison must hold the MODEL fixed and vary only the SPLIT, otherwise a
change of model is read as an effect of the split. So each of two models is
evaluated under three conditions:

  A  original    - train on XTrain, test on XTest, exactly as committed
  B  grouped CV  - 5-fold stratified group CV, grouping by distinct feature
                   vector, so no copy of a record is on both sides
  C  deduplicated- one row per distinct feature vector (14,611 of 37,685),
                   5-fold stratified CV. Removes the duplication entirely
                   rather than merely splitting around it.

C is the honest one. B is reported because it keeps the class balance of the
original and so isolates the split; it still scores each class on rows that
repeat within a fold.

NEITHER removes beat-level leakage: up to 16 beats were taken per recording and
sibling beats are distinct vectors. The committed arrays carry no ecg_id or
patient_id (np.delete removed the identifier column), so that residual cannot be
measured here at all. Every number below is therefore an UPPER bound.
"""
import sys, os, json
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "v1_2022", "committed_arrays")
L = lambda n: np.load(os.path.join(d, n), allow_pickle=False)
Xtr, Xte, ytr, yte = L("XTrain.npy"), L("XTest.npy"), L("yTrain.npy"), L("yTest.npy")
Atr, Ate = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
X = np.vstack([Atr, Ate]); y = np.concatenate([ytr, yte])

NAMES = ["ALMI", "AMI", "ASMI", "ILMI", "IMI", "IPLMI", "IPMI", "LMI", "NORM", "PMI"]
# reported by the 2022 CNN+Bi-LSTM, for context only -- a different model
CNN = dict(zip(NAMES, [99.73, 97.63, 84.07, 96.25, 84.00, 100.00, 99.87, 100.00, 86.46, 100.00]))

v = np.ascontiguousarray(X).view([('', X.dtype)] * X.shape[1]).ravel()
uniq, first, groups = np.unique(v, return_index=True, return_inverse=True)
Xd, yd = X[first], y[first]
print("rows %d | distinct vectors %d | dedup set %d" % (len(X), len(uniq), len(Xd)))

MODELS = {
    "1-NN": lambda: KNeighborsClassifier(1, algorithm="brute"),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=2),
}

def recalls(yt, p):
    return {NAMES[i]: float((p[yt == i] == i).mean()) if (yt == i).sum() else None
            for i in range(len(NAMES))}

out = {}
for mname, mk in MODELS.items():
    out[mname] = {}

    # ---- A: the original split, exactly as committed ----------------------
    p = mk().fit(Atr, ytr).predict(Ate)
    out[mname]["A_original"] = dict(
        acc=accuracy_score(yte, p), bacc=balanced_accuracy_score(yte, p),
        f1=f1_score(yte, p, average="macro"), per_class=recalls(yte, p), folds=1)

    # ---- B and C: cross-validated ----------------------------------------
    for key, (XX, yy, splitter, grp) in {
        "B_grouped": (X, y, StratifiedGroupKFold(5, shuffle=True, random_state=0), groups),
        "C_dedup":   (Xd, yd, StratifiedKFold(5, shuffle=True, random_state=0), None),
    }.items():
        accs, baccs, f1s, pc = [], [], [], {n: [] for n in NAMES}
        for tr, te in (splitter.split(XX, yy, grp) if grp is not None
                       else splitter.split(XX, yy)):
            p = mk().fit(XX[tr], yy[tr]).predict(XX[te])
            accs.append(accuracy_score(yy[te], p))
            baccs.append(balanced_accuracy_score(yy[te], p))
            f1s.append(f1_score(yy[te], p, average="macro"))
            for n, r in recalls(yy[te], p).items():
                if r is not None:
                    pc[n].append(r)
        out[mname][key] = dict(
            acc=float(np.mean(accs)), acc_sd=float(np.std(accs)),
            bacc=float(np.mean(baccs)), f1=float(np.mean(f1s)), f1_sd=float(np.std(f1s)),
            per_class={n: [float(np.mean(a)), float(np.std(a))] for n, a in pc.items()},
            folds=5)

nd = {n: int((yd == i).sum()) for i, n in enumerate(NAMES)}
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
json.dump({"per_class_distinct": nd, "results": out, "cnn_2022": CNN},
          open(RES, "w"), indent=1)
print("wrote", RES)

# ------------------------------------------------------------------ report
print("")
for mname in MODELS:
    for key in ("A_original", "B_grouped", "C_dedup"):
        r = out[mname][key]
        sd = ("  +-%4.1f" % (100 * r["acc_sd"])) if "acc_sd" in r else "       "
        print("  %-13s %-11s accuracy %5.1f%s   balanced %5.1f   macro-F1 %5.1f"
              % (mname, key, 100 * r["acc"], sd, 100 * r["bacc"], 100 * r["f1"]))

nd = {n: int((yd == i).sum()) for i, n in enumerate(NAMES)}
print("\nPer-class recall, SAME MODEL, original split vs deduplicated CV")
print("  %-7s %8s %10s %10s %10s   %s" % ("class", "distinct", "1NN orig", "1NN dedup",
                                          "RF dedup", "CNN 2022 (other model)"))
for i, n in enumerate(NAMES):
    a = out["1-NN"]["A_original"]["per_class"][n]
    c = out["1-NN"]["C_dedup"]["per_class"][n]
    cr = out["RandomForest"]["C_dedup"]["per_class"][n]
    print("  %-7s %8d %9.0f%% %6.0f+-%2.0f %6.0f+-%2.0f   %9.0f%%"
          % (n, nd[n], 100 * a, 100 * c[0], 100 * c[1], 100 * cr[0], 100 * cr[1], CNN[n]))

maj = max(np.bincount(yd)) / len(yd) * 100
print("\nmajority-class baseline on the deduplicated set: %.0f%%" % maj)
