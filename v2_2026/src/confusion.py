"""
Where do the rare-class records actually go?

A recall of 0.0% has two very different explanations: the model predicts the
class but always on the wrong records, or it never predicts the class at all.
This separates them, and measures how often a mislabelled record at least lands
in the right infarct territory.

Usage:  python confusion.py
"""
import json, os
import numpy as np
from evaluate import CLASSES, EXTRACTORS, MODELS, COARSE_MAP, fit_predict_oof

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.normpath(os.path.join(here, ".."))
d = np.load(os.path.join(root, "features.npz"), allow_pickle=True)
y = d["label"].astype(str)
folds, patients = d["strat_fold"], d["patient_id"]

RARE = ["ILMI", "AMI", "ALMI", "LMI", "IPLMI", "IPMI", "PMI"]
out = {"n_records": int(len(y)),
       "territory_map": COARSE_MAP,
       "predicted_counts": {}, "rare_class_destinations": {}, "within_territory": {}}

for alg in EXTRACTORS:
    X = d[f"X_{alg}"]
    for mname, (mfn, _) in MODELS.items():
        key = f"{alg}:{mname}"
        print(f"  {key} ...", flush=True)
        p, _ = fit_predict_oof(X, y, folds, patients, mfn, 0, CLASSES, False)
        out["predicted_counts"][key] = {c: int((p == c).sum()) for c in CLASSES}
        dest, within = {}, {}
        for c in RARE:
            got = p[y == c]
            dest[c] = {k: int(v) for k, v in
                       sorted(zip(*np.unique(got, return_counts=True)), key=lambda t: -t[1])}
            n = len(got)
            inpar = int(sum(v for k, v in dest[c].items() if COARSE_MAP[k] == COARSE_MAP[c]))
            within[c] = {"n": n, "exact": int((got == c).sum()),
                         "exact_pct": round(100.0 * (got == c).sum() / n, 1) if n else None,
                         "within_territory": inpar,
                         "within_territory_pct": round(100.0 * inpar / n, 1) if n else None,
                         "parent": COARSE_MAP[c]}
        out["rare_class_destinations"][key] = dest
        out["within_territory"][key] = within

with open(os.path.join(root, "results", "confusion.json"), "w") as f:
    json.dump(out, f, indent=2)

print(f"\n{'':24s}" + "".join(f"{c:>8s}" for c in CLASSES))
print("HOW MANY RECORDS EACH MODEL EVER PREDICTS AS THAT CLASS")
print(f"{'true n':24s}" + "".join(f"{int((y==c).sum()):>8d}" for c in CLASSES))
for k, v in out["predicted_counts"].items():
    print(f"{k:24s}" + "".join(f"{v[c]:>8d}" for c in CLASSES))

print("\nEXACT vs WITHIN-TERRITORY recall for the rare classes:")
for k in out["within_territory"]:
    print(f"  --- {k}")
    for c, w in out["within_territory"][k].items():
        print(f"    {c:6s} n={w['n']:4d}  exact {w['exact_pct']:5.1f}%   "
              f"within-territory {w['within_territory_pct']:5.1f}%   (parent {w['parent']})")
print(f"\nwrote {os.path.join(root,'results','confusion.json')}")
