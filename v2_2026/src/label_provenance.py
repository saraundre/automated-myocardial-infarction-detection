"""
Does testing on all 10 folds buy its test records at the cost of label quality?

PTB-XL's canonical protocol tests on folds 9-10 only. This project instead tests
on every fold in rotation, so that the rarest class is scored on 14 recordings
instead of 3. That choice has a price, verified from ptbxl_database.csv:

  * 5,743 of 21,837 PTB-XL records (26.3%) have validated_by_human = False
  * ALL 5,743 were recorded on a single device, "CS100 3"
  * folds 9 and 10 contain ZERO of them; folds 1-8 are 31.9-35.8% unvalidated

So eight of this project's ten test folds contain labels no human ever checked,
and that failure is confounded with one recording device. This script re-scores
the SAME out-of-fold predictions on the validated records only, so the cost of
the choice is measured rather than argued about.

It scores AUROC only, and at the FINEST level each class permits (siblings in
the same infarct territory; within-MI for LMI and PMI, which have no siblings) --
the level the README's headline rests on. AUROC only, and deliberately so: unlike
recall it does not depend on a decision threshold, so a change in it is a change
in the labels rather than in the rule applied to them.

Needs results/oof_proba_*_fine.npy (written by evaluate.py).
Usage:  python label_provenance.py
"""
import json, os, glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from evaluate import CLASSES, COARSE_MAP

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
DATA = os.path.normpath(os.path.join(ROOT, "..", "..", "data"))

d = np.load(os.path.join(ROOT, "features.npz"), allow_pickle=True)
y, ecg_id = d["label"].astype(str), d["ecg_id"]

db = pd.read_csv(os.path.join(DATA, "ptbxl", "ptbxl_database.csv"),
                 usecols=["ecg_id", "validated_by_human", "device", "strat_fold"])
db = db.set_index("ecg_id").loc[ecg_id]
val = db["validated_by_human"].to_numpy().astype(bool)
f910 = db["strat_fold"].isin([9, 10]).to_numpy()

out = {
    "n_records": int(len(y)),
    "n_validated": int(val.sum()),
    "pct_validated": round(100.0 * val.mean(), 1),
    "unvalidated_all_one_device": sorted(set(db.loc[~val, "device"].astype(str))),
    "per_class": {c: {"n": int((y == c).sum()),
                      "validated": int((val & (y == c)).sum()),
                      "unvalidated": int((~val & (y == c)).sum()),
                      "in_canonical_folds_9_10": int((f910 & (y == c)).sum())}
                  for c in CLASSES},
    "conditions": {},
}

SIB = {c: [o for o in CLASSES if o != c and o != "NORM" and COARSE_MAP[o] == COARSE_MAP[c]]
       for c in CLASSES if c != "NORM"}
out["siblings"] = SIB

for path in sorted(glob.glob(os.path.join(ROOT, "results", "oof_proba_*_fine.npy"))):
    tag = os.path.basename(path)[len("oof_proba_"):-len("_fine.npy")]
    P = np.load(path)
    entry = {}
    for subset, mask in (("all", np.ones(len(y), bool)), ("validated_only", val)):
        mi = mask & (y != "NORM")
        sub = {}
        for ci, c in enumerate(CLASSES):
            if c == "NORM":
                continue
            rec = {"n": int((mask & (y == c)).sum()), "n_siblings": len(SIB[c])}
            ybm = (y[mi] == c).astype(int)
            if 0 < ybm.sum() < len(ybm):
                rec["auroc_within_mi"] = round(float(roc_auc_score(ybm, P[mi, ci])), 4)
            # finest level: siblings only where they exist, else within-MI
            if SIB[c]:
                keep = mask & (np.isin(y, SIB[c]) | (y == c))
                yb = (y[keep] == c).astype(int)
                if 0 < yb.sum() < len(yb):
                    rec["auroc_siblings"] = round(float(roc_auc_score(yb, P[keep, ci])), 4)
                    rec["n_compared_against"] = int(keep.sum())
                rec["finest"] = rec.get("auroc_siblings")
                rec["finest_level"] = "siblings"
            else:
                rec["finest"] = rec.get("auroc_within_mi")
                rec["finest_level"] = "within_mi (no siblings)"
            sub[c] = rec
        entry[subset] = sub
    out["conditions"][tag] = entry

with open(os.path.join(ROOT, "results", "label_provenance.json"), "w") as f:
    json.dump(out, f, indent=2)

print(f"{out['n_records']:,} records, {out['n_validated']:,} validated "
      f"({out['pct_validated']}%)")
print(f"every unvalidated record is on device: {out['unvalidated_all_one_device']}\n")
print(f"{'class':7s}{'n':>6s}{'valid':>7s}{'unval':>7s}{'f9+10':>7s}")
for c in CLASSES:
    p = out["per_class"][c]
    print(f"{c:7s}{p['n']:6d}{p['validated']:7d}{p['unvalidated']:7d}"
          f"{p['in_canonical_folds_9_10']:7d}")

for tag, e in out["conditions"].items():
    print(f"\n=== {tag}: AUROC at the finest level each class permits ===")
    print(f"{'class':7s}{'level':>22s}{'all':>9s}{'validated':>11s}{'delta':>8s}{'n_val':>7s}")
    for c in CLASSES:
        if c == "NORM":
            continue
        a, v = e["all"][c], e["validated_only"][c]
        if a["finest"] is None or v["finest"] is None:
            continue
        print(f"{c:7s}{a['finest_level']:>22s}{a['finest']:9.3f}{v['finest']:11.3f}"
              f"{v['finest']-a['finest']:+8.3f}{v['n']:7d}")
    worst = max((abs(v["finest"] - e["all"][c]["finest"]), c)
                for c, v in e["validated_only"].items()
                if v["finest"] is not None and e["all"][c]["finest"] is not None)
    print(f"  largest move: {worst[1]} {worst[0]:.3f}")
print(f"\nwrote {os.path.join(ROOT,'results','label_provenance.json')}")
