"""
Three nested AUROCs, because each one can be earned by an easier task than it
appears to measure. Each level is printed beside the score an easier task would
earn for free, so a number can be judged against what it is worth by accident.

  level 1  one-vs-rest, all records
           Contaminated by NORM. 64.4% of a rare MI class's negatives are
           normal ECGs, so a model that detects "infarction vs normal"
           perfectly and localises at chance already scores ~0.82.

  level 2  within-MI: the 5,271 non-NORM records only
           Removes the NORM contamination. But for a class that has a parent
           territory it is still inflated: roughly half of IPMI's within-MI
           negatives are ANTERIOR-territory records, which are easy. A model
           that separates territories perfectly and ranks siblings at chance
           still scores ~0.74.

  level 3  within-territory: the class against its SIBLINGS only
           The actual sub-localisation question. LMI and PMI have no siblings,
           so level 2 is already the localisation measure for them.

For each level the analytic ceiling -- the score obtainable by solving only the
easier task -- is printed beside the estimate, so a number can be compared
against what it would be worth by accident. It is a ceiling on the easier
comparison, not a floor under the model: a score below it is not a paradox.

Needs results/oof_proba_*_fine.npy (written by evaluate.py --task fine).
Usage:  python localisation_levels.py
"""
import glob, json, os
import numpy as np
from sklearn.metrics import roc_auc_score
from evaluate import CLASSES, COARSE_MAP, patient_boot_index

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))

d = np.load(os.path.join(ROOT, "features.npz"), allow_pickle=True)
y, patients = d["label"].astype(str), d["patient_id"]
SIB = {c: [o for o in CLASSES if o != c and o != "NORM" and COARSE_MAP[o] == COARSE_MAP[c]]
       for c in CLASSES if c != "NORM"}

out = {"n_records": int(len(y)), "siblings": SIB, "ceilings": {}, "conditions": {}}

# --- analytic ceilings, from the class composition alone (no model involved) ---
mi = y != "NORM"
for c in CLASSES:
    if c == "NORM":
        continue
    neg_all = (y != c)
    f_norm = float((y[neg_all] == "NORM").mean())
    lvl1 = f_norm + (1 - f_norm) * 0.5
    neg_mi = mi & (y != c)
    sib = SIB[c]
    # The level-2 floor is the score a model gets for free by solving only the
    # EASIER task of separating territories. It is defined only for a class that
    # HAS a parent territory with other members. For a class that is its own
    # territory (LMI, PMI) there is no easier sub-task to exploit -- separating
    # it from the other territories IS the localisation question -- so the floor
    # is plain chance. Returning (1 - f_sib) + f_sib * 0.5 here would give 1.000
    # for those two classes: arithmetically consistent, semantically wrong.
    if sib:
        f_sib = float(np.isin(y[neg_mi], sib).mean())
        lvl2 = (1 - f_sib) + f_sib * 0.5
    else:
        f_sib = 0.0
        lvl2 = 0.5
    out["ceilings"][c] = {"level1_ovr": round(lvl1, 4), "level2_within_mi": round(lvl2, 4),
                        "level2_floor_is_chance_no_siblings": not bool(sib),
                        "level3_siblings": 0.5 if sib else None,
                        "n_siblings": len(sib), "sibling_classes": sib}

rng = np.random.default_rng(0)


def boot_auc(mask, yb_fn, score, n_boot=1000, seed=0):
    """Patient-level bootstrap AUROC over the records selected by `mask`."""
    idxs = np.flatnonzero(mask)
    pats = patients[idxs]
    vals = []
    for pick in patient_boot_index(pats, np.random.default_rng(seed), n_boot):
        yy = yb_fn[pick]
        if 0 < yy.sum() < len(yy):
            vals.append(roc_auc_score(yy, score[pick]))
    if not vals:
        return None
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


for path in sorted(glob.glob(os.path.join(ROOT, "results", "oof_proba_*_fine.npy"))):
    tag = os.path.basename(path)[len("oof_proba_"):-len("_fine.npy")]
    P = np.load(path)
    entry = {}
    for ci, c in enumerate(CLASSES):
        if c == "NORM":
            continue
        rec = {}
        # level 1
        yb = (y == c).astype(int)
        rec["level1_ovr"] = round(float(roc_auc_score(yb, P[:, ci])), 4)
        # level 2
        ym = (y[mi] == c).astype(int)
        rec["level2_within_mi"] = round(float(roc_auc_score(ym, P[mi, ci])), 4)
        # level 3
        sib = SIB[c]
        if sib:
            m3 = np.isin(y, [c] + sib)
            y3 = (y[m3] == c).astype(int)
            s3 = P[m3, ci]
            rec["level3_siblings"] = round(float(roc_auc_score(y3, s3)), 4)
            rec["level3_n"] = int(m3.sum())
            rec["level3_ci95"] = boot_auc(m3, y3, s3)
        else:
            rec["level3_siblings"] = None
            rec["level3_note"] = "no siblings; level 2 is the localisation measure"
        entry[c] = rec
    out["conditions"][tag] = entry

with open(os.path.join(ROOT, "results", "localisation_levels.json"), "w") as f:
    json.dump(out, f, indent=2)

for tag in ("12sl_rf", "12sl_rf_bal"):
    if tag not in out["conditions"]:
        continue
    print(f"\n=== {tag} ===")
    print(f"{'class':7s}{'n':>5s} | {'L1 ovr':>8s}{'floor':>7s} | {'L2 inMI':>9s}{'floor':>7s} | "
          f"{'L3 sibs':>9s}{'floor':>7s}  {'95% CI':>16s}  verdict")
    for c in CLASSES:
        if c == "NORM":
            continue
        r, fl = out["conditions"][tag][c], out["ceilings"][c]
        n = int((y == c).sum())
        l3 = r["level3_siblings"]
        if l3 is None:
            v = "no siblings - L2 is the measure"
            s3 = f"{'-':>9s}{'-':>7s}  {'-':>16s}"
        else:
            lo, hi = r["level3_ci95"]
            v = "ABOVE chance" if lo > 0.5 else "NOT separable from chance"
            s3 = f"{l3:9.3f}{0.5:7.2f}  [{lo:.3f},{hi:.3f}]"
        print(f"{c:7s}{n:5d} | {r['level1_ovr']:8.3f}{fl['level1_ovr']:7.3f} | "
              f"{r['level2_within_mi']:9.3f}{fl['level2_within_mi']:7.3f} | {s3}  {v}")
print(f"\nwrote {os.path.join(ROOT,'results','localisation_levels.json')}")
