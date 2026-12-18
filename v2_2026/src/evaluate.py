"""
Evaluate the 2022 feature design honestly, three times over.

Design decisions, and why:

 * Leave-one-strat_fold-out over all 10 official folds, so every record is
   tested exactly once and the rarest class is scored on all 14 of its
   recordings rather than the 2 a single 8/1/1 split would give it.
 * Patient-disjointness is asserted per fold, not assumed.
 * Imputation and scaling are fitted inside each training fold only.
 * THREE models, because the decision rule matters as much as the features:
     1nn      - no class prior at all
     rf       - argmax under the natural prior (64% NORM)
     rf_bal   - class_weight="balanced"
   Under argmax with a 64% NORM prior, a 14-record class is almost guaranteed
   never to be predicted. That is a property of the decision threshold, NOT
   evidence that the class is inseparable. The 2022 pipeline resampled every
   class to ~1,000 records, so it faced no such prior.
 * Therefore RECALL IS NOT THE ONLY METRIC. For the probabilistic models we
   also report one-vs-rest AUROC, which is threshold-free and is the quantity
   the PTB-XL literature actually reports.
 * BUT one-vs-rest AUROC is contaminated by the NORM majority: 64% of any MI
   class's negatives are NORM, so a model that separates "any MI" from "normal"
   perfectly and localises at chance still scores ~0.82 one-vs-rest. So we also
   report WITHIN-MI AUROC, computed on the non-NORM records only, which asks the
   actual localisation question: among patients who had an infarction, does the
   score rank this territory above the others?
 * Recall intervals are Clopper-Pearson exact, because the percentile bootstrap
   is degenerate at 0/14 and would print a false [0, 0]. AUROC intervals are
   bootstrapped over PATIENTS, since many patients hold several recordings.

Usage:  python evaluate.py [--task fine|coarse] [--boot 1000]
"""
import argparse, json, os
import numpy as np
from scipy.stats import beta as beta_dist
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

CLASSES = ["NORM", "IMI", "ASMI", "ILMI", "AMI", "ALMI", "LMI", "IPLMI", "IPMI", "PMI"]
EXTRACTORS = ["12sl", "unig", "ecgdeli"]

COARSE_MAP = {"NORM": "NORM",
              "IMI": "IMI", "ILMI": "IMI", "IPLMI": "IMI", "IPMI": "IMI",
              "ASMI": "AMI", "AMI": "AMI", "ALMI": "AMI",
              "LMI": "LMI", "PMI": "PMI"}
COARSE_CLASSES = ["NORM", "IMI", "AMI", "LMI", "PMI"]

MODELS = {
    "1nn":    (lambda s: KNeighborsClassifier(n_neighbors=1), False),
    "rf":     (lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=2), True),
    "rf_bal": (lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=2,
                                                class_weight="balanced"), True),
}


def clopper_pearson(k, n, alpha=0.05):
    """Exact binomial interval. Correct at k=0 and k=n, where a bootstrap is degenerate."""
    if n == 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def fit_predict_oof(X, y, folds, patients, model_fn, seed, classes, want_proba):
    """Leave-one-fold-out. Returns (labels, probabilities aligned to `classes`)."""
    pred = np.empty(len(y), dtype=object)
    proba = np.full((len(y), len(classes)), np.nan) if want_proba else None
    cidx = {c: i for i, c in enumerate(classes)}
    for f in sorted(np.unique(folds)):
        te = folds == f
        tr = ~te
        assert not (set(patients[tr]) & set(patients[te])), f"fold {f} is not patient-disjoint"
        Xtr, Xte = X[tr].copy(), X[te].copy()
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
        sd[sd == 0] = 1.0
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        m = model_fn(seed)
        m.fit(Xtr, y[tr])
        pred[te] = m.predict(Xte)
        if want_proba:
            P = m.predict_proba(Xte)
            block = np.zeros((te.sum(), len(classes)))
            for j, c in enumerate(m.classes_):      # a fold need not contain every class
                block[:, cidx[c]] = P[:, j]
            proba[te] = block
    return pred, proba


def patient_boot_index(patients, rng, n_boot):
    """Vectorised patient-level resampler: yields record-index arrays."""
    order = np.argsort(patients, kind="stable")
    sorted_pat = patients[order]
    uniq, starts, counts = np.unique(sorted_pat, return_index=True, return_counts=True)
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        c = counts[pick]
        total = int(c.sum())
        rep_starts = np.repeat(starts[pick], c)
        within = np.arange(total) - np.repeat(np.cumsum(c) - c, c)
        yield order[rep_starts + within]


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, ".."))
    ap.add_argument("--npz", default=os.path.join(root, "features.npz"))
    ap.add_argument("--task", choices=["fine", "coarse"], default="fine")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.out is None:
        a.out = os.path.join(root, "results",
                             "results.json" if a.task == "fine" else "results_coarse.json")

    d = np.load(a.npz, allow_pickle=True)
    y = d["label"].astype(str)
    folds, patients = d["strat_fold"], d["patient_id"]
    classes = CLASSES
    if a.task == "coarse":
        y = np.array([COARSE_MAP[v] for v in y], dtype=object).astype(str)
        classes = COARSE_CLASSES

    res = {
        "task": a.task, "classes": classes,
        "n_records": int(len(y)), "n_patients": int(len(np.unique(patients))),
        "n_folds": int(len(np.unique(folds))), "n_bootstrap": a.boot,
        "protocol": "leave-one-strat_fold-out over all 10 official PTB-XL folds; impute+scale "
                    "per training fold; recall CIs are Clopper-Pearson exact; AUROC CIs are "
                    "patient-level bootstrap",
        "class_counts": {c: int((y == c).sum()) for c in classes},
        "class_prior": {c: round(float((y == c).mean()), 4) for c in classes},
        "note_on_prior": "argmax under the natural prior makes a 14-record class nearly "
                         "unpredictable regardless of separability; compare AUROC, and rf_bal, "
                         "before concluding anything about separability",
        "baselines": {}, "conditions": {}, "agreement": {},
    }

    maj = classes[int(np.argmax([(y == c).sum() for c in classes]))]
    res["baselines"]["majority"] = {
        "predicts": maj,
        "overall": round(float((y == maj).mean()), 4),
        "balanced": round(1.0 / len(classes), 4),
        "auroc": 0.5,
    }

    rng = np.random.default_rng(a.seed)
    boot_idx = list(patient_boot_index(patients, rng, a.boot))
    # Same machinery restricted to the infarction records, for within-MI AUROC.
    mi = y != "NORM"
    mi_pos = np.flatnonzero(mi)
    boot_idx_mi = list(patient_boot_index(patients[mi], np.random.default_rng(a.seed + 1), a.boot))
    res["n_mi_records"] = int(mi.sum())
    res["within_mi_note"] = ("within-MI AUROC is computed on the %d non-NORM records only; "
                             "one-vs-rest AUROC on all %d records is inflated by the NORM "
                             "majority and does not isolate localisation"
                             % (int(mi.sum()), int(len(y))))

    preds = {}
    for alg in EXTRACTORS:
        X = d[f"X_{alg}"]
        for mname, (mfn, want_proba) in MODELS.items():
            key = f"{alg}:{mname}"
            print(f"  running {key} ...", flush=True)
            p, P = fit_predict_oof(X, y, folds, patients, mfn, a.seed, classes, want_proba)
            preds[key] = p
            entry = {"extractor": alg, "model": mname,
                     "overall": round(float((y == p).mean()), 4),
                     "per_class_recall": {}, "recall_ci95_exact": {}}
            recs = []
            for c in classes:
                m = y == c
                k, n = int((p[m] == c).sum()), int(m.sum())
                r = k / n if n else float("nan")
                recs.append(r)
                entry["per_class_recall"][c] = round(r, 4)
                entry["recall_ci95_exact"][c] = clopper_pearson(k, n)
            entry["balanced"] = round(float(np.nanmean(recs)), 4)
            if want_proba:
                entry["per_class_auroc"] = {}
                entry["auroc_ci95_patient_boot"] = {}
                aurocs = []
                for ci, c in enumerate(classes):
                    yb = (y == c).astype(int)
                    if yb.sum() == 0 or yb.sum() == len(yb):
                        continue
                    auc = float(roc_auc_score(yb, P[:, ci]))
                    aurocs.append(auc)
                    entry["per_class_auroc"][c] = round(auc, 4)
                    vals = []
                    for idx in boot_idx:
                        yy = yb[idx]
                        if 0 < yy.sum() < len(yy):
                            vals.append(roc_auc_score(yy, P[idx, ci]))
                    entry["auroc_ci95_patient_boot"][c] = [
                        round(float(np.percentile(vals, 2.5)), 4),
                        round(float(np.percentile(vals, 97.5)), 4)] if vals else None
                entry["macro_auroc"] = round(float(np.mean(aurocs)), 4)

                # --- within-MI AUROC: localisation only, NORM excluded ---
                entry["per_class_auroc_within_mi"] = {}
                entry["auroc_within_mi_ci95"] = {}
                wvals = []
                ymi = y[mi]
                Pmi = P[mi]
                for ci, c in enumerate(classes):
                    if c == "NORM":
                        continue
                    yb = (ymi == c).astype(int)
                    if yb.sum() == 0 or yb.sum() == len(yb):
                        continue
                    auc = float(roc_auc_score(yb, Pmi[:, ci]))
                    wvals.append(auc)
                    entry["per_class_auroc_within_mi"][c] = round(auc, 4)
                    vv = []
                    for idx in boot_idx_mi:
                        yy = yb[idx]
                        if 0 < yy.sum() < len(yy):
                            vv.append(roc_auc_score(yy, Pmi[idx, ci]))
                    entry["auroc_within_mi_ci95"][c] = [
                        round(float(np.percentile(vv, 2.5)), 4),
                        round(float(np.percentile(vv, 97.5)), 4)] if vv else None
                entry["macro_auroc_within_mi"] = round(float(np.mean(wvals)), 4) if wvals else None
                np.save(os.path.join(os.path.dirname(a.out),
                                     f"oof_proba_{alg}_{mname}_{a.task}.npy"), P)
            res["conditions"][key] = entry

    for mname in MODELS:
        for i, A in enumerate(EXTRACTORS):
            for B in EXTRACTORS[i + 1:]:
                res["agreement"][f"{mname}:{A}-vs-{B}"] = round(
                    float((preds[f"{A}:{mname}"] == preds[f"{B}:{mname}"]).mean()), 4)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)

    print(f"\n{res['n_records']} records / {res['n_patients']} patients / {res['n_folds']} folds")
    print(f"majority baseline ({maj}): overall {res['baselines']['majority']['overall']:.3f}\n")
    print(f"{'condition':20s} {'overall':>8s} {'balanced':>9s} {'macroAUROC':>11s} {'withinMI':>10s}")
    for k, v in res["conditions"].items():
        w = v.get("macro_auroc_within_mi")
        print(f"{k:20s} {v['overall']:8.4f} {v['balanced']:9.4f} "
              f"{v.get('macro_auroc', float('nan')):11.4f} "
              f"{(w if w is not None else float('nan')):10.4f}")
    print("\nper-class RECALL with exact 95% interval, and AUROC [patient bootstrap]:")
    for c in classes:
        n = res["class_counts"][c]
        print(f"\n  {c}  (n={n})")
        for k, v in res["conditions"].items():
            lo, hi = v["recall_ci95_exact"][c]
            s = f"    {k:20s} recall {v['per_class_recall'][c]*100:5.1f}% [{lo*100:4.1f},{hi*100:5.1f}]"
            if "per_class_auroc" in v and c in v["per_class_auroc"]:
                al, ah = v["auroc_ci95_patient_boot"][c]
                s += f"   AUROC {v['per_class_auroc'][c]:.3f} [{al:.3f},{ah:.3f}]"
                w = v.get("per_class_auroc_within_mi", {}).get(c)
                if w is not None:
                    wl, wh = v["auroc_within_mi_ci95"][c]
                    s += f"   withinMI {w:.3f} [{wl:.3f},{wh:.3f}]"
            print(s)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
