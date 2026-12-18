"""
Build the 2022 feature design from PTB-XL+ reference extractions.

My 2022 project hand-extracted 36 morphological features -- Q-wave amplitude,
T-wave amplitude and ST deviation, over 12 leads -- with neurokit2, at beat
level, and evaluated them on a split that leaked (see ../../audit_artifact).

PTB-XL+ (Strodthoff et al. 2023, published after that project) ships the same
three quantities computed by three independent, validated programs, harmonised
to a common feature namespace. This script rebuilds the same 3 x 12 design from
each of them, so the identical question can be asked at reference grade.

Output: features.npz  (three aligned feature matrices + shared metadata)
        results/coverage.json

Usage:  python build_features.py [--data DIR] [--out DIR]
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# My 2022 quantities, as named in the PTB-XL+ harmonised namespace.
# ST at the J-point exists for 12SL and UNIG; ECGDeli instead supplies ST_Elev,
# which is a DIFFERENT definition (elevation from multiple Gaussian fits), not a
# renaming. That is recorded here rather than hidden behind a common label.
SPEC = {
    "12sl":    {"Q_Amp": "Q_Amp_{L}", "T_Amp": "T_Amp_{L}", "ST": "ST_Amp_{L}"},
    "unig":    {"Q_Amp": "Q_Amp_{L}", "T_Amp": "T_Amp_{L}", "ST": "ST_Amp_{L}"},
    "ecgdeli": {"Q_Amp": "Q_Amp_{L}", "T_Amp": "T_Amp_{L}", "ST": "ST_Elev_{L}"},
}
ST_DEFINITION = {
    "12sl":    "ST_Amp  = ST amplitude at the J-point",
    "unig":    "ST_Amp  = ST amplitude at the J-point",
    "ecgdeli": "ST_Elev = ST elevation/depression from multiple Gaussian fits (DIFFERENT definition)",
}
FILES = {"12sl": "12sl_features.csv", "unig": "unig_features.csv", "ecgdeli": "ecgdeli_features.csv"}

# The 10 classes my 2022 pipeline actually produced. It labelled each record by
# the FIRST key of scp_codes, so these are first-key classes, not the 13
# diagnostic subclasses of the PTB-XL benchmark.
HER_CLASSES = ["NORM", "IMI", "ASMI", "ILMI", "AMI", "ALMI", "LMI", "IPLMI", "IPMI", "PMI"]


def feature_names(alg):
    return [tpl.format(L=L) for tpl in SPEC[alg].values() for L in LEADS]


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data", default=os.path.normpath(os.path.join(here, "..", "..", "..", "data")))
    ap.add_argument("--out", default=os.path.normpath(os.path.join(here, "..")))
    a = ap.parse_args()

    xl, plus = os.path.join(a.data, "ptbxl"), os.path.join(a.data, "ptbxl_plus")
    for p in (xl, plus):
        if not os.path.isdir(p):
            sys.exit(f"missing data directory: {p}")

    db = pd.read_csv(os.path.join(xl, "ptbxl_database.csv"))
    # Reproduce the 2022 labelling rule exactly: first key of the scp_codes dict.
    db["label"] = db["scp_codes"].astype(str).str.split("'").str[1]
    sub = db[db["label"].isin(HER_CLASSES)][["ecg_id", "patient_id", "strat_fold", "label"]].copy()

    cov = {
        "ptbxl_records_total": int(len(db)),
        "ptbxl_patients_total": int(db["patient_id"].nunique()),
        "labelling_rule": "first key of scp_codes (reproduces the 2022 pipeline)",
        "subset_records": int(len(sub)),
        "subset_patients": int(sub["patient_id"].nunique()),
        "class_counts": {c: int((sub["label"] == c).sum()) for c in HER_CLASSES},
        "st_definitions": ST_DEFINITION,
        "per_extractor": {},
    }

    # Load each extractor, restricted to the 36 columns of the 2022 design.
    mats = {}
    for alg, fn in FILES.items():
        path = os.path.join(plus, fn)
        cols = ["ecg_id"] + feature_names(alg)
        df = pd.read_csv(path, usecols=cols).drop_duplicates("ecg_id").set_index("ecg_id")
        mats[alg] = df
        absent = sub[~sub["ecg_id"].isin(df.index)]
        cov["per_extractor"][alg] = {
            "file_rows": int(len(df)),
            "subset_records_absent": int(len(absent)),
            "absent_by_class": {k: int(v) for k, v in absent["label"].value_counts().items()},
        }

    # Use only records present in ALL THREE extractions, so the three conditions
    # are compared on an identical record set. Any difference between them is
    # then the extractor, not the sample.
    common = set(sub["ecg_id"])
    for alg in FILES:
        common &= set(mats[alg].index)
    common = np.array(sorted(common))
    meta = sub[sub["ecg_id"].isin(common)].sort_values("ecg_id").reset_index(drop=True)
    assert list(meta["ecg_id"]) == list(common), "metadata/feature id alignment failed"

    cov["common_records"] = int(len(meta))
    cov["common_patients"] = int(meta["patient_id"].nunique())
    cov["common_class_counts"] = {c: int((meta["label"] == c).sum()) for c in HER_CLASSES}
    cov["dropped_vs_subset"] = int(len(sub) - len(meta))

    out = {
        "ecg_id": meta["ecg_id"].to_numpy(),
        "patient_id": meta["patient_id"].to_numpy(),
        "strat_fold": meta["strat_fold"].to_numpy(),
        "label": meta["label"].to_numpy().astype(object),
    }
    for alg in FILES:
        names = feature_names(alg)
        # .loc on the sorted common ids -> row order matches meta by construction,
        # never by the order the CSV happened to be written in.
        X = mats[alg].loc[common, names].to_numpy(dtype=np.float64)
        assert X.shape == (len(common), 36), f"{alg}: expected (n,36), got {X.shape}"
        out[f"X_{alg}"] = X
        out[f"names_{alg}"] = np.array(names, dtype=object)
        blk = pd.DataFrame(X, columns=names)
        cov["per_extractor"][alg].update({
            "nan_cell_pct": round(float(blk.isna().to_numpy().mean() * 100), 4),
            "rows_any_nan_pct": round(float(blk.isna().any(axis=1).mean() * 100), 4),
            "exact_zero_cell_pct_by_quantity": {
                q: round(float((blk[[tpl.format(L=L) for L in LEADS]] == 0).to_numpy().mean() * 100), 2)
                for q, tpl in SPEC[alg].items()
            },
        })

    npz = os.path.join(a.out, "features.npz")
    np.savez_compressed(npz, **out)
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    with open(os.path.join(a.out, "results", "coverage.json"), "w") as f:
        json.dump(cov, f, indent=2)

    print(f"PTB-XL            : {cov['ptbxl_records_total']} records / {cov['ptbxl_patients_total']} patients")
    print(f"2022 label subset : {cov['subset_records']} records / {cov['subset_patients']} patients")
    print(f"present in all 3  : {cov['common_records']} records / {cov['common_patients']} patients "
          f"(dropped {cov['dropped_vs_subset']})")
    print("\nclass counts (common set):")
    for c in HER_CLASSES:
        print(f"  {c:6s} {cov['common_class_counts'][c]:5d}")
    print("\nexact-zero cell rate per quantity (how each program encodes an absent wave):")
    for alg in FILES:
        z = cov["per_extractor"][alg]["exact_zero_cell_pct_by_quantity"]
        print(f"  {alg:8s} " + "  ".join(f"{q}={z[q]:5.2f}%" for q in z)
              + f"   NaN cells {cov['per_extractor'][alg]['nan_cell_pct']:.2f}%")
    print(f"\nwrote {npz}")
    print(f"wrote {os.path.join(a.out, 'results', 'coverage.json')}")


if __name__ == "__main__":
    main()
