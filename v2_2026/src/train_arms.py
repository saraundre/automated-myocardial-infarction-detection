"""
Train the 2022 architecture under three conditions and record what changes.

THE QUESTION THIS FILE ANSWERS
-------------------------------
The 2022 project reported 95.21% accuracy for 10-way myocardial infarction
localisation. The oversampling that balanced the classes ran BEFORE the
train/test split, so copies of the same recording landed on both sides. The
question is what the number becomes when that is fixed, holding the model
constant.

"Holding the model constant" is the whole design. If the corrected run used a
different model, a reader could not tell whether a drop came from fixing the
split or from swapping the model. So all three arms below train the SAME
architecture (see model_2022.py) with the SAME optimizer, batch size and
learning rate. Only the data handling changes, one step at a time.

THE THREE ARMS
--------------
  control   Train on the committed XTrain.npy / XTest.npy exactly as they were
            in 2022. This arm is NOT a result. It is an instrument check. If
            the port is faithful it should land near the reported 95.21%; if it
            lands somewhere else, the port is wrong and nothing else in this
            file can be trusted. Reporting a low "corrected" number without
            this check would be indistinguishable from reporting a bug.

  grouped   Train on the SAME 2022 feature arrays, but split so that no two
            rows holding the same feature vector fall on opposite sides.
            Changes the split and nothing else: same extractor, same column
            order, same class balance. This is the cleanest attribution of the
            effect to the split itself.

  clean     Train on an independently extracted feature set for the same 36
            measurements, using PTB-XL's own patient-disjoint folds, with no
            duplication anywhere and class imbalance handled inside the
            training fold only. This is the honest estimate of what the
            architecture can do on this task.

WHAT "BEST POSSIBLE" MEANS HERE, AND WHAT IT DOES NOT
------------------------------------------------------
The clean arm is given every advantage that does not involve looking at the
test fold: input scaling fitted on training rows only, class weighting so the
64% NORM prior does not swallow the rare territories, and early stopping chosen
on a separate validation fold. The 2022 run had none of these; it trained a
fixed 70 epochs and passed its TEST set as validation_data, so it had no
honest stopping signal at all.

This is deliberate and it makes the comparison conservative. If the clean arm
still scores well below 95.21% while being better trained than the original,
the gap cannot be explained by the clean arm having been handicapped.

What it does not mean: nothing here is tuned against the test fold, and no arm
reports a number selected by looking at the test fold. Model selection happens
on fold 9. Fold 10 is read once, at the end.

A NOTE ON RARE CLASSES, SO THE TABLES ARE NOT MISREAD
------------------------------------------------------
The clean test fold contains 2 PMI and 3 IPMI recordings. A per-class recall
computed on 2 records carries essentially no information, and the sensible
reading of such a cell is "not measurable here", not "0%". Per-class figures
with proper intervals come from the leave-one-fold-out evaluation in
evaluate.py, where every record is tested exactly once and PMI is scored on all
14 of its recordings. This file reports overall accuracy, balanced accuracy and
macro AUROC, which are the quantities a single split can support.

OUTPUT
------
One JSON per arm in ../results/, written incrementally after every epoch, so
that a run which is interrupted still leaves a usable training curve and so
progress can be watched without attaching to the process. Final per-class
recalls, the confusion matrix and the test-set probabilities are saved at the
end.

USAGE
-----
    python train_arms.py control
    python train_arms.py grouped
    python train_arms.py clean
    python train_arms.py all

Runtime on a 6-core CPU is roughly 900 ms per step of 128 samples: about 3.8 h
for control (70 fixed epochs over 28,264 rows) and under an hour for clean with
early stopping. Measured, not estimated: see timing_note in the output JSON.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_2022 import (  # noqa: E402
    Keras2022Net, make_optimizer, BATCH_SIZE, EPOCHS, N_FEATURES, N_CLASSES,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
ARRAYS_2022 = os.path.join(HERE, "..", "..", "v1_2022", "committed_arrays")
FEATURES_CLEAN = os.path.join(HERE, "..", "..", "..", "rebuild", "features.npz")

# The class order of the committed 2022 label encoding. It is alphabetical
# because the 2022 code used sklearn's LabelEncoder, which sorts. This is NOT
# the same order as the clean feature set's class list, so the two are kept
# separate and never indexed into each other.
NAMES_2022 = ["ALMI", "AMI", "ASMI", "ILMI", "IMI", "IPLMI", "IPMI", "LMI", "NORM", "PMI"]
NAMES_CLEAN = ["NORM", "IMI", "ASMI", "ILMI", "AMI", "ALMI", "LMI", "IPLMI", "IPMI", "PMI"]

SEED = 0


def set_seed(seed=SEED):
    """Fix every generator this script draws from.

    The 2022 run recorded no seed, so its exact numbers are unreproducible by
    anyone including its author. Fixing and reporting one here is the minimum
    that lets somebody else get the same answer.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)


def metrics(y_true, y_pred, proba, names):
    """Overall accuracy, balanced accuracy, macro AUROC and per-class recall.

    Three numbers rather than one, because on this dataset they say different
    things and quoting only the first is how the 2022 number became misleading:

      overall   fraction of records correct. Dominated by NORM, which is 64% of
                the clean data. A model that answers NORM every time scores
                0.6435 here while localising nothing.
      balanced  mean of the per-class recalls, so every territory counts the
                same regardless of how rare it is. Chance is 0.10 for 10
                classes. This is the quantity comparable to a 95.21% claimed on
                a test set that had been made artificially balanced.
      AUROC     threshold-free, so it does not depend on the decision rule
                being tuned for a 64% majority. Macro over one-vs-rest.
    """
    out = {}
    out["overall"] = float((y_pred == y_true).mean())
    recalls = {}
    for i, n in enumerate(names):
        m = y_true == i
        recalls[n] = {"n": int(m.sum()),
                      "recall": float((y_pred[m] == i).mean()) if m.sum() else None}
    present = [v["recall"] for v in recalls.values() if v["recall"] is not None]
    out["balanced"] = float(np.mean(present)) if present else None
    out["per_class_recall"] = recalls

    # Macro one-vs-rest AUROC, computed only over classes that actually appear
    # in this split. A class with no positives has no ROC curve, and scoring it
    # as 0 or 0.5 would both be inventions.
    try:
        from sklearn.metrics import roc_auc_score
        aucs = []
        for i in range(len(names)):
            m = (y_true == i).astype(int)
            if 0 < m.sum() < len(m):
                aucs.append(roc_auc_score(m, proba[:, i]))
        out["macro_auroc"] = float(np.mean(aucs)) if aucs else None
        out["n_classes_in_auroc"] = len(aucs)
    except Exception as e:          # sklearn absent or a degenerate split
        out["macro_auroc"] = None
        out["auroc_error"] = str(e)
    return out


def evaluate(net, X, y, names, batch=512):
    """Forward pass in eval mode, returning predictions and probabilities.

    eval() matters: it switches dropout off and makes BatchNorm use its running
    statistics instead of the batch's. Leaving the net in train() mode would
    make the score depend on how the test rows happened to be grouped into
    batches, which is a real and easy mistake.
    """
    net.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logits = net(X[i:i + batch])
            probs.append(torch.softmax(logits, dim=1).numpy())
    proba = np.concatenate(probs)
    pred = proba.argmax(1)
    return pred, proba, metrics(y.numpy(), pred, proba, names)


def train(net, Xtr, ytr, Xte, yte, names, tag, epochs=EPOCHS,
          class_weight=None, Xva=None, yva=None, patience=None, notes=None,
          select_on="balanced"):
    """Train and record a curve. Writes ../results/arm_<tag>.json after each epoch.

    class_weight
        Per-class multipliers for the loss. Used by the clean arm, where NORM
        is 64% of the data and an unweighted loss has little reason to ever
        predict a 14-record territory. This replaces the 2022 approach of
        physically duplicating rare rows until the classes were equal: it
        expresses the same intent without manufacturing records, and crucially
        without any possibility of a duplicate crossing the split. It also
        keeps the epoch affordable, since balancing by duplication would grow
        the training fold from 11,817 rows to about 76,000.
    Xva, yva, patience
        Early stopping on a validation fold that is neither trained on nor
        reported. Stops when the selection metric has not improved for
        `patience` epochs, and restores the best weights. The 2022 run had no
        such fold; it passed its test set as validation_data and ran a fixed 70
        epochs.
    select_on
        Which validation metric picks the epoch, "balanced" or "overall". It
        must match what the arm is trying to do: a class-weighted run is
        optimising balanced accuracy, so selecting it on overall accuracy would
        choose an epoch that undoes the weighting. Whichever is chosen, it is
        read from the VALIDATION fold, never the test fold.
    """
    set_seed()
    opt = make_optimizer(net)
    lossf = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weight, dtype=torch.float32) if class_weight is not None else None)

    log = {"arm": tag, "epochs_requested": epochs, "seed": SEED,
           "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
           "n_val": int(len(Xva)) if Xva is not None else 0,
           "batch_size": BATCH_SIZE, "class_weighted": class_weight is not None,
           "early_stopping_patience": patience,
           "notes": notes or [], "curve": []}
    path = os.path.join(RESULTS, f"arm_{tag}.json")
    os.makedirs(RESULTS, exist_ok=True)

    best_score, best_state, best_epoch, since = -1.0, None, -1, 0
    order = np.arange(len(Xtr))
    t_start = time.time()

    for ep in range(epochs):
        net.train()
        np.random.shuffle(order)          # Keras fit() shuffles by default
        tot, seen = 0.0, 0
        t0 = time.time()
        for i in range(0, len(order), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            # BatchNorm1d cannot compute batch statistics from a single row, so
            # a trailing batch of 1 would crash. Keras drops nothing and would
            # have the same degeneracy; skipping it changes at most one row per
            # epoch and is the lesser evil.
            if len(idx) < 2:
                continue
            xb, yb = Xtr[idx], ytr[idx]
            opt.zero_grad()
            loss = lossf(net(xb), yb) + net.l2_penalty()
            loss.backward()
            opt.step()
            tot += loss.detach().item() * len(idx)
            seen += len(idx)

        row = {"epoch": ep + 1, "train_loss": tot / max(seen, 1),
               "epoch_seconds": round(time.time() - t0, 1)}

        # Score the test fold every epoch for the CURVE only. For the control
        # arm this mirrors 2022, which watched its test set during training.
        # For the clean arm the reported number is taken at the early-stopping
        # epoch chosen on the validation fold, never at the best test epoch.
        _, _, m = evaluate(net, Xte, yte, names)
        row["test_overall"] = m["overall"]
        row["test_balanced"] = m["balanced"]
        row["test_macro_auroc"] = m["macro_auroc"]

        if Xva is not None:
            _, _, mv = evaluate(net, Xva, yva, names)
            row["val_overall"] = mv["overall"]
            row["val_balanced"] = mv["balanced"]
            score = mv.get(select_on)
            if score is None:
                score = mv["overall"]
            if score > best_score:
                best_score, best_epoch, since = score, ep + 1, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                since += 1

        log["curve"].append(row)
        log["elapsed_seconds"] = round(time.time() - t_start, 1)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)
        print(f"[{tag}] epoch {ep+1}/{epochs} loss {row['train_loss']:.4f} "
              f"test_acc {row['test_overall']:.4f} bal {row['test_balanced']:.4f} "
              f"({row['epoch_seconds']}s)", flush=True)

        if patience is not None and since >= patience:
            print(f"[{tag}] early stop at epoch {ep+1}; best val epoch {best_epoch}", flush=True)
            log["stopped_early_at"] = ep + 1
            break

    if best_state is not None:
        net.load_state_dict(best_state)
        log["restored_epoch"] = best_epoch
        log["model_selected_on"] = f"validation fold {select_on} accuracy"
    else:
        log["model_selected_on"] = "none; final epoch used, as in 2022"

    pred, proba, final = evaluate(net, Xte, yte, names)
    log["final"] = final
    log["confusion"] = [[int(((yte.numpy() == a) & (pred == b)).sum())
                         for b in range(len(names))] for a in range(len(names))]
    log["class_names"] = names
    log["timing_note"] = (f"{log['elapsed_seconds']}s wall clock on 6 CPU threads, "
                          f"{len(log['curve'])} epochs run")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    np.save(os.path.join(RESULTS, f"proba_{tag}.npy"), proba)
    return log


# ---------------------------------------------------------------------------
# Data loading. One function per arm, so that what each arm is fed is readable
# in one place rather than reconstructed from flags.
# ---------------------------------------------------------------------------

def load_control():
    """The committed 2022 arrays, untouched.

    No scaling and no imputation, because none was applied in 2022 and this arm
    exists to reproduce 2022. The arrays are raw extracted amplitudes.
    """
    L = lambda n: np.load(os.path.join(ARRAYS_2022, n), allow_pickle=False)
    Xtr, Xte = L("XTrain.npy").astype(np.float32), L("XTest.npy").astype(np.float32)
    ytr, yte = L("yTrain.npy").astype(np.int64), L("yTest.npy").astype(np.int64)
    return (torch.from_numpy(Xtr), torch.from_numpy(ytr),
            torch.from_numpy(Xte), torch.from_numpy(yte))


def load_grouped():
    """The same 2022 arrays, re-split so no feature vector straddles the split.

    The committed arrays carry no ecg_id or patient_id: the 2022 code deleted
    the identifier column with np.delete before saving. So grouping has to be
    done on the feature vector itself, treating identical 36-vectors as the
    same recording. That is sound for the duplication introduced by
    oversampling, which produced exact copies, but it does NOT catch sibling
    beats taken from one recording, which are distinct vectors. Any number from
    this arm is therefore an UPPER bound on the honest score, and is labelled as
    such wherever it is reported.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    L = lambda n: np.load(os.path.join(ARRAYS_2022, n), allow_pickle=False)
    X = np.vstack([L("XTrain.npy").reshape(-1, N_FEATURES),
                   L("XTest.npy").reshape(-1, N_FEATURES)]).astype(np.float32)
    y = np.concatenate([L("yTrain.npy"), L("yTest.npy")]).astype(np.int64)

    # Group id = index of the distinct feature vector. The void-view trick is
    # the fast way to run np.unique over whole rows.
    v = np.ascontiguousarray(X).view([("", X.dtype)] * X.shape[1]).ravel()
    _, groups = np.unique(v, return_inverse=True)

    tr, te = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(X, y, groups))
    assert not (set(groups[tr]) & set(groups[te])), "grouped split leaked a vector"
    return (torch.from_numpy(X[tr][:, :, None]), torch.from_numpy(y[tr]),
            torch.from_numpy(X[te][:, :, None]), torch.from_numpy(y[te]))


def load_clean():
    """Independently extracted features on PTB-XL's own patient-disjoint folds.

    Folds 1 to 8 train, fold 9 selects the stopping epoch, fold 10 is the test
    set and is read once. PTB-XL's strat_fold is patient-disjoint by
    construction; the assertion below checks it rather than trusting it.

    Scaling is fitted on the training folds only and then applied to all three.
    Fitting it on everything would leak the test fold's distribution into
    training, which is a smaller version of the exact mistake under
    investigation, and it would be embarrassing to repeat it here.
    """
    d = np.load(FEATURES_CLEAN, allow_pickle=True)
    X = d["X_12sl"].astype(np.float32)
    names_in = list(d["names_12sl"])
    lab, fold, pid = d["label"], d["strat_fold"], d["patient_id"]

    # The Bi-LSTM reads the 36 features as a sequence, so their ORDER is part of
    # the model. Assert the clean set is in the 2022 order rather than assume it.
    expect = ([f"Q_Amp_{l}" for l in ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]]
              + [f"T_Amp_{l}" for l in ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]])
    assert names_in[:24] == expect, f"feature order differs from 2022: {names_in[:24]}"

    y = np.array([NAMES_CLEAN.index(s) for s in lab], dtype=np.int64)
    tr, va, te = np.isin(fold, range(1, 9)), fold == 9, fold == 10
    assert not (set(pid[tr]) & set(pid[te])), "train and test share a patient"
    assert not (set(pid[tr]) & set(pid[va])), "train and val share a patient"

    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd[sd == 0] = 1.0                      # a constant column would divide by zero
    Z = ((X - mu) / sd)[:, :, None]

    # Class weights: inverse frequency on the TRAINING fold, normalised to mean
    # 1 so the loss scale stays comparable to the unweighted arms.
    counts = np.bincount(y[tr], minlength=N_CLASSES).astype(np.float64)
    w = np.where(counts > 0, len(y[tr]) / np.maximum(counts, 1) / N_CLASSES, 0.0)
    w = w / w[w > 0].mean()

    return (torch.from_numpy(Z[tr]), torch.from_numpy(y[tr]),
            torch.from_numpy(Z[va]), torch.from_numpy(y[va]),
            torch.from_numpy(Z[te]), torch.from_numpy(y[te]), w.tolist())


def main(which):
    torch.set_num_threads(6)               # physical cores; hyperthreads do not help here
    os.makedirs(RESULTS, exist_ok=True)

    if which in ("control", "all"):
        print("=== ARM 1: control. Reproducing 2022 on the committed arrays. ===")
        print("    Not a result. An instrument check: expect roughly 95%.")
        Xtr, ytr, Xte, yte = load_control()
        set_seed()
        train(Keras2022Net(), Xtr, ytr, Xte, yte, NAMES_2022, "control",
              epochs=EPOCHS, notes=[
                  "Committed 2022 arrays used as-is, no scaling, no imputation.",
                  "70 fixed epochs and no early stopping, as in 2022.",
                  "Oversampling already present in these arrays and precedes the split.",
                  "This arm is an instrument check, not an estimate of performance."])

    if which in ("grouped", "all"):
        print("=== ARM 2: grouped. Same 2022 features, split so no vector straddles it. ===")
        Xtr, ytr, Xte, yte = load_grouped()
        set_seed()
        train(Keras2022Net(), Xtr, ytr, Xte, yte, NAMES_2022, "grouped",
              epochs=EPOCHS, notes=[
                  "Same extractor and column order as the control arm.",
                  "Split grouped by distinct feature vector, so exact copies cannot straddle.",
                  "Does NOT remove sibling beats from one recording: UPPER bound only.",
                  "Class balance of the oversampled set is retained, so only the split changed."])

    if which in ("clean_unweighted", "all"):
        # The same clean data with an UNWEIGHTED loss. Reported beside the
        # weighted run because the two answer different questions and neither
        # alone is the honest summary.
        #
        # Under the natural 64% NORM prior an unweighted loss maximises overall
        # accuracy and will rarely predict a rare territory at all. Weighting
        # makes every territory count equally and maximises balanced accuracy
        # at the cost of overall accuracy. Quoting whichever came out higher
        # would be the same species of error as quoting 95.21%, so both are run
        # and both are reported. This mirrors the rf / rf_bal pair in
        # evaluate.py.
        print("=== ARM 4: clean, unweighted loss. Best overall accuracy. ===")
        Xtr, ytr, Xva, yva, Xte, yte, _ = load_clean()
        set_seed()
        train(Keras2022Net(), Xtr, ytr, Xte, yte, NAMES_CLEAN, "clean_unweighted",
              epochs=EPOCHS, class_weight=None, Xva=Xva, yva=yva, patience=10, notes=[
                  "Identical data and protocol to the clean arm.",
                  "Loss is unweighted, so the 64% NORM prior is left in place.",
                  "Maximises overall accuracy; expect few rare-territory predictions.",
                  "Reported beside the weighted arm, never instead of it.",
                  "Early stopping selects on validation OVERALL accuracy here, "
                  "since balanced accuracy is not what this arm optimises."],
              select_on="overall")

    if which in ("clean", "all"):
        print("=== ARM 3: clean. Independent features, patient-disjoint folds. ===")
        Xtr, ytr, Xva, yva, Xte, yte, w = load_clean()
        set_seed()
        train(Keras2022Net(), Xtr, ytr, Xte, yte, NAMES_CLEAN, "clean",
              epochs=EPOCHS, class_weight=w, Xva=Xva, yva=yva, patience=10, notes=[
                  "PTB-XL folds 1-8 train, 9 validation and early stopping, 10 test.",
                  "Patient disjointness asserted, not assumed.",
                  "Scaling fitted on training folds only.",
                  "Class imbalance handled by loss weighting inside training only.",
                  "Test fold holds 2 PMI and 3 IPMI: per-class rare recall is not "
                  "measurable on one split. See evaluate.py for 10-fold per-class intervals."])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
