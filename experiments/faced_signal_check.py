"""
FACED SIGNAL CHECK - does the cross-subject valence result replicate on a
large, independent EEG dataset (123 subjects, 30-channel research-grade EEG)?

Data: FACED (Chen et al., Scientific Data 2023), ready-made differential-
entropy (DE) features: data/faced/EEG_Features/DE/subXXX.pkl(.pkl)
Each file: one subject, 28 clips x 32 channels x 30 s x 5 bands (checked at load).

Labels: valence by stimulus category, as in the FACED paper
  clips 1-12 negative (anger, disgust, fear, sadness) -> 0
  clips 13-16 neutral                                  -> dropped
  clips 17-28 positive (amusement, inspiration, joy, tenderness) -> 1
  => 24 trials per subject, balanced 12/12.
NOTE: unlike DREAMER, labels come from the clip category, not self-ratings.

Features: DE averaged over the 30 s of each clip, 30 EEG channels x 5 bands
= 150 features per trial (the 2 mastoid channels are dropped).

Two protocols (both fixed in advance):
  P1  Cross-subject: 10-fold split by subject (test people never seen).
  P2  Cross-subject AND cross-clip: test people AND test clips never seen
      (removes the shortcut of recognising a clip everyone watched).
Model: logistic regression, C=1, fixed (no tuning), scaler fit on training data.
Metrics: balanced accuracy, AUROC, 95% CI by subject bootstrap,
         permutation test (labels shuffled within subject), 500 permutations.

Output: results/faced_signal_check/
Usage:  python experiments/faced_signal_check.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import glob
import json
import pickle
import re
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="data/faced/EEG_Features/DE")
ap.add_argument("--perms", type=int, default=500)
ap.add_argument("--jobs", type=int, default=12)
args = ap.parse_args()
OUT = "results/faced_signal_check"
SEED = 42
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ load
files = sorted(glob.glob(os.path.join(args.dir, "sub*.pkl*")),
               key=lambda f: int(re.search(r"sub(\d+)", os.path.basename(f)).group(1)))
assert files, f"No subXXX.pkl files found in {args.dir}"
X_list, subj_ids = [], []
for i, f in enumerate(files):
    with open(f, "rb") as fh:
        a = np.asarray(pickle.load(fh), dtype=float)
    if i == 0:
        print(f"First file {os.path.basename(f)}: shape {a.shape}")
    assert a.ndim == 4 and a.shape[0] == 28, f"Unexpected shape {a.shape} in {f}"
    band_ax = [ax for ax in (1, 2, 3) if a.shape[ax] == 5]
    chan_ax = [ax for ax in (1, 2, 3) if a.shape[ax] == 32]                # 30 EEG + 2 mastoid
    assert len(band_ax) == 1 and len(chan_ax) == 1, f"Cannot identify axes in {a.shape}"
    time_ax = ({1, 2, 3} - {band_ax[0], chan_ax[0]}).pop()
    a = a.mean(axis=time_ax, keepdims=True)
    a = np.moveaxis(a, (chan_ax[0], band_ax[0]), (1, 2)).squeeze()        # [28, ch, 5]
    a = a[:, :30, :]                                                       # EEG only
    X_list.append(a.reshape(28, -1))
    subj_ids.append(int(re.search(r"sub(\d+)", os.path.basename(f)).group(1)))

clip_label = np.array([0] * 12 + [-1] * 4 + [1] * 12)                      # -1 = neutral
keep_clips = np.where(clip_label >= 0)[0]
X = np.concatenate([x[keep_clips] for x in X_list])                        # [S*24, 150]
y = np.tile(clip_label[keep_clips], len(X_list))
g = np.repeat(subj_ids, len(keep_clips))
clip = np.tile(keep_clips, len(X_list))
assert np.isfinite(X).all(), "Non-finite values in features"
subjects = np.unique(g)
print(f"Subjects: {len(subjects)} | trials: {len(y)} | features: {X.shape[1]} | "
      f"positive rate: {y.mean():.3f}")

# ------------------------------------------------------------------ folds
rng = np.random.default_rng(SEED)
subj_fold = dict(zip(rng.permutation(subjects), np.arange(len(subjects)) % 10))
sf = np.array([subj_fold[s] for s in g])
neg, pos = keep_clips[:12], keep_clips[12:]
clip_fold = {}
for arr in (rng.permutation(neg), rng.permutation(pos)):
    for i, c in enumerate(arr):
        clip_fold[c] = i % 4                                                  # 3 neg + 3 pos per fold
cf = np.array([clip_fold[c] for c in clip])


def run(labels, protocol):
    score = np.zeros(len(labels))
    for k in range(10):
        if protocol == "P1":
            parts = [(sf != k, sf == k)]
        else:
            parts = [((sf != k) & (cf != c), (sf == k) & (cf == c)) for c in range(4)]
        for tr, te in parts:
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
            m.fit(sc.transform(X[tr]), labels[tr])
            score[te] = m.decision_function(sc.transform(X[te]))
    return score


def permute(r):
    yp = y.copy()
    for s in subjects:
        k = np.where(g == s)[0]
        yp[k] = r.permutation(yp[k])
    return yp


def boot_ci(score, r, n=2000):
    pred = score > 0
    idx_by_s = {s: np.where(g == s)[0] for s in subjects}
    vals = []
    for _ in range(n):
        idx = np.concatenate([idx_by_s[s] for s in r.choice(subjects, len(subjects))])
        vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


# ------------------------------------------------------------------ run
t0 = time.time()
perm_rng = np.random.default_rng(SEED)
perm_labels = [permute(perm_rng) for _ in range(args.perms)]
rows, per_subject = [], []
names = {"P1": "Cross-subject", "P2": "Cross-subject + cross-clip"}
for proto in ("P1", "P2"):
    st = time.time()
    s = run(y, proto)
    real = balanced_accuracy_score(y, s > 0)
    null = Parallel(n_jobs=args.jobs)(
        delayed(lambda yp: balanced_accuracy_score(yp, run(yp, proto) > 0))(yp)
        for yp in perm_labels)
    p = (1 + np.sum(np.array(null) >= real)) / (1 + len(null))
    lo, hi = boot_ci(s, np.random.default_rng(SEED))
    rows.append({"protocol": names[proto], "balanced_accuracy": real, "ci_low": lo,
                 "ci_high": hi, "auroc": roc_auc_score(y, s), "perm_p": p,
                 "null_mean": float(np.mean(null)), "n_perms": len(null)})
    for subj in subjects:
        k = g == subj
        per_subject.append({"protocol": names[proto], "subject": int(subj),
                            "accuracy": float(np.mean((s[k] > 0) == y[k]))})
    print(f"{names[proto]:28s} BA {real:.3f} [{lo:.3f}-{hi:.3f}] "
          f"AUROC {rows[-1]['auroc']:.3f} p={p:.4f} ({time.time() - st:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/summary.csv", index=False)

pd.DataFrame(per_subject).to_csv(f"{OUT}/per_subject.csv", index=False)
with open(f"{OUT}/config.json", "w") as fh:
    json.dump({**vars(args), "seed": SEED, "n_subjects": int(len(subjects)),
               "n_trials": int(len(y)), "features": "DE mean over 30 s, 30 ch x 5 bands",
               "labels": "clip category: neg (1-12)=0, pos (17-28)=1, neutral dropped",
               "model": "LogisticRegression C=1 balanced",
               "folds": "10 subject folds; P2 adds 4 clip folds (3 neg + 3 pos)"}, fh, indent=2)
print("\n" + pd.DataFrame(rows).round(4).to_string(index=False))
print(f"Total {(time.time() - t0) / 60:.1f} min -> {OUT}/")
