"""
DREAMER CROSS-CLIP CHECK - is the DREAMER valence signal emotion, or clip recognition?

Motivation (decided after FACED, before running this): on FACED the cross-subject
valence result (59.2% BA) fell to 52.3% when test CLIPS were also unseen. All
DREAMER participants also watched the same 18 clips, so the same test is needed.

Data: v2 features (last 60 s), averaged per trial, 414 trials, label = valence > 3.
Features: EEG log band power (70), identical to the reference model.
Protocols:
  P1  Leave-one-subject-out (23 folds)                    = reference
  P2  Leave-one-subject-out x 3 clip folds (6 clips each): the test subject AND
      the test clips are unseen in training
Model: logistic regression, C=1, class-balanced, fixed. Scaler fit on training data.
Metrics: balanced accuracy, AUROC, subject-bootstrap 95% CI, 1000 within-subject
         label permutations.
Output: results/dreamer_cross_clip_<target>/
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/dreamer_features_v2/dreamer_v2_last60.csv")
ap.add_argument("--target", default="valence", choices=["valence", "arousal"])
ap.add_argument("--perms", type=int, default=1000)
ap.add_argument("--jobs", type=int, default=12)
args = ap.parse_args()
OUT = f"results/dreamer_cross_clip_{args.target}"
SEED = 42
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(args.csv)
eeg_cols = [c for c in df.columns if c.startswith("eeg_")]
assert len(eeg_cols) == 70
df = df[["subject_id", "trial_id", f"score_{args.target}"] + eeg_cols].copy()
t = df.groupby(["subject_id", "trial_id"]).mean().reset_index()
X = np.log1p(t[eeg_cols].clip(lower=0).values)
y = (t[f"score_{args.target}"].values > 3).astype(int)
g = t["subject_id"].values
clip = t["trial_id"].values
subjects, clips = np.unique(g), np.unique(clip)
rng = np.random.default_rng(SEED)
clip_fold = dict(zip(rng.permutation(clips), np.arange(len(clips)) % 3))
cf = np.array([clip_fold[c] for c in clip])
print(f"DREAMER {args.target} | trials {len(y)} | subjects {len(subjects)} | "
      f"clips {len(clips)} | positive rate {y.mean():.3f}")


def run(labels, proto):
    score = np.full(len(labels), np.nan)
    for s in subjects:
        parts = ([(g != s, g == s)] if proto == "P1" else
                 [((g != s) & (cf != c), (g == s) & (cf == c)) for c in range(3)])
        for tr, te in parts:
            if len(np.unique(labels[tr])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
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
        if len(np.unique(y[idx])) == 2:
            vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


t0 = time.time()
perm_rng = np.random.default_rng(SEED)
perm_labels = [permute(perm_rng) for _ in range(args.perms)]
names = {"P1": "Leave-one-subject-out", "P2": "LOSO + unseen clips"}
rows = []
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
    print(f"{names[proto]:24s} BA {real:.3f} [{lo:.3f}-{hi:.3f}] AUROC {rows[-1]['auroc']:.3f} "
          f"p={p:.4f} ({time.time() - st:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/summary.csv", index=False)
with open(f"{OUT}/config.json", "w") as fh:
    json.dump({**vars(args), "seed": SEED, "clip_folds": {int(k): int(v) for k, v in clip_fold.items()},
               "model": "LogisticRegression C=1 balanced, EEG log band power, trial mean"}, fh, indent=2)
print("\n" + pd.DataFrame(rows).round(4).to_string(index=False))
print(f"Total {(time.time() - t0) / 60:.1f} min -> {OUT}/")
