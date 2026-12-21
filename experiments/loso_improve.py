"""
IMPROVEMENT EXPERIMENT - DREAMER valence, 23-fold LOSO (pre-registered variants)

Goal: can label-free, well-motivated changes raise the honest cross-subject
valence result (58.9% BA, EEG log1p + logistic regression)?

PRE-REGISTERED PLAN (fixed before running; commit this file BEFORE running):
  Data: v2 features (last 60 s), averaged per trial -> 414 trials, label = valence > 3.
  Variants (exactly these five, no others):
    A  Reference : EEG log band power, scaler fit on training subjects, LogReg
    B  Subject-z : as A, but each subject's trials z-scored with that subject's
                   OWN mean/std (label-free; uses the test subject's unlabelled
                   trials = transductive adaptation, reported as such)
    C  B + valence features: frontal asymmetry (right - left log power, 4 pairs
                   x 5 bands = 20) + log relative band power (70), all subject-z
    D  C features + SVM (RBF, default C=1, gamma='scale'; no tuning)
    E  C features + gradient boosting (sklearn HistGradientBoosting defaults)
  Every model: fixed settings, class-balanced, no test-subject choices.
  Metrics: balanced accuracy over 414 trials, AUROC, 95% subject-bootstrap CI.
  Chance: 1000 within-subject label permutations per variant.
  DEVIATION (documented, decided before seeing E's result): variant E is far
  slower (gradient boosting), so it uses --perms_slow permutations (default 200)
  instead of 1000; its p-value resolution is therefore 1/201. Its model and
  every other setting are unchanged. Results are saved after every variant.
  Multiplicity: Holm correction over the five permutation p-values.
  Paired test vs A: Wilcoxon on per-subject accuracy (B-E vs A).
  Arousal is run as a secondary analysis with the same five variants.

Output: results/loso_improve_<target>/
Runs on CPU (tiny trial-level data), parallel over permutations.
Usage: python experiments/loso_improve.py            (valence)
       python experiments/loso_improve.py --target arousal
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # avoid thread oversubscription in parallel runs
import argparse
import json
import re
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/dreamer_features_v2/dreamer_v2_last60.csv")
ap.add_argument("--target", default="valence", choices=["valence", "arousal"])
ap.add_argument("--perms", type=int, default=1000)
ap.add_argument("--jobs", type=int, default=12)
ap.add_argument("--perms_slow", type=int, default=200)
args = ap.parse_args()
OUT = f"results/loso_improve_{args.target}"
SEED = 42
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
# DREAMER / Emotiv EPOC channel order: AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4
PAIRS = [(0, 13), (1, 12), (2, 11), (3, 10)]   # AF3-AF4, F7-F8, F3-F4, FC5-FC6

# ------------------------------------------------------------------ data
df = pd.read_csv(args.csv)
eeg_cols = [c for c in df.columns if c.startswith("eeg_")]
pat = re.compile(r"ch(\d+)_(delta|theta|alpha|beta|gamma)$")
colmap = {}
for c in eeg_cols:
    m = pat.search(c)
    if m:
        colmap[(int(m.group(1)), m.group(2))] = c
assert len(colmap) == 70, f"expected 70 channel-band columns, found {len(colmap)}"

df = df[["subject_id", "trial_id", f"score_{args.target}"] + eeg_cols].copy()
df["score"] = df[f"score_{args.target}"]
t = df.groupby(["subject_id", "trial_id"])[eeg_cols + ["score"]].mean().reset_index()
y = (t["score"].values > 3).astype(int)
g = t["subject_id"].values
subjects = np.unique(g)

P = np.stack([[t[colmap[(ch, b)]].values for b in BANDS] for ch in range(14)], 0)  # [14,5,T]
P = np.clip(P, 0, None)
logP = np.log1p(P)
X_ref = np.concatenate([logP[ch] for ch in range(14)], 0).T                       # [T,70]
asym = np.stack([logP[r, k] - logP[l, k] for l, r in PAIRS for k in range(5)], 1)  # [T,20]
rel = P / P.sum(1, keepdims=True).clip(1e-12)
logrel = np.concatenate([np.log(rel[ch].clip(1e-12)) for ch in range(14)], 0).T    # [T,70]
X_extra = np.hstack([X_ref, asym, logrel])                                         # [T,160]


def subject_z(X):
    Z = np.empty_like(X, dtype=float)
    for s in subjects:
        k = g == s
        mu, sd = X[k].mean(0), X[k].std(0)
        sd[sd == 0] = 1.0
        Z[k] = (X[k] - mu) / sd
    return Z


def make(kind):
    if kind == "logreg":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    if kind == "svm":
        return SVC(C=1.0, gamma="scale", class_weight="balanced")
    if kind == "gbm":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=0)


VARIANTS = {
    "A Reference (global scaler, LogReg)": (X_ref, False, "logreg"),
    "B Subject-z (LogReg)": (subject_z(X_ref), True, "logreg"),
    "C Subject-z + asymmetry + relative power (LogReg)": (subject_z(X_extra), True, "logreg"),
    "D C features + SVM": (subject_z(X_extra), True, "svm"),
    "E C features + gradient boosting": (subject_z(X_extra), True, "gbm"),
}


def loso(X, labels, kind):
    score = np.zeros(len(labels))
    for s in subjects:
        te, tr = g == s, g != s
        sc = StandardScaler().fit(X[tr])
        m = make(kind).fit(sc.transform(X[tr]), labels[tr])
        Xt = sc.transform(X[te])
        score[te] = (m.decision_function(Xt) if kind != "gbm"
                     else m.predict_proba(Xt)[:, 1] - 0.5)
    return score


def ba(labels, score):
    return balanced_accuracy_score(labels, score > 0)


def permute(rng):
    yp = y.copy()
    for s in subjects:
        k = np.where(g == s)[0]
        yp[k] = rng.permutation(yp[k])
    return yp


def boot_ci(score, rng, n=2000):
    pred = score > 0
    vals = []
    for _ in range(n):
        pick = rng.choice(subjects, len(subjects))
        idx = np.concatenate([np.where(g == s)[0] for s in pick])
        if len(np.unique(y[idx])) == 2:
            vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


# ------------------------------------------------------------------ run
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
print(f"DREAMER {args.target} | trials {len(y)} | subjects {len(subjects)} | "
      f"positive rate {y.mean():.3f} | permutations {args.perms}")
rng = np.random.default_rng(SEED)
perm_labels = [permute(rng) for _ in range(args.perms)]
rows, per_subj = [], {}
for name, (X, _, kind) in VARIANTS.items():
    st = time.time()
    s = loso(X, y, kind)
    real = ba(y, s)
    labels_used = perm_labels[:args.perms_slow] if kind == "gbm" else perm_labels
    null = Parallel(n_jobs=args.jobs)(delayed(lambda yp: ba(yp, loso(X, yp, kind)))(yp)
                                      for yp in labels_used)
    p = (1 + np.sum(np.array(null) >= real)) / (1 + len(null))
    lo, hi = boot_ci(s, np.random.default_rng(SEED))
    per_subj[name] = np.array([accuracy_score(y[g == k], s[g == k] > 0) for k in subjects])
    rows.append({"variant": name, "balanced_accuracy": real, "ci_low": lo, "ci_high": hi,
                 "auroc": roc_auc_score(y, s), "perm_p": p, "null_mean": np.mean(null),
                 "n_perms": len(null)})
    pd.DataFrame(rows).to_csv(f"{OUT}/summary_partial.csv", index=False)
    print(f"{name:55s} BA {real:.3f} [{lo:.3f}-{hi:.3f}] AUROC {rows[-1]['auroc']:.3f} "
          f"p={p:.4f} ({time.time() - st:.0f}s)", flush=True)

res = pd.DataFrame(rows)
order = np.argsort(res.perm_p.values)
holm = np.empty(len(res))
running = 0
for rank, i in enumerate(order):
    running = max(running, min(1, (len(res) - rank) * res.perm_p.values[i]))
    holm[i] = running
res["perm_p_holm"] = holm
ref = list(VARIANTS)[0]
res["vs_A_mean_diff_acc"] = [np.mean(per_subj[n] - per_subj[ref]) for n in res.variant]
res["vs_A_wilcoxon_p"] = [np.nan if n == ref or np.all(per_subj[n] == per_subj[ref])
                          else wilcoxon(per_subj[n], per_subj[ref]).pvalue for n in res.variant]
res.to_csv(f"{OUT}/summary.csv", index=False)
pd.DataFrame({"subject": subjects, **per_subj}).to_csv(f"{OUT}/per_subject.csv", index=False)
with open(f"{OUT}/config.json", "w") as f:
    json.dump({**vars(args), "seed": SEED, "deviation": "variant E uses perms_slow permutations", "level": "trial-mean", "pairs": PAIRS,
               "variants": list(VARIANTS)}, f, indent=2)
print("\n" + res.round(4).to_string(index=False))
print(f"Total {(time.time() - t0) / 60:.1f} min -> {OUT}/")
