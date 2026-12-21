"""
PROTOCOL ANALYSES (pre-registered before running; commit this file first)

Three analyses that explain WHY the honest numbers are low and how much easier
test setups inflate them. Logistic regression (C=1, fixed) everywhere.

1. CLIP-IDENTITY DECODING (FACED): can a model tell WHICH of the 28 clips an
   unseen person is watching? 10 subject folds (same as faced_signal_check.py),
   28-way classification on trial-mean DE features. Chance = 1/28 = 3.6%.
   Permutation test: clip labels shuffled within subject, 100 permutations.
   High accuracy = models learn clip-specific responses (the clip confound).

2. LEARNING CURVE (FACED valence): balanced accuracy vs number of training
   subjects (5, 10, 20, 40, 80, all ~110), for unseen people (P1) and unseen
   people + clips (P2), same test folds, 5 random draws per size.

3. SAME-PERSON vs NEW-PERSON (FACED and DREAMER valence), one model per subject:
   W1 "same person, random segments": 1-s segments (FACED) or 4-s windows
      (DREAMER, 50% overlap) split randomly 70/30 - the leaky setup used by many
      papers, including the base paper.
   W2 "same person, unseen clips": test clips never seen in training
      (FACED: 4 clip folds; DREAMER: 3 clip folds).
   Compared with the cross-subject results already reported.

Output: results/protocol_analyses/
Usage:  python experiments/protocol_analyses.py --jobs 12
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import glob
import json
import pickle
import re
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--faced_dir", default="data/faced/EEG_Features/DE")
ap.add_argument("--dreamer_csv", default="data/dreamer_features_v2/dreamer_v2_last60.csv")
ap.add_argument("--perms", type=int, default=100)
ap.add_argument("--jobs", type=int, default=12)
args = ap.parse_args()
OUT = "results/protocol_analyses"
SEED = 42
os.makedirs(OUT, exist_ok=True)
t0 = time.time()


def lr():
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


def fit_predict(Xtr, ytr, Xte, proba=False):
    sc = StandardScaler().fit(Xtr)
    m = lr().fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte)) if proba else m.predict(sc.transform(Xte))


# ================================================================== FACED load
files = sorted(glob.glob(os.path.join(args.faced_dir, "sub*.pkl*")),
               key=lambda f: int(re.search(r"sub(\d+)", os.path.basename(f)).group(1)))
assert files, "FACED files not found"
SEG = []                                                        # per subject: [28, 30 s, 150]
for f in files:
    with open(f, "rb") as fh:
        a = np.asarray(pickle.load(fh), dtype=float)
    assert a.ndim == 4 and a.shape[0] == 28
    band_ax = [ax for ax in (1, 2, 3) if a.shape[ax] == 5][0]
    chan_ax = [ax for ax in (1, 2, 3) if a.shape[ax] == 32][0]
    time_ax = ({1, 2, 3} - {band_ax, chan_ax}).pop()
    a = np.moveaxis(a, (chan_ax, band_ax, time_ax), (1, 2, 3))[:, :30]   # [28, 30ch, 5, T]
    SEG.append(np.moveaxis(a, 3, 1).reshape(28, a.shape[3], -1))        # [28, T, 150]
S = len(SEG)
TRIAL = np.stack([s.mean(1) for s in SEG])                            # [S, 28, 150]
lab28 = np.array([0] * 12 + [-1] * 4 + [1] * 12)
keep = np.where(lab28 >= 0)[0]
# Same folds as faced_signal_check.py: one RNG, subject permutation first, then clip folds
rng2 = np.random.default_rng(SEED)
perm_subjects = rng2.permutation(np.arange(S))
sf_of = np.empty(S, int)
sf_of[perm_subjects] = np.arange(S) % 10
neg, pos = keep[:12], keep[12:]
clip_fold = {}
for arr in (rng2.permutation(neg), rng2.permutation(pos)):
    for i, c in enumerate(arr):
        clip_fold[int(c)] = i % 4
print(f"FACED: {S} subjects, {SEG[0].shape[1]} s per clip, {SEG[0].shape[2]} features", flush=True)
rows = []

# ================================================================== 1. clip identity
X1 = TRIAL.reshape(S * 28, -1)
y1 = np.tile(np.arange(28), S)
g1 = np.repeat(np.arange(S), 28)
f1 = sf_of[g1]


def clip_id_acc(labels):
    pred = np.empty(len(labels), int)
    for k in range(10):
        tr, te = f1 != k, f1 == k
        pred[te] = fit_predict(X1[tr], labels[tr], X1[te])
    return accuracy_score(labels, pred)


real = clip_id_acc(y1)
prng = np.random.default_rng(SEED)
perm_sets = []
for _ in range(args.perms):
    yp = y1.copy()
    for s in range(S):
        k = g1 == s
        yp[k] = prng.permutation(yp[k])
    perm_sets.append(yp)
null = Parallel(n_jobs=args.jobs)(delayed(clip_id_acc)(yp) for yp in perm_sets)
p = (1 + np.sum(np.array(null) >= real)) / (1 + len(null))
rows.append({"analysis": "Clip identity (28-way), unseen people", "dataset": "FACED",
             "metric": "accuracy", "value": real, "chance": 1 / 28,
             "null_mean": float(np.mean(null)), "perm_p": p})
print(f"[1] Clip identity: accuracy {real:.3f} (chance {1/28:.3f}, null {np.mean(null):.3f}, "
      f"p={p:.4f})", flush=True)

# ================================================================== 2. learning curve
Xv = TRIAL[:, keep].reshape(S * 24, -1)
yv = np.tile(lab28[keep], S)
gv = np.repeat(np.arange(S), 24)
cv = np.tile(keep, S)
fv = sf_of[gv]
cfv = np.array([clip_fold[int(c)] for c in cv])
sizes = [5, 10, 20, 40, 80, None]


def curve_point(n, rep, proto):
    r = np.random.default_rng(SEED + 100 * rep + (0 if n is None else n))
    pred = np.full(len(yv), -1)
    for k in range(10):
        pool = np.unique(gv[fv != k])
        chosen = pool if n is None else r.choice(pool, min(n, len(pool)), replace=False)
        parts = ([(np.isin(gv, chosen), fv == k)] if proto == "P1" else
                 [(np.isin(gv, chosen) & (cfv != c), (fv == k) & (cfv == c)) for c in range(4)])
        for tr, te in parts:
            pred[te] = fit_predict(Xv[tr], yv[tr], Xv[te])
    return balanced_accuracy_score(yv, pred)


jobs = [(n, rep, proto) for proto in ("P1", "P2") for n in sizes
        for rep in (range(5) if n is not None else range(1))]
vals = Parallel(n_jobs=args.jobs)(delayed(curve_point)(*j) for j in jobs)
curve = pd.DataFrame([{"protocol": "Unseen people" if pr == "P1" else "Unseen people + clips",
                       "n_train_subjects": "all" if n is None else n, "rep": rep, "balanced_accuracy": v}
                      for (n, rep, pr), v in zip(jobs, vals)])
curve.to_csv(f"{OUT}/learning_curve.csv", index=False)
print("[2] Learning curve (mean BA):")
print(curve.groupby(["protocol", "n_train_subjects"], sort=False).balanced_accuracy
      .agg(["mean", "std"]).round(3).to_string(), flush=True)

# ================================================================== 3. same person (FACED)
def faced_within(s):
    seg = SEG[s][keep]                                     # [24, T, 150]
    T = seg.shape[1]
    X = seg.reshape(24 * T, -1)
    y = np.repeat(lab28[keep], T)
    clip = np.repeat(keep, T)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)
    w1 = balanced_accuracy_score(y[te], fit_predict(X[tr], y[tr], X[te]))
    cf = np.array([clip_fold[int(c)] for c in clip])
    tp = np.zeros(24)
    for c in range(4):
        trm, tem = cf != c, cf == c
        pr = fit_predict(X[trm], y[trm], X[tem], proba=True)[:, 1]
        for j, cc in enumerate(keep):
            if clip_fold[int(cc)] == c:
                tp[j] = pr[clip[tem] == cc].mean()
    w2 = balanced_accuracy_score(lab28[keep], tp > 0.5)
    return w1, w2


fw = np.array(Parallel(n_jobs=args.jobs)(delayed(faced_within)(s) for s in range(S)))
rows.append({"analysis": "Same person, random segments (leaky)", "dataset": "FACED",
             "metric": "balanced accuracy (mean over subjects)", "value": fw[:, 0].mean(),
             "sd": fw[:, 0].std()})
rows.append({"analysis": "Same person, unseen clips", "dataset": "FACED",
             "metric": "balanced accuracy (mean over subjects)", "value": fw[:, 1].mean(),
             "sd": fw[:, 1].std()})
print(f"[3] FACED same person: random segments {fw[:, 0].mean():.3f}, "
      f"unseen clips {fw[:, 1].mean():.3f}", flush=True)

# ================================================================== 3. same person (DREAMER)
if os.path.exists(args.dreamer_csv):
    df = pd.read_csv(args.dreamer_csv)
    ecols = [c for c in df.columns if c.startswith("eeg_")]
    df = df[["subject_id", "trial_id", "score_valence"] + ecols].copy()
    Xd = np.log1p(df[ecols].clip(lower=0).values)
    yd = (df.score_valence.values > 3).astype(int)
    gd, td = df.subject_id.values, df.trial_id.values
    dcf = dict(zip(np.random.default_rng(SEED).permutation(np.unique(td)),
                   np.arange(len(np.unique(td))) % 3))

    def dreamer_within(s):
        k = gd == s
        X, y, t = Xd[k], yd[k], td[k]
        if len(np.unique(y)) < 2:
            return np.nan, np.nan
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)
        w1 = balanced_accuracy_score(y[te], fit_predict(X[tr], y[tr], X[te]))
        cf = np.array([dcf[x] for x in t])
        trials = np.unique(t)
        tp, tl = [], []
        for c in range(3):
            trm, tem = cf != c, cf == c
            if len(np.unique(y[trm])) < 2:
                continue
            pr = fit_predict(X[trm], y[trm], X[tem], proba=True)[:, 1]
            for tt in np.unique(t[tem]):
                tp.append(pr[t[tem] == tt].mean())
                tl.append(y[tem][t[tem] == tt][0])
        w2 = (balanced_accuracy_score(tl, np.array(tp) > 0.5)
              if len(np.unique(tl)) == 2 else np.nan)
        return w1, w2

    dw = np.array(Parallel(n_jobs=args.jobs)(delayed(dreamer_within)(s) for s in np.unique(gd)),
                  dtype=float)
    for j, name in enumerate(["Same person, random windows (leaky)", "Same person, unseen clips"]):
        v = dw[:, j]
        rows.append({"analysis": name, "dataset": "DREAMER",
                     "metric": "balanced accuracy (mean over subjects)", "value": np.nanmean(v),
                     "sd": np.nanstd(v), "n_subjects": int(np.sum(~np.isnan(v)))})
    print(f"[3] DREAMER same person: random windows {np.nanmean(dw[:, 0]):.3f}, "
          f"unseen clips {np.nanmean(dw[:, 1]):.3f}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/summary.csv", index=False)
with open(f"{OUT}/config.json", "w") as fh:
    json.dump({**vars(args), "seed": SEED, "model": "LogisticRegression C=1 balanced",
               "faced_folds": "same 10 subject folds and 4 clip folds as faced_signal_check.py"},
              fh, indent=2)
print("\n" + res.round(4).to_string(index=False))
print(f"Total {(time.time() - t0) / 60:.1f} min -> {OUT}/")
