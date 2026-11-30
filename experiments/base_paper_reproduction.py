"""
EXPERIMENT A - BASE PAPER RE-EVALUATION (classical part)

Base paper: "Fusion-aware quantum variational autoencoder for brain-heart
signal", JKSU-CIS 37:268 (2025). It reports 97.8% accuracy by fusing
  - EEG: Kaggle "EEG Brainwave Dataset: Feeling Emotions" (2 people, Muse
    headband, 3 classes: NEGATIVE / NEUTRAL / POSITIVE)
  - ECG: MIT-BIH Arrhythmia beats (different people, recorded separately)
The two datasets come from DIFFERENT people, so any EEG-ECG "pairing" has
to be invented. This script tests what that means.

Questions answered here:
  Q1. Do simple CLASSICAL models on EEG alone already reach ~97-98%
      under the same random 70/15/15 split? (If yes, the quantum model and
      the ECG are not what produce the headline number.)
  Q2. Does adding randomly paired ECG change anything?  (It cannot carry
      emotion information, so it should not help.)
  Q3. If ECG beats are paired BY LABEL (each emotion class gets beats of
      one heartbeat class), does "fusion" become artificially perfect?
      This shows how unpaired fusion can manufacture accuracy.
  Q4. Is the random split inflated? emotions.csv comes from overlapping
      sliding windows. We (a) test whether the row order is time order,
      and (b) compare random splits with contiguous-block splits.

Data: data/base_paper/emotions.csv, data/base_paper/mitbih_train.csv
Output: results/base_paper_reproduction/
Runs on CPU in a few minutes (small tabular data; GPU gives no speed-up).
"""

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EEG_CSV = "data/base_paper/emotions.csv"
ECG_CSV = "data/base_paper/mitbih_train.csv"
OUT_DIR = "results/base_paper_reproduction"
SEEDS = [0, 1, 2, 3, 4]
N_BLOCKS = 5
os.makedirs(OUT_DIR, exist_ok=True)
t0 = time.time()

# ------------------------------------------------------------------
# Load EEG
# ------------------------------------------------------------------
eeg_df = pd.read_csv(EEG_CSV)
label_col = [c for c in eeg_df.columns if c.strip().lower() == "label"][0]
classes = sorted(eeg_df[label_col].unique())
y = eeg_df[label_col].map({c: i for i, c in enumerate(classes)}).values
X_eeg = eeg_df.drop(columns=[label_col]).select_dtypes("number").values
X_eeg = np.nan_to_num(X_eeg)

# ------------------------------------------------------------------
# Load ECG beats (last column = beat class 0-4)
# ------------------------------------------------------------------
ecg_df = pd.read_csv(ECG_CSV, header=None)
beats = ecg_df.iloc[:, :-1].values
beat_class = ecg_df.iloc[:, -1].astype(int).values

print("=" * 70)
print("EXPERIMENT A - BASE PAPER RE-EVALUATION")
print("=" * 70)
print(f"EEG rows: {len(y)} | EEG features: {X_eeg.shape[1]} | classes: {classes}")
print(f"Class counts: {np.bincount(y).tolist()}")
print(f"ECG beats: {len(beats)} | beat length: {beats.shape[1]} | "
      f"beat classes: {np.bincount(beat_class).tolist()}")

# ------------------------------------------------------------------
# Q4a. Is the row order time order? (label runs + neighbour similarity)
# ------------------------------------------------------------------
runs = 1 + np.sum(y[1:] != y[:-1])
mean_run = len(y) / runs
p_same = np.sum((np.bincount(y) / len(y)) ** 2)
expected_run_shuffled = 1 / (1 - p_same)
Z = StandardScaler().fit_transform(X_eeg)
rng = np.random.default_rng(0)
adj_corr = np.mean([np.corrcoef(Z[i], Z[i + 1])[0, 1] for i in range(len(Z) - 1)])
rand_idx = rng.integers(0, len(Z), size=(len(Z) - 1, 2))
rand_corr = np.mean([np.corrcoef(Z[a], Z[b])[0, 1] for a, b in rand_idx])
print("\nRow-order check:")
print(f"  Mean label run length: {mean_run:.2f} "
      f"(about {expected_run_shuffled:.2f} if rows were shuffled)")
print(f"  Feature correlation, neighbouring rows: {adj_corr:.3f} | "
      f"random rows: {rand_corr:.3f}")

# ------------------------------------------------------------------
# Build the ECG pairings
# ------------------------------------------------------------------
pair_rng = np.random.default_rng(42)
# Random pairing: any beat for any EEG row
ecg_random = beats[pair_rng.integers(0, len(beats), size=len(y))]
# Label-matched pairing: emotion class k always gets beats of beat class k
ecg_matched = np.empty((len(y), beats.shape[1]))
for k in range(len(classes)):
    pool = np.where(beat_class == k)[0]
    rows = np.where(y == k)[0]
    ecg_matched[rows] = beats[pair_rng.choice(pool, size=len(rows))]

CONDITIONS = {
    "EEG only": X_eeg,
    "ECG only (random pairing)": ecg_random,
    "EEG + ECG (random pairing)": np.hstack([X_eeg, ecg_random]),
    "ECG only (label-matched pairing)": ecg_matched,
    "EEG + ECG (label-matched pairing)": np.hstack([X_eeg, ecg_matched]),
}


def models():
    return {
        "LogReg": make_pipeline(StandardScaler(),
                                LogisticRegression(C=1.0, max_iter=5000)),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                               random_state=0),
    }


def score(model, X, tr, te):
    model.fit(X[tr], y[tr])
    p = model.predict(X[te])
    return accuracy_score(y[te], p), f1_score(y[te], p, average="macro")


# Splits
random_splits = []
for s in SEEDS:   # 70 / 15 / 15 like the paper; we score on the 15% test part
    tr, rest = train_test_split(np.arange(len(y)), test_size=0.30,
                                stratify=y, random_state=s)
    _, te = train_test_split(rest, test_size=0.50, stratify=y[rest],
                             random_state=s)
    random_splits.append((tr, te))
# Contiguous blocks WITHIN each class: class k's rows (in file order) are cut
# into N_BLOCKS consecutive chunks; fold b tests on chunk b of every class.
# Neighbouring (overlapping) windows then stay on the same side of the split,
# while every fold still contains all three classes.
block_id = np.empty(len(y), dtype=int)
for k in range(len(classes)):
    idx = np.where(y == k)[0]
    block_id[idx] = np.arange(len(idx)) * N_BLOCKS // len(idx)
block_splits = [(np.where(block_id != b)[0], np.where(block_id == b)[0])
                for b in range(N_BLOCKS)]

# ------------------------------------------------------------------
# Run everything
# ------------------------------------------------------------------
rows = []
for cond, X in CONDITIONS.items():
    for split_name, splits in [("random 70/15/15", random_splits),
                               ("contiguous blocks", block_splits)]:
        for mname in ["LogReg", "RandomForest"]:
            accs, f1s = [], []
            for tr, te in splits:
                a, f = score(models()[mname], X, tr, te)
                accs.append(a)
                f1s.append(f)
            rows.append({"condition": cond, "split": split_name, "model": mname,
                         "accuracy_mean": np.mean(accs),
                         "accuracy_std": np.std(accs),
                         "macro_f1_mean": np.mean(f1s), "n_runs": len(accs)})
            print(f"{cond:36s} | {split_name:17s} | {mname:12s} | "
                  f"acc {np.mean(accs):.3f} +/- {np.std(accs):.3f} | "
                  f"F1 {np.mean(f1s):.3f}")

res = pd.DataFrame(rows)
res.to_csv(f"{OUT_DIR}/summary.csv", index=False)
with open(f"{OUT_DIR}/config.json", "w") as f:
    json.dump({"eeg_csv": EEG_CSV, "ecg_csv": ECG_CSV, "seeds": SEEDS,
               "n_blocks": N_BLOCKS, "classes": classes,
               "pairing_seed": 42,
               "row_order_check": {"mean_label_run": mean_run,
                                   "expected_run_if_shuffled": expected_run_shuffled,
                                   "neighbour_corr": adj_corr,
                                   "random_corr": rand_corr}}, f, indent=2)

print("\n" + "=" * 70)
print(res.pivot_table(index="condition", columns=["split", "model"],
                      values="accuracy_mean").round(3).to_string())
print("=" * 70)
print(f"Chance level (3 classes, majority): {np.bincount(y).max() / len(y):.3f}")
print(f"Total time: {time.time() - t0:.0f}s | Saved to {OUT_DIR}/")
