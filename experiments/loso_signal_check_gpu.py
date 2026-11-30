"""
LOSO SIGNAL CHECK - GPU VERSION  (Step 1 of the leakage-controlled re-evaluation)

Same experiment as experiments/loso_signal_check.py, but the logistic
regression is written in PyTorch so it runs on the RTX GPU. All 23 LOSO
folds and all label-shuffle (permutation) runs are trained AT THE SAME
TIME as one batch, instead of one after another.

The model is mathematically the same as scikit-learn's
LogisticRegression(C=1.0, class_weight="balanced"): the same L2 penalty,
the intercept is not penalised, and it is solved exactly with Newton's
method, so the results should match the CPU version.

Protocol (fixed in advance, nothing is tuned on test subjects):
  - Data: pairing == "correct" only (4,140 windows, 23 subjects).
  - 23 folds: each subject is the test subject exactly once.
  - Scaling statistics come from the 22 training subjects only.
  - Fixed settings, no hyperparameter or checkpoint selection.
  - Window probabilities are averaged per trial -> 414 trial-level
    predictions are scored.
  - Chance level: trial labels shuffled within each subject, full LOSO
    repeated N times (permutation test).

Usage:
  python experiments/loso_signal_check_gpu.py          (100 permutations)
  python experiments/loso_signal_check_gpu.py 1000     (1000 permutations)

Output: results/loso_signal_check/  (summary CSV, per-subject CSV, JSON)
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
CSV = "data/dreamer_features/dreamer_valence_paired_all.csv"
OUT_DIR = "results/loso_signal_check"
SEED = 42
N_PERMUTATIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
N_BOOTSTRAP = 2000
C = 1.0                 # same as sklearn default
NEWTON_ITERS = 25       # Newton's method converges in ~8-12 steps
CHUNK = 8               # label sets per GPU batch (lower it if out of memory)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64   # exact maths, same precision as scikit-learn
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
df = pd.read_csv(CSV)
df = df[df["pairing"] == "correct"].reset_index(drop=True)

eeg_cols = [c for c in df.columns if c.startswith("eeg_")]
ecg_cols = [c for c in df.columns if c.startswith("ecg_")]

assert len(eeg_cols) == 70, f"Expected 70 EEG columns, got {len(eeg_cols)}"
assert len(ecg_cols) == 14, f"Expected 14 ECG columns, got {len(ecg_cols)}"
assert df["subject_id"].nunique() == 23, "Expected 23 subjects"
assert df.groupby(["subject_id", "trial_id"])["label"].nunique().max() == 1, \
    "A trial has more than one label"

subjects = np.sort(df["subject_id"].unique())
F = len(subjects)
groups = df["subject_id"].values
fold_of_window = np.searchsorted(subjects, groups)          # 0..22

trial_codes, trial_index = np.unique(
    df["subject_id"].astype(str) + "_" + df["trial_id"].astype(str),
    return_inverse=True)
T = len(trial_codes)
trial_subject = (pd.Series(groups).groupby(trial_index).first().values)
y_window = df["label"].values.astype(int)
y_trial = pd.Series(y_window).groupby(trial_index).first().values

eeg_raw = df[eeg_cols].fillna(0).values
eeg_log = np.log1p(np.clip(eeg_raw, 0, None))
ecg = df[ecg_cols].fillna(0).values

FEATURE_SETS = {
    "EEG raw": eeg_raw,
    "EEG log1p": eeg_log,
    "ECG": ecg,
    "EEG log1p + ECG": np.hstack([eeg_log, ecg]),
}

print("=" * 70)
print("LOSO SIGNAL CHECK (GPU) - DREAMER valence")
print("=" * 70)
print("Device:", torch.cuda.get_device_name(0) if DEVICE.type == "cuda"
      else "CPU (no CUDA GPU found)")
print(f"Windows: {len(df)} | Subjects: {F} | Trials: {T}")
print(f"Positive (high valence) rate: {y_window.mean():.3f}")
print(f"Permutations per feature set: {N_PERMUTATIONS}")

# GPU tensors that never change
fold_t = torch.tensor(fold_of_window, device=DEVICE)
train_mask = (fold_t[None, :] != torch.arange(F, device=DEVICE)[:, None])  # [F,N]
trial_t = torch.tensor(trial_index, device=DEVICE)
trial_counts = torch.bincount(trial_t, minlength=T).to(DTYPE)


# ------------------------------------------------------------------
# Batched logistic regression (Newton's method) on the GPU
# ------------------------------------------------------------------
def build_fold_matrices(X_np):
    """Standardise X separately for each fold using TRAIN rows only.
    Returns Xs [F, N, d+1] (last column = 1 for the intercept)."""
    X = torch.tensor(X_np, dtype=DTYPE, device=DEVICE)               # [N,d]
    m = train_mask.to(DTYPE)                                          # [F,N]
    n_tr = m.sum(1, keepdim=True)
    mean = (m @ X) / n_tr                                             # [F,d]
    var = (m @ X**2) / n_tr - mean**2
    std = torch.sqrt(var.clamp_min(0))
    std[std == 0] = 1.0                                               # like sklearn
    Xs = (X[None] - mean[:, None]) / std[:, None]                     # [F,N,d]
    ones = torch.ones(F, X.shape[0], 1, dtype=DTYPE, device=DEVICE)
    return torch.cat([Xs, ones], dim=2)


def fit_predict(Xs, Y):
    """Xs [F,N,D], Y [K,N] (K label sets). Trains K*F models at once.
    Returns out-of-fold window probabilities [K,N]."""
    K, N = Y.shape
    D = Xs.shape[2]
    Yf = Y.to(DTYPE)[:, None, :]                                      # [K,1,N]
    m = train_mask.to(DTYPE)[None]                                    # [1,F,N]

    # class_weight="balanced": n_train / (2 * n_class), per model
    n_tr = m.sum(2)                                                   # [1,F]
    n_pos = (m * Yf).sum(2)                                           # [K,F]
    w_pos = n_tr / (2 * n_pos)
    w_neg = n_tr / (2 * (n_tr - n_pos))
    sw = m * (Yf * w_pos[..., None] + (1 - Yf) * w_neg[..., None])    # [K,F,N]

    reg = torch.ones(D, dtype=DTYPE, device=DEVICE)
    reg[-1] = 0.0                                                     # intercept not penalised
    W = torch.zeros(K, F, D, dtype=DTYPE, device=DEVICE)

    for _ in range(NEWTON_ITERS):
        z = torch.einsum("fnd,kfd->kfn", Xs, W)
        p = torch.sigmoid(z)
        grad = reg * W + C * torch.einsum("kfn,fnd->kfd", sw * (p - Yf), Xs)
        h = C * sw * p * (1 - p)                                      # [K,F,N]
        H = torch.einsum("kfn,fnd,fne->kfde", h, Xs, Xs)
        H = H + torch.diag_embed(reg + 1e-10)[None, None]
        step = torch.linalg.solve(H, grad.unsqueeze(-1)).squeeze(-1)
        W = W - step
        if step.abs().max() < 1e-9:
            break

    # Out-of-fold prediction: each window uses the model of its own fold
    z_all = torch.einsum("fnd,kfd->kfn", Xs, W)                       # [K,F,N]
    idx = fold_t[None, None, :].expand(K, 1, N)
    return torch.sigmoid(z_all.gather(1, idx).squeeze(1))             # [K,N]


def trial_probs(window_probs):
    """Average window probabilities within each trial. [K,N] -> [K,T]"""
    K = window_probs.shape[0]
    out = torch.zeros(K, T, dtype=DTYPE, device=DEVICE)
    out.index_add_(1, trial_t, window_probs)
    return out / trial_counts


def balanced_acc_torch(prob, y):
    """prob [K,T], y [K,T] -> balanced accuracy per row [K]"""
    pred = (prob >= 0.5)
    y = y.bool()
    tpr = (pred & y).sum(1) / y.sum(1)
    tnr = (~pred & ~y).sum(1) / (~y).sum(1)
    return ((tpr + tnr) / 2).cpu().numpy()


def permuted_trial_labels(n):
    """n label sets: trial labels shuffled within each subject."""
    out = np.empty((n, T), dtype=int)
    for i in range(n):
        y = y_trial.copy()
        for s in subjects:
            idx = np.where(trial_subject == s)[0]
            y[idx] = rng.permutation(y[idx])
        out[i] = y
    return out


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "mcc": matthews_corrcoef(y, pred),
        "auroc": roc_auc_score(y, prob),
    }


def bootstrap_ci(y, prob):
    """95% CI of balanced accuracy, resampling SUBJECTS (not trials)."""
    pred = prob >= 0.5
    cnt = np.zeros((F, 4))   # tp, fn, tn, fp per subject
    for i, s in enumerate(subjects):
        k = trial_subject == s
        yt, pt = y[k] == 1, pred[k]
        cnt[i] = [(yt & pt).sum(), (yt & ~pt).sum(),
                  (~yt & ~pt).sum(), (~yt & pt).sum()]
    picks = rng.integers(0, F, size=(N_BOOTSTRAP, F))
    tot = cnt[picks].sum(1)
    ok = ((tot[:, 0] + tot[:, 1]) > 0) & ((tot[:, 2] + tot[:, 3]) > 0)
    tot = tot[ok]
    ba = (tot[:, 0] / (tot[:, 0] + tot[:, 1]) +
          tot[:, 2] / (tot[:, 2] + tot[:, 3])) / 2
    return np.percentile(ba, [2.5, 97.5])


# ------------------------------------------------------------------
# Majority-class baseline
# ------------------------------------------------------------------
base = metrics(y_trial, np.full(T, 0.4999))      # always predicts class 0
print(f"\nMajority baseline: accuracy {base['accuracy']:.3f}, "
      f"balanced accuracy {base['balanced_accuracy']:.3f}")

summary = [{"feature_set": "Majority baseline", **base, "auroc": 0.5,
            "ba_ci_low": 0.5, "ba_ci_high": 0.5,
            "perm_mean_ba": np.nan, "perm_p_value": np.nan}]
per_subject = []

# Label sets: row 0 = real labels, rows 1.. = shuffled
perm_trial = permuted_trial_labels(N_PERMUTATIONS)
all_trial_labels = np.vstack([y_trial[None], perm_trial])          # [1+P, T]
all_window_labels = all_trial_labels[:, trial_index]                # [1+P, N]

# ------------------------------------------------------------------
# Main loop
# ------------------------------------------------------------------
total_start = time.time()
for name, X in FEATURE_SETS.items():
    start = time.time()
    Xs = build_fold_matrices(X)

    probs_trial = []
    for a in range(0, len(all_window_labels), CHUNK):
        Y = torch.tensor(all_window_labels[a:a + CHUNK], device=DEVICE)
        probs_trial.append(trial_probs(fit_predict(Xs, Y)))
    probs_trial = torch.cat(probs_trial)                            # [1+P, T]

    ba_all = balanced_acc_torch(
        probs_trial, torch.tensor(all_trial_labels, device=DEVICE))
    real_prob = probs_trial[0].cpu().numpy()
    m = metrics(y_trial, real_prob)
    perm_ba = ba_all[1:]
    p = (1 + np.sum(perm_ba >= m["balanced_accuracy"])) / (1 + len(perm_ba))
    lo, hi = bootstrap_ci(y_trial, real_prob)

    for s in subjects:
        k = trial_subject == s
        yt, pt = y_trial[k], (real_prob[k] >= 0.5).astype(int)
        per_subject.append({
            "feature_set": name, "subject": int(s), "n_trials": int(k.sum()),
            "positive_rate": yt.mean(), "accuracy": accuracy_score(yt, pt),
            "balanced_accuracy": (balanced_accuracy_score(yt, pt)
                                  if len(np.unique(yt)) == 2 else np.nan),
        })

    summary.append({"feature_set": name, **m, "ba_ci_low": lo,
                    "ba_ci_high": hi, "perm_mean_ba": perm_ba.mean(),
                    "perm_p_value": p})

    print(f"\n{name}  ({time.time() - start:.1f}s)")
    print(f"  Balanced accuracy: {m['balanced_accuracy']:.3f}  "
          f"(95% CI {lo:.3f}-{hi:.3f})")
    print(f"  Accuracy {m['accuracy']:.3f} | Macro-F1 {m['macro_f1']:.3f} | "
          f"MCC {m['mcc']:.3f} | AUROC {m['auroc']:.3f}")
    print(f"  Shuffled-label mean BA: {perm_ba.mean():.3f} | "
          f"permutation p = {p:.4f}")

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
pd.DataFrame(summary).to_csv(f"{OUT_DIR}/summary.csv", index=False)
pd.DataFrame(per_subject).to_csv(f"{OUT_DIR}/per_subject.csv", index=False)
with open(f"{OUT_DIR}/config.json", "w") as f:
    json.dump({"script": "loso_signal_check_gpu.py", "csv": CSV, "seed": SEED,
               "device": str(DEVICE), "n_permutations": N_PERMUTATIONS,
               "n_bootstrap": N_BOOTSTRAP,
               "model": "L2 logistic regression (Newton), equivalent to "
                        "sklearn LogisticRegression(C=1.0, class_weight='balanced')",
               "evaluation": "23-fold LOSO, trial-level (mean window prob)",
               "n_trials_scored": int(T)}, f, indent=2)

print("\n" + "=" * 70)
print(pd.DataFrame(summary)[["feature_set", "balanced_accuracy", "ba_ci_low",
                             "ba_ci_high", "auroc", "perm_p_value"]]
      .round(4).to_string(index=False))
print("=" * 70)
print(f"Total time: {time.time() - total_start:.1f}s")
print(f"Saved to {OUT_DIR}/")
