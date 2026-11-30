"""
EXPERIMENT B - QUANTUM vs PARAMETER-MATCHED CLASSICAL ON DREAMER (LOSO)

The core question of the paper: on genuinely paired EEG-ECG data, under
honest subject-independent evaluation, does the base paper's quantum
circuit add anything over classical models of the same size?

Data: v2 features (last 60 s of each clip), averaged per trial
      (labels are per trial; averaging loses no signal - checked).
Input pipeline (identical for all models, fitted on training subjects only):
      features -> StandardScaler -> PCA to 64 dims -> L2-normalised
Models (same as Experiment A):
  1. Quantum 6 qubits x 8 layers, amplitude encoding (base paper circuit)
  2. Classical MLP 64 -> 2 -> 2 (tanh), similar parameter count
  3. Classical linear 64 -> 2
  4. Quantum with frozen random circuit (only the output layer trained)
  5. Reference: logistic regression (scikit-learn, fixed settings)

Protocol:
  - 23 outer folds: each subject is the test subject once.
  - Inside each fold, 3 of the 22 training subjects are a VALIDATION set,
    used only to choose the best epoch. Test subject never used for choices.
  - 3 random seeds per model. Class-balanced loss.
  - Metrics on all 414 trials: balanced accuracy, macro-F1, AUROC.
  - Paired Wilcoxon signed-rank test across the 23 subjects
    (quantum vs each classical model).

Speed: folds run in parallel on CPU cores (quantum simulator is CPU-only;
the classical models are so small that a GPU would be slower).

Usage:
  python experiments/dreamer_quantum_loso.py
  python experiments/dreamer_quantum_loso.py --features fusion   (EEG + ECG bc)
  python experiments/dreamer_quantum_loso.py --target arousal

Output: results/dreamer_quantum_loso_<target>_<features>/
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/dreamer_features_v2/dreamer_v2_last60.csv")
ap.add_argument("--target", default="valence", choices=["valence", "arousal", "dominance"])
ap.add_argument("--features", default="eeg", choices=["eeg", "fusion"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--jobs", type=int, default=0, help="parallel workers (0 = auto)")
args = ap.parse_args()

OUT_DIR = f"results/dreamer_quantum_loso_{args.target}_{args.features}"
SEEDS = list(range(args.seeds))
EPOCHS, BATCH, LR = args.epochs, 32, 0.01
N_QUBITS, N_LAYERS, N_VAL_SUBJECTS = 6, 8, 3
MODEL_NAMES = ["Quantum 6q x 8L", "Classical MLP 64-2-2", "Classical linear 64-2",
               "Quantum frozen circuit", "LogReg (reference)"]


# ------------------------------------------------------------------
# Data: trial-level features
# ------------------------------------------------------------------
def load_trials():
    df = pd.read_csv(args.csv)
    eeg_cols = [c for c in df.columns if c.startswith("eeg_")]
    ecg_cols = [c for c in df.columns if c.startswith("ecg_")]
    feats = pd.DataFrame(np.log1p(df[eeg_cols].clip(lower=0).values),
                         columns=eeg_cols)
    if args.features == "fusion":
        bc = df[ecg_cols].values - df[["base_" + c for c in ecg_cols]].values
        feats = pd.concat([feats, pd.DataFrame(bc, columns=ecg_cols)], axis=1)
    feats["subject_id"] = df["subject_id"].values
    feats["trial_id"] = df["trial_id"].values
    feats["score"] = df[f"score_{args.target}"].values
    t = feats.groupby(["subject_id", "trial_id"]).mean().reset_index()
    X = t.drop(columns=["subject_id", "trial_id", "score"]).values
    y = (t["score"].values > 3).astype(int)
    return X, y, t["subject_id"].values, t["trial_id"].values


# ------------------------------------------------------------------
# One outer fold (runs in its own process)
# ------------------------------------------------------------------
def run_fold(test_subject, X, y, groups):
    import pennylane as qml
    import torch
    import torch.nn as nn
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(1)

    subjects = np.sort(np.unique(groups))
    others = [s for s in subjects if s != test_subject]
    k = others.index(min(others, key=lambda s: (s - test_subject) % 100))
    val_subjects = [others[(k + i) % len(others)] for i in range(N_VAL_SUBJECTS)]
    te = groups == test_subject
    va = np.isin(groups, val_subjects)
    tr = ~te & ~va
    trval = ~te

    def pipeline(fit_idx):
        sc = StandardScaler().fit(X[fit_idx])
        pca = PCA(n_components=64, random_state=0).fit(sc.transform(X[fit_idx]))

        def f(idx):
            Z = pca.transform(sc.transform(X[idx]))
            return Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-12)
        return f

    f = pipeline(tr)
    Xtr, Xva, Xte = (torch.tensor(f(m), dtype=torch.float64) for m in (tr, va, te))
    ytr = torch.tensor(y[tr])
    w = torch.tensor(len(y[tr]) / (2 * np.bincount(y[tr], minlength=2).clip(1)),
                     dtype=torch.float64)

    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), normalize=True)
        for layer in range(N_LAYERS):
            for q in range(N_QUBITS):
                qml.RY(weights[layer, q, 0], wires=q)
            for q in range(N_QUBITS):
                qml.CNOT(wires=[q, (q + 1) % N_QUBITS])
            for q in range(N_QUBITS):
                qml.RZ(weights[layer, q, 1], wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(N_QUBITS)]

    class Quantum(nn.Module):
        def __init__(self, frozen):
            super().__init__()
            self.weights = nn.Parameter(
                torch.rand(N_LAYERS, N_QUBITS, 2, dtype=torch.float64) * 2 * np.pi,
                requires_grad=not frozen)
            self.head = nn.Linear(N_QUBITS, 2).double()

        def forward(self, x):
            return self.head(torch.stack(circuit(x, self.weights), dim=1))

    makers = {
        "Quantum 6q x 8L": lambda: Quantum(False),
        "Classical MLP 64-2-2": lambda: nn.Sequential(
            nn.Linear(64, 2), nn.Tanh(), nn.Linear(2, 2)).double(),
        "Classical linear 64-2": lambda: nn.Linear(64, 2).double(),
        "Quantum frozen circuit": lambda: Quantum(True),
    }

    def probs(model, Xt):
        model.eval()
        with torch.no_grad():
            return torch.softmax(model(Xt), 1)[:, 1].numpy()

    out = []
    for seed in SEEDS:
        for name, make in makers.items():
            torch.manual_seed(seed)
            model = make()
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
            loss_fn = nn.CrossEntropyLoss(weight=w)
            best, best_state, best_ep = -1, None, 0
            for ep in range(EPOCHS):
                model.train()
                perm = torch.randperm(len(ytr))
                for i in range(0, len(perm), BATCH):
                    b = perm[i:i + BATCH]
                    opt.zero_grad()
                    loss_fn(model(Xtr[b]), ytr[b]).backward()
                    opt.step()
                pv = probs(model, Xva)
                score = balanced_accuracy_score(y[va], pv >= 0.5)
                if score > best:
                    best, best_ep = score, ep + 1
                    best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
            model.load_state_dict(best_state)
            out.append({"subject": int(test_subject), "seed": seed, "model": name,
                        "best_epoch": best_ep, "val_ba": best,
                        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "trial_idx": np.where(te)[0].tolist(),
                        "prob": probs(model, Xte).tolist()})
        # Reference: logistic regression, fixed settings, all 22 subjects
        g = pipeline(trval)
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        lr.fit(g(trval), y[trval])
        out.append({"subject": int(test_subject), "seed": seed,
                    "model": "LogReg (reference)", "best_epoch": 0, "val_ba": np.nan,
                    "params": 65, "trial_idx": np.where(te)[0].tolist(),
                    "prob": lr.predict_proba(g(te))[:, 1].tolist()})
    return out


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    X, y, groups, trials = load_trials()
    subjects = np.sort(np.unique(groups))
    jobs = args.jobs or max(1, min(len(subjects), (os.cpu_count() or 2) - 2))

    print("=" * 70)
    print(f"EXPERIMENT B - DREAMER {args.target}, features={args.features}")
    print("=" * 70)
    print(f"Trials: {len(y)} | Subjects: {len(subjects)} | features: {X.shape[1]} | "
          f"high-{args.target} rate: {y.mean():.3f}")
    print(f"Seeds: {SEEDS} | epochs: {EPOCHS} | parallel workers: {jobs}")
    print("Running 23 folds in parallel (progress below)...", flush=True)

    results = Parallel(n_jobs=jobs, verbose=10)(
        delayed(run_fold)(s, X, y, groups) for s in subjects)
    runs = [r for fold in results for r in fold]

    # Collect out-of-fold probabilities per model and seed
    prob = {(m, s): np.full(len(y), np.nan) for m in MODEL_NAMES for s in SEEDS}
    for r in runs:
        prob[(r["model"], r["seed"])][r["trial_idx"]] = r["prob"]

    summary, per_subject = [], []
    for m in MODEL_NAMES:
        bas, f1s, aucs = [], [], []
        for s in SEEDS:
            p = prob[(m, s)]
            bas.append(balanced_accuracy_score(y, p >= 0.5))
            f1s.append(f1_score(y, p >= 0.5, average="macro"))
            aucs.append(roc_auc_score(y, p))
        params = next(r["params"] for r in runs if r["model"] == m)
        summary.append({"model": m, "params": params,
                        "balanced_acc_mean": np.mean(bas), "balanced_acc_std": np.std(bas),
                        "macro_f1_mean": np.mean(f1s), "auroc_mean": np.mean(aucs)})
        for subj in subjects:
            k = groups == subj
            acc = np.mean([accuracy_score(y[k], prob[(m, s)][k] >= 0.5) for s in SEEDS])
            per_subject.append({"model": m, "subject": int(subj), "accuracy": acc})

    summary = pd.DataFrame(summary)
    per_subject = pd.DataFrame(per_subject)

    # Paired tests across subjects: quantum vs each other model
    q = per_subject[per_subject.model == "Quantum 6q x 8L"].sort_values("subject").accuracy.values
    tests = []
    for m in MODEL_NAMES[1:]:
        o = per_subject[per_subject.model == m].sort_values("subject").accuracy.values
        diff = q - o
        p = wilcoxon(q, o).pvalue if np.any(diff != 0) else 1.0
        tests.append({"comparison": f"Quantum vs {m}",
                      "mean_diff_accuracy": diff.mean(), "wilcoxon_p": p})
    tests = pd.DataFrame(tests)

    summary.to_csv(f"{OUT_DIR}/summary.csv", index=False)
    per_subject.to_csv(f"{OUT_DIR}/per_subject.csv", index=False)
    tests.to_csv(f"{OUT_DIR}/paired_tests.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("trial_idx", "prob")}
                  for r in runs]).to_csv(f"{OUT_DIR}/runs.csv", index=False)
    with open(f"{OUT_DIR}/config.json", "w") as fh:
        json.dump({**vars(args), "seeds": SEEDS, "batch": BATCH, "lr": LR,
                   "qubits": N_QUBITS, "layers": N_LAYERS,
                   "val_subjects_per_fold": N_VAL_SUBJECTS,
                   "input": "trial-mean features -> scaler -> PCA64 -> L2 (fit on train subjects)",
                   "selection": "best epoch by validation-subject balanced accuracy"},
                  fh, indent=2)

    print("\n" + "=" * 70)
    print(summary.round(3).to_string(index=False))
    print("-" * 70)
    print(tests.round(4).to_string(index=False))
    print("=" * 70)
    print(f"Total time: {(time.time() - t0) / 60:.1f} min | Saved to {OUT_DIR}/")
