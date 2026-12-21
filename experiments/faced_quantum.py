"""
EXPERIMENT B2 - QUANTUM vs PARAMETER-MATCHED CLASSICAL ON FACED (123 subjects)

Same models and rules as experiments/dreamer_quantum_loso.py, on FACED, under the
two protocols of experiments/faced_signal_check.py (fixed before running):
  P1  Cross-subject: 10 subject folds (test people unseen)
  P2  Cross-subject + cross-clip: 10 subject folds x 4 clip folds
      (test people AND test clips unseen)

Data: FACED DE features, mean over 30 s, 30 EEG channels x 5 bands = 150 features;
      valence by clip category (negative 0 / positive 1, neutral dropped), 24 trials/subject.
Input pipeline (all models, fitted on training data only):
      StandardScaler -> PCA to 64 -> L2 normalisation
Models:
  1. Quantum 6 qubits x 8 layers, amplitude encoding (base paper circuit)
  2. Classical MLP 64 -> 2 -> 2 (tanh), similar parameter count
  3. Classical linear 64 -> 2
  4. Quantum with frozen random circuit (only output layer trained)
  5. Reference logistic regression (fixed, no epochs)
Epoch selection: 12 training subjects held out as validation (never the test people).
Training: Adam lr 0.01, batch 64, 40 epochs, class-weighted cross-entropy, 3 seeds.
Stats: balanced accuracy over all test trials (mean +- s.d. over seeds);
       paired Wilcoxon across the 123 subjects (per-subject accuracy, seed mean).
CPU only (quantum simulator); folds run in parallel.

Usage:  python experiments/faced_quantum.py --jobs 10
Output: results/faced_quantum/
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
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="data/faced/EEG_Features/DE")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--jobs", type=int, default=10)
args = ap.parse_args()
OUT = "results/faced_quantum"
SEED = 42
SEEDS = list(range(args.seeds))
N_QUBITS, N_LAYERS, BATCH, LR, N_VAL = 6, 8, 64, 0.01, 12
MODELS = ["Quantum 6q x 8L", "Classical MLP 64-2-2", "Classical linear 64-2",
          "Quantum frozen circuit", "LogReg (reference)"]


# ------------------------------------------------------------------ data (same as faced_signal_check)
def load():
    files = sorted(glob.glob(os.path.join(args.dir, "sub*.pkl*")),
                   key=lambda f: int(re.search(r"sub(\d+)", os.path.basename(f)).group(1)))
    assert files, f"No files in {args.dir}"
    Xs, ids = [], []
    for f in files:
        with open(f, "rb") as fh:
            a = np.asarray(pickle.load(fh), dtype=float)
        assert a.ndim == 4 and a.shape[0] == 28, a.shape
        band_ax = [ax for ax in (1, 2, 3) if a.shape[ax] == 5][0]
        chan_ax = [ax for ax in (1, 2, 3) if a.shape[ax] == 32][0]
        time_ax = ({1, 2, 3} - {band_ax, chan_ax}).pop()
        a = np.moveaxis(a.mean(axis=time_ax, keepdims=True), (chan_ax, band_ax), (1, 2)).squeeze()
        Xs.append(a[:, :30, :].reshape(28, -1))
        ids.append(int(re.search(r"sub(\d+)", os.path.basename(f)).group(1)))
    lab = np.array([0] * 12 + [-1] * 4 + [1] * 12)
    keep = np.where(lab >= 0)[0]
    X = np.concatenate([x[keep] for x in Xs])
    y = np.tile(lab[keep], len(Xs))
    g = np.repeat(ids, len(keep))
    clip = np.tile(keep, len(Xs))
    return X, y, g, clip, keep


def make_folds(g, clip, keep):
    rng = np.random.default_rng(SEED)              # identical folds to faced_signal_check.py
    subjects = np.unique(g)
    subj_fold = dict(zip(rng.permutation(subjects), np.arange(len(subjects)) % 10))
    neg, pos = keep[:12], keep[12:]
    clip_fold = {}
    for arr in (rng.permutation(neg), rng.permutation(pos)):
        for i, c in enumerate(arr):
            clip_fold[c] = i % 4
    sf = np.array([subj_fold[s] for s in g])
    cf = np.array([clip_fold[c] for c in clip])
    units = [("P1", k, -1) for k in range(10)] + [("P2", k, c) for k in range(10) for c in range(4)]
    return sf, cf, units


# ------------------------------------------------------------------ one unit (runs in its own process)
def run_unit(proto, k, c, X, y, g, sf, cf):
    import pennylane as qml
    import torch
    import torch.nn as nn
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(1)

    if proto == "P1":
        train_all, te = sf != k, sf == k
    else:
        train_all, te = (sf != k) & (cf != c), (sf == k) & (cf == c)
    rng = np.random.default_rng(SEED + 1000 * k + max(c, 0))
    val_subj = rng.choice(np.unique(g[train_all]), N_VAL, replace=False)
    va = train_all & np.isin(g, val_subj)
    tr = train_all & ~va

    def pipe(fit):
        sc = StandardScaler().fit(X[fit])
        pca = PCA(64, random_state=0).fit(sc.transform(X[fit]))

        def f(m):
            Z = pca.transform(sc.transform(X[m]))
            return Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-12)
        return f

    f = pipe(tr)
    Xtr, Xva, Xte = (torch.tensor(f(m), dtype=torch.float64) for m in (tr, va, te))
    ytr = torch.tensor(y[tr])
    w = torch.tensor(len(y[tr]) / (2 * np.bincount(y[tr], minlength=2)), dtype=torch.float64)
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
            self.weights = nn.Parameter(torch.rand(N_LAYERS, N_QUBITS, 2, dtype=torch.float64)
                                        * 2 * np.pi, requires_grad=not frozen)
            self.head = nn.Linear(N_QUBITS, 2).double()

        def forward(self, x):
            return self.head(torch.stack(circuit(x, self.weights), dim=1))

    makers = {
        "Quantum 6q x 8L": lambda: Quantum(False),
        "Classical MLP 64-2-2": lambda: nn.Sequential(nn.Linear(64, 2), nn.Tanh(),
                                                      nn.Linear(2, 2)).double(),
        "Classical linear 64-2": lambda: nn.Linear(64, 2).double(),
        "Quantum frozen circuit": lambda: Quantum(True),
    }

    def pred(model, Xt):
        model.eval()
        with torch.no_grad():
            return model(Xt).argmax(1).numpy()

    out = []
    te_idx = np.where(te)[0].tolist()
    for seed in SEEDS:
        for name, make in makers.items():
            torch.manual_seed(seed)
            model = make()
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
            loss_fn = nn.CrossEntropyLoss(weight=w)
            best, state = -1, None
            for _ in range(args.epochs):
                model.train()
                perm = torch.randperm(len(ytr))
                for i in range(0, len(perm), BATCH):
                    b = perm[i:i + BATCH]
                    opt.zero_grad()
                    loss_fn(model(Xtr[b]), ytr[b]).backward()
                    opt.step()
                sc_ = balanced_accuracy_score(y[va], pred(model, Xva))
                if sc_ > best:
                    best, state = sc_, {kk: v.clone() for kk, v in model.state_dict().items()}
            model.load_state_dict(state)
            out.append({"proto": proto, "seed": seed, "model": name, "idx": te_idx,
                        "pred": pred(model, Xte).tolist(),
                        "params": sum(p.numel() for p in model.parameters() if p.requires_grad)})
        g2 = pipe(train_all)
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        lr.fit(g2(train_all), y[train_all])
        out.append({"proto": proto, "seed": seed, "model": "LogReg (reference)", "idx": te_idx,
                    "pred": lr.predict(g2(te)).tolist(), "params": 65})
    return out


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    X, y, g, clip, keep = load()
    sf, cf, units = make_folds(g, clip, keep)
    subjects = np.unique(g)
    print(f"FACED | subjects {len(subjects)} | trials {len(y)} | units {len(units)} | "
          f"seeds {SEEDS} | epochs {args.epochs} | workers {args.jobs}", flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(run_unit)(p, k, c, X, y, g, sf, cf) for p, k, c in units)
    runs = [r for u in res for r in u]

    rows, tests = [], []
    names = {"P1": "Cross-subject", "P2": "Cross-subject + cross-clip"}
    for proto in ("P1", "P2"):
        persub = {}
        for m in MODELS:
            preds = {s: np.full(len(y), -1) for s in SEEDS}
            for r in runs:
                if r["proto"] == proto and r["model"] == m:
                    preds[r["seed"]][r["idx"]] = r["pred"]
            bas = [balanced_accuracy_score(y, preds[s]) for s in SEEDS]
            persub[m] = np.array([np.mean([np.mean(preds[s][g == j] == y[g == j]) for s in SEEDS])
                                  for j in subjects])
            params = next(r["params"] for r in runs if r["model"] == m)
            rows.append({"protocol": names[proto], "model": m, "params": params,
                         "balanced_acc_mean": np.mean(bas), "balanced_acc_std": np.std(bas)})
        q = persub["Quantum 6q x 8L"]
        for m in MODELS[1:]:
            d = q - persub[m]
            tests.append({"protocol": names[proto], "comparison": f"Quantum vs {m}",
                          "mean_diff_accuracy": d.mean(),
                          "wilcoxon_p": wilcoxon(q, persub[m]).pvalue if np.any(d != 0) else 1.0})
    summary, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    summary.to_csv(f"{OUT}/summary.csv", index=False)
    tests.to_csv(f"{OUT}/paired_tests.csv", index=False)
    with open(f"{OUT}/config.json", "w") as fh:
        json.dump({**vars(args), "seed": SEED, "seeds": SEEDS, "batch": BATCH, "lr": LR,
                   "qubits": N_QUBITS, "layers": N_LAYERS, "val_subjects": N_VAL,
                   "input": "DE trial mean -> scaler -> PCA64 -> L2"}, fh, indent=2)
    print("\n" + summary.round(3).to_string(index=False))
    print("-" * 70)
    print(tests.round(4).to_string(index=False))
    print(f"Total {(time.time() - t0) / 60:.1f} min -> {OUT}/")
