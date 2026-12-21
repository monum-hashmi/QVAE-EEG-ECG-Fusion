"""
EXPERIMENT B3 - QUANTUM vs CLASSICAL WITH AN EQUAL TUNING BUDGET (FACED, P1)
Pre-registered before running; commit this file first.

Answers the reviewer question "was the quantum model just untuned?" and
"does the result hold for other common circuit designs?"

Data / folds: FACED valence, trial-mean DE features, the same 10 subject folds as
faced_signal_check.py / faced_quantum.py, unseen-people protocol (P1).
Validation: 12 training subjects per fold (never the test people).

Model families (each quantum model has a classical counterpart on the SAME input):
  Amplitude family, input = PCA-64, L2-normalised
    Q-amp      6 qubits, amplitude encoding, 8 x [RY, CNOT ring, RZ]   (110 params)
    C-lin64    linear 64 -> 2                                          (130 params)
    C-mlp64    MLP 64 -> 2 -> 2 (tanh)                                 (136 params)
  Angle family, input = PCA-6, scaled to [0, pi] with training-set ranges
    Q-angle    6 qubits, RY angle encoding, 8 x [RY, CNOT ring, RZ]    (110 params)
    Q-reup     6 qubits, data re-uploading: 4 x [RY(x) encoding, RY, CNOT ring, RZ] (62)
    C-mlp6     MLP 6 -> 8 -> 2 (tanh)                                  (74 params)

Equal tuning budget for EVERY model: learning rate in {0.003, 0.01, 0.03}, up to 40
epochs, the best (learning rate, epoch) chosen on validation balanced accuracy only.
Adam, batch 64, class-weighted cross-entropy, 2 seeds.
Stats: test balanced accuracy (mean +- s.d. over seeds); paired Wilcoxon across the
123 subjects for each quantum model vs the classical models of its family.

CPU only (quantum simulator), folds x learning rates in parallel.
Usage:  python experiments/faced_quantum_tuned.py --jobs 10
Output: results/faced_quantum_tuned/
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
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--lrs", default="0.003,0.01,0.03")
ap.add_argument("--jobs", type=int, default=10)
args = ap.parse_args()
OUT = "results/faced_quantum_tuned"
SEED, NQ, BATCH, N_VAL = 42, 6, 64, 12
SEEDS = list(range(args.seeds))
LRS = [float(x) for x in args.lrs.split(",")]
MODELS = ["Q-amp", "C-lin64", "C-mlp64", "Q-angle", "Q-reup", "C-mlp6"]
FAMILY = {"Q-amp": ["C-lin64", "C-mlp64"], "Q-angle": ["C-mlp6"], "Q-reup": ["C-mlp6"]}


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
    rng = np.random.default_rng(SEED)              # identical subject folds to earlier scripts
    subjects = np.unique(g)
    sf = dict(zip(rng.permutation(subjects), np.arange(len(subjects)) % 10))
    return X, y, g, np.array([sf[s] for s in g])


def run_unit(k, lr, X, y, g, sf):
    import pennylane as qml
    import torch
    import torch.nn as nn
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(1)

    train_all, te = sf != k, sf == k
    rng = np.random.default_rng(SEED + 1000 * k)
    val_subj = rng.choice(np.unique(g[train_all]), N_VAL, replace=False)
    va = train_all & np.isin(g, val_subj)
    tr = train_all & ~va
    sc = StandardScaler().fit(X[tr])
    Ztr, Zva, Zte = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
    p64 = PCA(64, random_state=0).fit(Ztr)
    amp = [p64.transform(z) for z in (Ztr, Zva, Zte)]
    amp = [a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12) for a in amp]
    p6 = PCA(6, random_state=0).fit(Ztr)
    ang = [p6.transform(z) for z in (Ztr, Zva, Zte)]
    lo, hi = ang[0].min(0), ang[0].max(0)
    ang = [np.clip((a - lo) / (hi - lo + 1e-12), 0, 1) * np.pi for a in ang]
    T = lambda a: torch.tensor(a, dtype=torch.float64)
    data = {"amp": [T(a) for a in amp], "ang": [T(a) for a in ang]}
    ytr = torch.tensor(y[tr])
    w = torch.tensor(len(y[tr]) / (2 * np.bincount(y[tr], minlength=2)), dtype=torch.float64)
    dev = qml.device("default.qubit", wires=NQ)

    def ring():
        for q in range(NQ):
            qml.CNOT(wires=[q, (q + 1) % NQ])

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def c_amp(x, W):
        qml.AmplitudeEmbedding(x, wires=range(NQ), normalize=True)
        for L in range(8):
            for q in range(NQ):
                qml.RY(W[L, q, 0], wires=q)
            ring()
            for q in range(NQ):
                qml.RZ(W[L, q, 1], wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(NQ)]

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def c_angle(x, W):
        for q in range(NQ):
            qml.RY(x[:, q], wires=q)
        for L in range(8):
            for q in range(NQ):
                qml.RY(W[L, q, 0], wires=q)
            ring()
            for q in range(NQ):
                qml.RZ(W[L, q, 1], wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(NQ)]

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def c_reup(x, W):
        for L in range(4):
            for q in range(NQ):
                qml.RY(x[:, q], wires=q)
                qml.RY(W[L, q, 0], wires=q)
            ring()
            for q in range(NQ):
                qml.RZ(W[L, q, 1], wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(NQ)]

    class Q(nn.Module):
        def __init__(self, circ, layers):
            super().__init__()
            self.circ = circ
            self.W = nn.Parameter(torch.rand(layers, NQ, 2, dtype=torch.float64) * 2 * np.pi)
            self.head = nn.Linear(NQ, 2).double()

        def forward(self, x):
            return self.head(torch.stack(self.circ(x, self.W), dim=1))

    spec = {
        "Q-amp": ("amp", lambda: Q(c_amp, 8)),
        "C-lin64": ("amp", lambda: nn.Linear(64, 2).double()),
        "C-mlp64": ("amp", lambda: nn.Sequential(nn.Linear(64, 2), nn.Tanh(), nn.Linear(2, 2)).double()),
        "Q-angle": ("ang", lambda: Q(c_angle, 8)),
        "Q-reup": ("ang", lambda: Q(c_reup, 4)),
        "C-mlp6": ("ang", lambda: nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 2)).double()),
    }

    def pred(model, Xt):
        model.eval()
        with torch.no_grad():
            return model(Xt).argmax(1).numpy()

    out = []
    for seed in SEEDS:
        for name, (inp, make) in spec.items():
            Xtr, Xva, Xte = data[inp]
            torch.manual_seed(seed)
            model = make()
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            loss_fn = nn.CrossEntropyLoss(weight=w)
            best, best_ep, best_pred = -1, 0, None
            for ep in range(args.epochs):
                model.train()
                perm = torch.randperm(len(ytr))
                for i in range(0, len(perm), BATCH):
                    b = perm[i:i + BATCH]
                    opt.zero_grad()
                    loss_fn(model(Xtr[b]), ytr[b]).backward()
                    opt.step()
                v = balanced_accuracy_score(y[va], pred(model, Xva))
                if v > best:
                    best, best_ep, best_pred = v, ep + 1, pred(model, Xte)
            out.append({"fold": k, "lr": lr, "seed": seed, "model": name, "val_ba": best,
                        "best_epoch": best_ep, "idx": np.where(te)[0].tolist(),
                        "pred": best_pred.tolist(),
                        "params": sum(p.numel() for p in model.parameters())})
    return out


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    X, y, g, sf = load()
    subjects = np.unique(g)
    units = [(k, lr) for k in range(10) for lr in LRS]
    print(f"FACED P1 | subjects {len(subjects)} | trials {len(y)} | units {len(units)} | "
          f"lrs {LRS} | seeds {SEEDS} | epochs {args.epochs} | workers {args.jobs}", flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=10)(delayed(run_unit)(k, lr, X, y, g, sf)
                                                 for k, lr in units)
    runs = pd.DataFrame([r for u in res for r in u])
    # choose the learning rate per (fold, seed, model) on validation only
    best = runs.loc[runs.groupby(["fold", "seed", "model"]).val_ba.idxmax()]
    rows, persub = [], {}
    for m in MODELS:
        bm = best[best.model == m]
        preds = {s: np.full(len(y), -1) for s in SEEDS}
        for _, r in bm.iterrows():
            preds[r.seed][r.idx] = r.pred
        bas = [balanced_accuracy_score(y, preds[s]) for s in SEEDS]
        persub[m] = np.array([np.mean([np.mean(preds[s][g == j] == y[g == j]) for s in SEEDS])
                              for j in subjects])
        rows.append({"model": m, "params": int(bm.params.iloc[0]),
                     "balanced_acc_mean": np.mean(bas), "balanced_acc_std": np.std(bas),
                     "chosen_lrs": "/".join(f"{v:g}" for v in sorted(bm.lr.unique()))})
    tests = []
    for q, others in FAMILY.items():
        for o in others:
            d = persub[q] - persub[o]
            tests.append({"comparison": f"{q} vs {o}", "mean_diff_accuracy": d.mean(),
                          "wilcoxon_p": wilcoxon(persub[q], persub[o]).pvalue if np.any(d != 0) else 1.0})
    summary, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    summary.to_csv(f"{OUT}/summary.csv", index=False)
    tests.to_csv(f"{OUT}/paired_tests.csv", index=False)
    runs.drop(columns=["idx", "pred"]).to_csv(f"{OUT}/runs.csv", index=False)
    with open(f"{OUT}/config.json", "w") as fh:
        json.dump({**vars(args), "seed": SEED, "seeds": SEEDS, "lrs": LRS, "batch": BATCH,
                   "val_subjects": N_VAL, "protocol": "P1 unseen people, 10 subject folds",
                   "selection": "best (lr, epoch) by validation balanced accuracy"}, fh, indent=2)
    print("\n" + summary.round(3).to_string(index=False))
    print("-" * 60)
    print(tests.round(4).to_string(index=False))
    print(f"Total {(time.time() - t0) / 60:.1f} min -> {OUT}/")
