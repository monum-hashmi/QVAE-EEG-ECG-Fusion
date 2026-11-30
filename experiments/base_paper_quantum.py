"""
EXPERIMENT A - QUANTUM PART: base-paper-style quantum circuit vs
parameter-matched classical heads, on the base paper's own EEG data.

Quantum circuit (as described in the base paper):
  - 6 qubits, AMPLITUDE encoding of a 64-dimensional vector (2^6 = 64)
  - 8 layers, each: RY on every qubit -> CNOT ring -> RZ on every qubit
  - Pauli-Z measurement on all 6 qubits -> linear layer -> 3 classes
  Trainable parameters: 8 x 6 x 2 = 96 (circuit) + 21 (head) = 117

Input pipeline (identical for every model):
  EEG features -> StandardScaler -> PCA to 64 dims (fitted on the training
  split only) -> L2-normalised (required for amplitude encoding)

Models compared on exactly the same inputs:
  1. Quantum (6 qubits, 8 layers)                       117 params
  2. Classical tiny MLP  64 -> 2 -> 3 (tanh)             139 params
  3. Classical linear    64 -> 3                         195 params
  4. Quantum with FROZEN random circuit (only the head
     is trained) - tests whether training the circuit matters at all

Protocol:
  - Splits: random 70/15/15 (as in the paper) and within-class contiguous
    blocks (neighbouring overlapping windows kept together).
  - The epoch is chosen on the VALIDATION part only; the test part is
    scored once at the end.
  - Same seeds and epochs for every model.

The quantum simulator runs on CPU (PennyLane default.qubit). This is the
slow part: expect roughly 10-25 minutes in total.

Data: data/base_paper/emotions.csv
Output: results/base_paper_quantum/
"""

import json
import os
import time

import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

EEG_CSV = "data/base_paper/emotions.csv"
OUT_DIR = "results/base_paper_quantum"
SEEDS = [0, 1, 2]
N_BLOCKS = 5
EPOCHS = 30
BATCH = 64
LR = 0.01
N_QUBITS, N_LAYERS = 6, 8
os.makedirs(OUT_DIR, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
t0 = time.time()

# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
df = pd.read_csv(EEG_CSV)
label_col = [c for c in df.columns if c.strip().lower() == "label"][0]
classes = sorted(df[label_col].unique())
y = df[label_col].map({c: i for i, c in enumerate(classes)}).values
X = np.nan_to_num(df.drop(columns=[label_col]).select_dtypes("number").values)
n_classes = len(classes)

print("=" * 70)
print("EXPERIMENT A - QUANTUM vs PARAMETER-MATCHED CLASSICAL")
print("=" * 70)
print(f"Rows: {len(y)} | features: {X.shape[1]} | classes: {classes}")


def make_splits():
    out = []
    for s in SEEDS:
        tr, rest = train_test_split(np.arange(len(y)), test_size=0.30,
                                    stratify=y, random_state=s)
        va, te = train_test_split(rest, test_size=0.50, stratify=y[rest],
                                  random_state=s)
        out.append(("random 70/15/15", s, tr, va, te))
    # within-class contiguous blocks: test = block b, validation = block b+1
    block_id = np.empty(len(y), dtype=int)
    for k in range(n_classes):
        idx = np.where(y == k)[0]
        block_id[idx] = np.arange(len(idx)) * N_BLOCKS // len(idx)
    for b in range(N_BLOCKS):
        te = np.where(block_id == b)[0]
        va = np.where(block_id == (b + 1) % N_BLOCKS)[0]
        tr = np.where((block_id != b) & (block_id != (b + 1) % N_BLOCKS))[0]
        out.append(("contiguous blocks", b, tr, va, te))
    return out


def prepare(tr, va, te):
    sc = StandardScaler().fit(X[tr])
    pca = PCA(n_components=2 ** N_QUBITS, random_state=0).fit(sc.transform(X[tr]))

    def f(idx):
        Z = pca.transform(sc.transform(X[idx]))
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-12)
        return torch.tensor(Z, dtype=torch.float64)
    return f(tr), f(va), f(te)


# ------------------------------------------------------------------
# Models
# ------------------------------------------------------------------
dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def circuit(inputs, weights):
    qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), normalize=True)
    for layer in range(N_LAYERS):
        for w in range(N_QUBITS):
            qml.RY(weights[layer, w, 0], wires=w)
        for w in range(N_QUBITS):
            qml.CNOT(wires=[w, (w + 1) % N_QUBITS])
        for w in range(N_QUBITS):
            qml.RZ(weights[layer, w, 1], wires=w)
    return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]


class QuantumModel(nn.Module):
    def __init__(self, freeze_circuit=False):
        super().__init__()
        w = torch.rand(N_LAYERS, N_QUBITS, 2, dtype=torch.float64) * 2 * np.pi
        self.weights = nn.Parameter(w, requires_grad=not freeze_circuit)
        self.head = nn.Linear(N_QUBITS, n_classes).double()

    def forward(self, x):
        q = torch.stack(circuit(x, self.weights), dim=1)
        return self.head(q)


def tiny_mlp():
    return nn.Sequential(nn.Linear(64, 2), nn.Tanh(),
                         nn.Linear(2, n_classes)).double()


def linear():
    return nn.Linear(64, n_classes).double()


MODELS = {
    "Quantum 6q x 8L": lambda: QuantumModel(),
    "Classical MLP 64-2-3": tiny_mlp,
    "Classical linear 64-3": linear,
    "Quantum, frozen random circuit": lambda: QuantumModel(freeze_circuit=True),
}


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def evaluate(model, Xt, yt):
    model.eval()
    with torch.no_grad():
        pred = model(Xt).argmax(1).numpy()
    return accuracy_score(yt, pred), f1_score(yt, pred, average="macro")


def train(model, Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    ytr_t = torch.tensor(ytr)
    best_va, best_state, best_epoch = -1, None, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(ytr_t))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(Xtr[b]), ytr_t[b]).backward()
            opt.step()
        va_acc, _ = evaluate(model, Xva, yva)
        if va_acc > best_va:
            best_va, best_epoch = va_acc, epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_va, best_epoch


# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
rows = []
for split_name, seed, tr, va, te in make_splits():
    Xtr, Xva, Xte = prepare(tr, va, te)
    for mname, make in MODELS.items():
        torch.manual_seed(seed)
        start = time.time()
        model = make()
        va_acc, ep = train(model, Xtr, y[tr], Xva, y[va], seed)
        te_acc, te_f1 = evaluate(model, Xte, y[te])
        rows.append({"split": split_name, "seed_or_block": seed, "model": mname,
                     "params": n_params(model), "best_epoch": ep,
                     "val_acc": va_acc, "test_acc": te_acc, "test_macro_f1": te_f1,
                     "seconds": time.time() - start})
        print(f"{split_name:17s} {seed} | {mname:30s} | params {n_params(model):3d} | "
              f"test acc {te_acc:.3f} | F1 {te_f1:.3f} | "
              f"{time.time() - start:.0f}s", flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT_DIR}/runs.csv", index=False)
summary = res.groupby(["split", "model"]).agg(
    params=("params", "first"), test_acc_mean=("test_acc", "mean"),
    test_acc_std=("test_acc", "std"), test_f1_mean=("test_macro_f1", "mean"),
    runs=("test_acc", "size")).reset_index()
summary.to_csv(f"{OUT_DIR}/summary.csv", index=False)
with open(f"{OUT_DIR}/config.json", "w") as f:
    json.dump({"eeg_csv": EEG_CSV, "seeds": SEEDS, "n_blocks": N_BLOCKS,
               "epochs": EPOCHS, "batch": BATCH, "lr": LR,
               "qubits": N_QUBITS, "layers": N_LAYERS,
               "encoding": "amplitude (PCA-64, L2-normalised)",
               "selection": "best epoch on validation split only"}, f, indent=2)

print("\n" + "=" * 70)
print(summary.round(3).to_string(index=False))
print("=" * 70)
print(f"Total time: {(time.time() - t0) / 60:.1f} min | Saved to {OUT_DIR}/")
