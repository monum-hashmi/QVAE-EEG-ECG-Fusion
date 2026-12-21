"""
Make the paper figures directly from the committed result files.
Every plotted number comes from a CSV under results/.

Usage:  python scripts/08_make_paper_figures.py
Output: paper/figures/*.png (300 dpi) + *.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"      # validated categorical pair
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def p_label(p):
    return f"p = {p:.3f}"


# ------------------------------------------------------------------
# Fig. 1 - LOSO valence: balanced accuracy + 95% CI per feature set
# ------------------------------------------------------------------
v1 = pd.read_csv(RES / "loso_signal_check" / "summary.csv")
v2 = pd.read_csv(RES / "loso_v2_valence" / "summary.csv")
rows = []
for _, r in v1[v1.feature_set != "Majority baseline"].iterrows():
    rows.append(("First 22 s", r.feature_set, r))
for _, r in v2[v2.feature_set != "Majority baseline"].iterrows():
    rows.append(("Last 60 s", r.feature_set.replace("baseline-corrected", "baseline-corr."), r))

fig, ax = plt.subplots(figsize=(3.45, 3.0))
y = 0
yticks, ylabels, group_mid = [], [], {}
for group in ["First 22 s", "Last 60 s"]:
    start = y
    for g, name, r in [t for t in rows if t[0] == group]:
        best = group == "Last 60 s" and name == "EEG log1p"
        c = BLUE if best else INK2
        ax.plot([r.ba_ci_low, r.ba_ci_high], [y, y], color=c, lw=1.4,
                solid_capstyle="round")
        ax.plot(r.balanced_accuracy, y, "o", ms=5, color=c,
                mec="white", mew=1.0, zorder=3)
        ax.text(0.685, y, p_label(r.perm_p_value), va="center", ha="left",
                fontsize=7, color=INK if best else INK2,
                fontweight="bold" if best else "normal")
        yticks.append(y)
        ylabels.append(name)
        y += 1
    group_mid[group] = (start, y - 1)
    y += 0.8
ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.text(0.5, -0.9, "chance", ha="center", va="top", fontsize=7, color=INK2)
ax.set_yticks(yticks)
ax.set_yticklabels(ylabels)
ax.invert_yaxis()
ax.set_xlim(0.40, 0.69)
ax.set_xlabel("Balanced accuracy (414 trials, 23-fold LOSO)")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for group, (a, b) in group_mid.items():
    ax.annotate(group, xy=(-0.62, (a + b) / 2), xycoords=("axes fraction", "data"),
                rotation=90, ha="center", va="center", fontsize=7.5,
                color=INK, fontweight="bold", annotation_clip=False)
ax.text(0.685, -0.9, "perm. test", ha="left", va="top", fontsize=7, color=INK2)
save(fig, "fig_loso_valence")

# ------------------------------------------------------------------
# Fig. 2 - Experiment B: quantum vs parameter-matched classical (DREAMER)
# ------------------------------------------------------------------
eeg = pd.read_csv(RES / "dreamer_quantum_loso_valence_eeg" / "summary.csv")
fus = pd.read_csv(RES / "dreamer_quantum_loso_valence_fusion" / "summary.csv")
order = ["Classical linear 64-2", "Classical MLP 64-2-2", "LogReg (reference)",
         "Quantum frozen circuit", "Quantum 6q x 8L"]
names = {"Classical linear 64-2": "Classical linear (130)",
         "Classical MLP 64-2-2": "Classical MLP (136)",
         "LogReg (reference)": "LogReg reference (65)",
         "Quantum frozen circuit": "Quantum, frozen circuit (14)",
         "Quantum 6q x 8L": "Quantum 6q x 8L (110)"}
fig, ax = plt.subplots(figsize=(3.45, 2.3))
for i, m in enumerate(order):
    for df, off, col, mk, lab in [(eeg, -0.15, BLUE, "o", "EEG only"),
                                  (fus, 0.15, ORANGE, "s", "EEG + ECG")]:
        r = df[df.model == m].iloc[0]
        ax.plot([r.balanced_acc_mean - r.balanced_acc_std,
                 r.balanced_acc_mean + r.balanced_acc_std], [i + off] * 2,
                color=col, lw=1.4, solid_capstyle="round")
        ax.plot(r.balanced_acc_mean, i + off, mk, ms=5, color=col, mec="white",
                mew=1.0, zorder=3, label=lab if i == 0 else None)
ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.set_yticks(range(len(order)))
ax.set_yticklabels([names[m] for m in order])
ax.invert_yaxis()
ax.set_xlim(0.45, 0.62)
ax.set_xlabel("Balanced accuracy (mean ± s.d. over seeds)")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.3)
save(fig, "fig_quantum_vs_classical")

# ------------------------------------------------------------------
# Fig. 3 - Experiment A: base-paper data, random forest accuracy
# ------------------------------------------------------------------
a = pd.read_csv(RES / "base_paper_reproduction" / "summary.csv")
a = a[(a.model == "RandomForest") & (a.split == "random 70/15/15")]
cond = ["EEG only", "EEG + ECG (random pairing)", "EEG + ECG (label-matched pairing)",
        "ECG only (random pairing)", "ECG only (label-matched pairing)"]
labels = ["EEG only", "EEG + ECG, random pairing", "EEG + ECG, label-matched",
          "ECG only, random pairing", "ECG only, label-matched"]
vals = [a[a.condition == c].accuracy_mean.iloc[0] for c in cond]
fig, ax = plt.subplots(figsize=(3.45, 1.9))
cols = [BLUE, BLUE, BLUE, INK2, ORANGE]
ax.barh(range(len(vals)), vals, height=0.62, color=cols, edgecolor="white", lw=1)
for i, v in enumerate(vals):
    ax.text(v + 0.01, i, f"{100 * v:.1f}%", va="center", fontsize=7, color=INK)
ax.axvline(1/3, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.text(1/3, -0.55, "chance", ha="center", va="bottom", fontsize=7, color=INK2)
ax.set_yticks(range(len(vals)))
ax.set_yticklabels(labels)
ax.set_xlim(0, 1.12)
ax.set_ylim(len(vals) - 0.5, -0.95)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "25", "50", "75", "100"])
ax.set_xlabel("Test accuracy, % (random forest, random 70/15/15, 5 seeds)")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
save(fig, "fig_base_paper_pairing")


# ------------------------------------------------------------------
# Fig. 4 - Emotion or clip recognition? unseen people vs unseen people + clips
# ------------------------------------------------------------------
d = pd.read_csv(RES / "dreamer_cross_clip_valence" / "summary.csv")
fc = pd.read_csv(RES / "faced_signal_check" / "summary.csv")
items = [("DREAMER (23)", d.iloc[0], d.iloc[1]), ("FACED (123)", fc.iloc[0], fc.iloc[1])]
fig, ax = plt.subplots(figsize=(3.45, 1.7))
for i, (name, a1, a2) in enumerate(items):
    for r, off, col, mk, lab in [(a1, -0.13, BLUE, "o", "Unseen people"),
                                 (a2, 0.13, ORANGE, "s", "Unseen people + clips")]:
        ax.plot([r.ci_low, r.ci_high], [i + off] * 2, color=col, lw=1.4, solid_capstyle="round")
        ax.plot(r.balanced_accuracy, i + off, mk, ms=5, color=col, mec="white", mew=1.0,
                zorder=3, label=lab if i == 0 else None)
        ax.text(r.ci_high + 0.004, i + off, f"{100 * r.balanced_accuracy:.1f}%",
                va="center", fontsize=7, color=INK)
ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.set_yticks(range(len(items)))
ax.set_yticklabels([n for n, _, _ in items])
ax.invert_yaxis()
ax.set_xlim(0.48, 0.67)
ax.set_xticks([0.50, 0.55, 0.60, 0.65])
ax.set_ylim(1.55, -0.75)
ax.set_xlabel("Balanced accuracy, valence (logistic regression)")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.legend(loc="upper right", frameon=False, fontsize=7, handletextpad=0.3, ncol=2,
          bbox_to_anchor=(1.0, 1.02))
save(fig, "fig_cross_clip")

# ------------------------------------------------------------------
# Fig. 5 - FACED learning curve
# ------------------------------------------------------------------
lc = pd.read_csv(RES / "protocol_analyses" / "learning_curve.csv")
fig, ax = plt.subplots(figsize=(3.45, 1.9))
for proto, col, mk in [("Unseen people", BLUE, "o"), ("Unseen people + clips", ORANGE, "s")]:
    d = lc[lc.protocol == proto].copy()
    d["n"] = d.n_train_subjects.replace({"all": "110"}).astype(int)
    m = d.groupby("n").balanced_accuracy.agg(["mean", "std"]).fillna(0)
    ax.errorbar(m.index, m["mean"], yerr=m["std"], color=col, marker=mk, ms=4, lw=1.6,
                capsize=0, mec="white", mew=0.8, label=proto)
    ax.text(m.index[-1] + 4, m["mean"].iloc[-1], f"{100 * m['mean'].iloc[-1]:.1f}%",
            va="center", fontsize=7, color=INK)
ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.set_xscale("log")
ax.minorticks_off()
ax.set_xticks([5, 10, 20, 40, 80, 110])
ax.set_xticklabels(["5", "10", "20", "40", "80", "all"])
ax.set_xlim(4, 150)
ax.set_ylim(0.48, 0.62)
ax.set_xlabel("Training subjects")
ax.set_ylabel("Balanced accuracy")
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=False, fontsize=7)
save(fig, "fig_learning_curve")
