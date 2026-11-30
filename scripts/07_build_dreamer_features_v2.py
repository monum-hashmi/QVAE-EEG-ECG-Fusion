"""
DREAMER FEATURE EXTRACTION v2  (Step 2 of the leakage-controlled re-evaluation)

What is new compared with scripts/04_build_dreamer_features.py:
  1. Uses the LAST 60 SECONDS of every film clip (instead of only the first
     ~22 s). The emotional peak of a clip is usually towards its end, and
     every trial gets the same number of windows (29), so long clips do not
     dominate. Use --segment full to take the whole clip instead.
  2. Also extracts the same features from DREAMER's RESTING BASELINE
     recording that precedes each clip, and stores the per-trial average.
     This lets us remove each person's individual "resting level"
     (baseline correction) without using any labels.
  3. Stores the raw 1-5 self-ratings (valence, arousal, dominance) so labels
     can be rebuilt later without re-extracting.

Feature definitions are unchanged (same functions as before):
  - EEG: band power (Welch) for 14 channels x 5 bands = 70 features
  - ECG: 7 simple HRV features x 2 channels = 14 features

Output (one row per 4-s window of the stimulus):
  data/dreamer_features_v2/dreamer_v2_<segment>.csv
  columns: subject_id, trial_id, window_id, score_valence, score_arousal,
           score_dominance, eeg_* (70), ecg_* (14),
           base_eeg_* (70), base_ecg_* (14)   <- baseline averages per trial

Usage:
  python scripts/07_build_dreamer_features_v2.py --mat data/DREAMER.mat
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.eeg import extract_eeg_bandpower   # noqa: E402
from src.features.ecg import extract_ecg_hrv         # noqa: E402


# ------------------------------------------------------------------
# MATLAB loading helpers (same logic as script 04)
# ------------------------------------------------------------------
def to_native(obj):
    if hasattr(obj, "_fieldnames"):
        return {f: to_native(getattr(obj, f)) for f in obj._fieldnames}
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        if obj.size == 1:
            return to_native(obj.item())
        return [to_native(x) for x in obj.flat]
    return obj


def get_ci(dct, names):
    lower = {str(k).lower(): k for k in dct.keys()}
    for n in names:
        if n.lower() in lower:
            return dct[lower[n.lower()]]
    raise KeyError(f"None of {names} found. Keys: {list(dct.keys())}")


def as_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, np.ndarray) and x.dtype == object:
        return [to_native(v) for v in x.flat]
    return [x]


def orient(arr, n_channels, name):
    arr = np.squeeze(np.asarray(arr, dtype=float))
    if arr.ndim != 2:
        raise ValueError(f"{name}: expected 2D array, got {arr.shape}")
    if arr.shape[0] == n_channels:
        return arr
    if arr.shape[1] == n_channels:
        return arr.T
    raise ValueError(f"{name}: no axis with {n_channels} channels in {arr.shape}")


# ------------------------------------------------------------------
# Feature helpers
# ------------------------------------------------------------------
def window_starts(n_samples, win, step):
    if n_samples < win:
        return []
    return list(range(0, n_samples - win + 1, step))


def eeg_feats(x, fs):
    return {f"eeg_{k}": v for k, v in extract_eeg_bandpower(x, fs).items()}


def ecg_feats(x, fs):
    out = {}
    for ch in range(x.shape[0]):
        for k, v in extract_ecg_hrv(x[ch], fs).items():
            out[f"ecg_ch{ch:02d}_{k}"] = v
    return out


def windowed(signal, fs, win_sec, step_sec, fn):
    win, step = int(round(win_sec * fs)), int(round(step_sec * fs))
    return [fn(signal[:, s:s + win], fs)
            for s in window_starts(signal.shape[1], win, step)]


def mean_dict(rows):
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    return df.mean(numeric_only=True).to_dict()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True, help="Path to DREAMER.mat")
    ap.add_argument("--out_dir", default="data/dreamer_features_v2")
    ap.add_argument("--segment", default="last60", choices=["last60", "full"])
    ap.add_argument("--window_sec", type=float, default=4.0)
    ap.add_argument("--step_sec", type=float, default=2.0)
    args = ap.parse_args()

    t0 = time.time()
    print("Loading", args.mat, "(this can take a minute)...")
    mat = loadmat(args.mat, squeeze_me=True, struct_as_record=False)
    native = {k: to_native(v) for k, v in mat.items() if not k.startswith("__")}
    dreamer = get_ci(native, ["DREAMER"])
    if isinstance(dreamer, list) and len(dreamer) == 1:
        dreamer = dreamer[0]

    eeg_fs = int(round(float(np.squeeze(get_ci(dreamer, ["EEG_SamplingRate"])))))
    ecg_fs = int(round(float(np.squeeze(get_ci(dreamer, ["ECG_SamplingRate"])))))
    subjects = as_list(get_ci(dreamer, ["Data"]))
    print(f"EEG fs: {eeg_fs} Hz | ECG fs: {ecg_fs} Hz | Subjects: {len(subjects)}")
    print(f"Segment: {args.segment} | window {args.window_sec}s, step {args.step_sec}s")

    rows = []
    clip_lengths = []
    for s_idx, subj in enumerate(subjects, start=1):
        eeg_obj, ecg_obj = get_ci(subj, ["EEG"]), get_ci(subj, ["ECG"])
        eeg_stim = as_list(get_ci(eeg_obj, ["stimuli"]))
        ecg_stim = as_list(get_ci(ecg_obj, ["stimuli"]))
        eeg_base = as_list(get_ci(eeg_obj, ["baseline"]))
        ecg_base = as_list(get_ci(ecg_obj, ["baseline"]))
        val = np.ravel(np.asarray(get_ci(subj, ["ScoreValence"]), dtype=float))
        aro = np.ravel(np.asarray(get_ci(subj, ["ScoreArousal"]), dtype=float))
        dom = np.ravel(np.asarray(get_ci(subj, ["ScoreDominance"]), dtype=float))

        n_trials = min(len(eeg_stim), len(ecg_stim), len(eeg_base),
                       len(ecg_base), len(val))
        for t in range(n_trials):
            eeg = orient(eeg_stim[t], 14, f"EEG s{s_idx} t{t+1}")
            ecg = orient(ecg_stim[t], 2, f"ECG s{s_idx} t{t+1}")
            beeg = orient(eeg_base[t], 14, f"EEG baseline s{s_idx} t{t+1}")
            becg = orient(ecg_base[t], 2, f"ECG baseline s{s_idx} t{t+1}")
            clip_lengths.append(eeg.shape[1] / eeg_fs)

            if args.segment == "last60":
                eeg = eeg[:, -60 * eeg_fs:]
                ecg = ecg[:, -60 * ecg_fs:]

            # Baseline: average feature value over the resting recording
            base = {f"base_{k}": v for k, v in mean_dict(
                windowed(beeg, eeg_fs, args.window_sec, args.step_sec, eeg_feats)).items()}
            base.update({f"base_{k}": v for k, v in mean_dict(
                windowed(becg, ecg_fs, args.window_sec, args.step_sec, ecg_feats)).items()})

            e_rows = windowed(eeg, eeg_fs, args.window_sec, args.step_sec, eeg_feats)
            c_rows = windowed(ecg, ecg_fs, args.window_sec, args.step_sec, ecg_feats)
            for w, (er, cr) in enumerate(zip(e_rows, c_rows), start=1):
                rows.append({"subject_id": s_idx, "trial_id": t + 1, "window_id": w,
                             "score_valence": val[t], "score_arousal": aro[t],
                             "score_dominance": dom[t], **er, **cr, **base})
        print(f"  subject {s_idx:2d}: {n_trials} trials, total windows so far {len(rows)}")

    df = pd.DataFrame(rows)
    feat_cols = [c for c in df.columns if c.startswith(("eeg_", "ecg_", "base_"))]
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)
    n_missing = int(df[feat_cols].isna().sum().sum())
    # Missing HRV values (too few heartbeats in a 4-s window) -> median of
    # the SAME subject, so no information crosses between subjects.
    df[feat_cols] = df.groupby("subject_id")[feat_cols].transform(
        lambda c: c.fillna(c.median())).fillna(0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"dreamer_v2_{args.segment}.csv"
    df.to_csv(out, index=False)

    n_eeg = sum(c.startswith("eeg_") for c in df.columns)
    n_ecg = sum(c.startswith("ecg_") for c in df.columns)
    print("\nSaved:", out)
    print(f"Rows (windows): {len(df)} | Subjects: {df.subject_id.nunique()} | "
          f"Trials: {df.groupby(['subject_id', 'trial_id']).ngroups}")
    print(f"EEG features: {n_eeg} | ECG features: {n_ecg} | "
          f"baseline features: {sum(c.startswith('base_') for c in df.columns)}")
    print(f"Windows per trial: min {df.groupby(['subject_id','trial_id']).size().min()}, "
          f"max {df.groupby(['subject_id','trial_id']).size().max()}")
    print(f"Clip length (s): min {min(clip_lengths):.0f}, max {max(clip_lengths):.0f}")
    print(f"Missing values filled: {n_missing}")
    print(f"High valence rate (score > 3): {(df.score_valence > 3).mean():.3f}")
    print(f"Time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
