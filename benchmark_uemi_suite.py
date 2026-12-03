"""
Multi-Dataset Upper Extremity Motor Imagery (UE-MI) Benchmark Suite
Evaluates our Top 4 methods across 5 independent UE-MI fNIRS datasets spanning
Healthy & Stroke/ICH populations and 5 different fNIRS caps (24 ch to 90 ch):

  1. Shin et al. (2017) [Healthy, 29 participants, 24 motor ch, Left/Right Hand MI vs. Rest]
  2. stroke_bci (2024)  [Stroke,  15 patients,     28 motor ch, Left/Right Hand MI vs. Rest]
  3. finemi (2025)      [Healthy, 18 participants, 24 motor ch, Fine Hand/Finger MI vs. Rest]
  4. hefmi_ich (2025)   [ICH/Ctrl, 14+ participants, 90 ch,     Upper-Extremity MI vs. Rest]
  5. mind (2026)        [Healthy, 20 participants, 49 ch,       2D Upper-Limb MI vs. Rest]

Methods evaluated (strict chronological held-out run/session split per participant):
  - CAR+Conn -> Shrinkage LDA
  - CAR+Conn -> Centroid Distance Ratio (Mahalanobis)
  - CAR+Conn -> Supervised Metric Learning (NCA + Mahalanobis)
  - Canonical HRF-GLM Beta -> Shrinkage LDA

Saves:
  - results/uemi_5dataset_benchmark.csv
  - results/uemi_5dataset_per_subject.csv
  - figures/09_uemi_5dataset_generalization.png
"""

import os
import sys
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, resample
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from huggingface_hub import hf_hub_download

from build_motor_mi_superpool import SUPERPOOL_PATH, clean_car
from build_67dataset_pool import TARGET_T, project_to_roi_grid
from virtual_space_benchmark import compute_window_features, ShrinkageLDASpace, CentroidDistanceSpace
from benchmark_nextgen_spaces import extract_hrf_glm_features

BASE_DIR = os.path.dirname(__file__)
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


class FastNCAMahal:
    def __init__(self, n_components=12, max_fit=220):
        self.n_components = n_components
        self.max_fit = max_fit

    def fit(self, F_tr, y_tr):
        self.sc = StandardScaler().fit(F_tr)
        Z = self.sc.transform(F_tr)
        n_p = min(28, Z.shape[0] - 2, Z.shape[1])
        self.pca = PCA(n_components=n_p, random_state=42).fit(Z)
        P = self.pca.transform(Z)
        n_c = min(self.n_components, n_p)
        if len(P) > self.max_fit:
            step = max(1, len(P) // self.max_fit)
            Pf, yf = P[::step][:self.max_fit], y_tr[::step][:self.max_fit]
        else:
            Pf, yf = P, y_tr
        self.nca = NeighborhoodComponentsAnalysis(n_components=n_c, max_iter=35, random_state=42).fit(Pf, yf)
        Q = self.nca.transform(P)
        self.cen = CentroidDistanceSpace(n_components=n_c, reg=0.25).fit(Q, y_tr)
        return self

    def transform(self, F):
        Q = self.nca.transform(self.pca.transform(self.sc.transform(F)))
        return self.cen.transform(Q)


def eval_models_on_split(F_conn, F_glm, y_bin, subjs, is_train, is_test, ds_label, extra_best_side=None):
    """
    Evaluate all 4 methods per participant on strict (is_train, is_test) masks.
    If `extra_best_side` is provided (array of 0=Rest, 1=Left, 2=Right), also evaluates
    unilateral Best-Side vs. Rest!
    """
    methods = [
        ("CAR+Conn -> Shrinkage LDA",      F_conn, lambda: ShrinkageLDASpace()),
        ("CAR+Conn -> Centroid Mahal.",    F_conn, lambda: CentroidDistanceSpace(16, 0.35)),
        ("CAR+Conn -> NCA + Mahal.",       F_conn, lambda: FastNCAMahal(12)),
        ("HRF-GLM Beta -> Shrinkage LDA",  F_glm,  lambda: ShrinkageLDASpace()),
    ]
    rows = []
    for m_name, X, m_fn in methods:
        for s in sorted(np.unique(subjs)):
            sm = subjs == s
            tr = sm & is_train
            te = sm & is_test
            if len(np.unique(y_bin[tr])) < 2 or len(np.unique(y_bin[te])) < 2:
                continue
            mdl = m_fn().fit(X[tr], y_bin[tr])
            _, sc = mdl.transform(X[te])
            pooled_auc = float(roc_auc_score(y_bin[te], sc))

            best_side_auc = np.nan
            if extra_best_side is not None:
                side_aucs = []
                for side_lbl in (1, 2):
                    s_tr = tr & np.isin(extra_best_side, [0, side_lbl])
                    s_te = te & np.isin(extra_best_side, [0, side_lbl])
                    ytr_s = (extra_best_side[s_tr] == side_lbl).astype(int)
                    yte_s = (extra_best_side[s_te] == side_lbl).astype(int)
                    if len(np.unique(ytr_s)) == 2 and len(np.unique(yte_s)) == 2:
                        mdl_s = m_fn().fit(X[s_tr], ytr_s)
                        _, sc_s = mdl_s.transform(X[s_te])
                        side_aucs.append(float(roc_auc_score(yte_s, sc_s)))
                if side_aucs:
                    best_side_auc = max(side_aucs)

            rows.append({
                "dataset": ds_label,
                "method": m_name,
                "subject": str(s),
                "pooled_auc": pooled_auc,
                "best_side_auc": best_side_auc,
            })
    return rows


# ------------------------------------------------------------------------------
# 1. fresh_motor — 10 Healthy Participants (Upper-Extremity Motor, 68ch -> 24ROI)
# ------------------------------------------------------------------------------
def run_fresh_motor():
    print("\n[1/5] Evaluating fresh_motor — 10 Healthy Participants (68 ch -> 24-ROI, UE Motor)...", flush=True)
    p = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/fresh_motor/0000.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    meta = pf.read(columns=["recording_id", "subject_id"]).to_pandas()
    subj_rgs = {}
    for rg, row in meta.iterrows():
        subj_rgs.setdefault(row["subject_id"], []).append(rg)

    F_conn_l, F_glm_l, y_l, sub_l, tr_l, te_l = [], [], [], [], [], []
    for s, rgs in sorted(subj_rgs.items()):
        if len(rgs) < 2:
            continue
        cut = max(1, int(round(0.7 * len(rgs))))
        for idx_r, rg in enumerate(rgs):
            is_te = idx_r >= cut
            row = pf.read_row_group(rg, columns=["sfreq", "hbo", "hbr", "channel_xyz", "events"]).slice(0, 1).to_pydict()
            sf = float(row["sfreq"][0])
            ho, hr = clean_car(np.array(row["hbo"][0], dtype=np.float32), np.array(row["hbr"][0], dtype=np.float32), sf)
            xyz = np.array(row["channel_xyz"][0], dtype=np.float32)
            ns = ho.shape[-1]
            win_len, base_len = int(round(6.0 * sf)), int(round(2.0 * sf))
            evs = sorted(row["events"][0], key=lambda e: float(e["onset"]))
            if not evs:
                continue

            # Pre-task rest block (0 .. first_event - 3s)
            first_on = float(evs[0]["onset"])
            t = 4.0
            while t + 6.0 <= min(first_on - 2.0, 56.0):
                s0, s1 = int(round(t * sf)), int(round(t * sf)) + win_len
                b0, b1 = s0 - base_len, s0
                if b0 >= 0 and s1 <= ns:
                    so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
                    sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
                    rw, _ = project_to_roi_grid(so, sr, xyz)
                    F_conn_l.append(compute_window_features(rw[:24], rw[24:]))
                    F_glm_l.append(extract_hrf_glm_features(rw[:24][None], rw[24:][None], sf=sf)[0])
                    y_l.append(0); sub_l.append(s); tr_l.append(not is_te); te_l.append(is_te)
                t += 5.0

            for j, e in enumerate(evs):
                on = float(e["onset"])
                nxt = float(evs[j + 1]["onset"]) if j + 1 < len(evs) else ns / sf
                s0, s1 = int(round((on + 2.0) * sf)), int(round((on + 2.0) * sf)) + win_len
                b0, b1 = int(round((on - 2.0) * sf)), int(round(on * sf))
                if b0 >= 0 and s1 <= ns:
                    so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
                    sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
                    rw, _ = project_to_roi_grid(so, sr, xyz)
                    F_conn_l.append(compute_window_features(rw[:24], rw[24:]))
                    F_glm_l.append(extract_hrf_glm_features(rw[:24][None], rw[24:][None], sf=sf)[0])
                    y_l.append(1); sub_l.append(s); tr_l.append(not is_te); te_l.append(is_te)
                if nxt - on >= 16.0:
                    r0, r1 = int(round((on + 10.0) * sf)), int(round((on + 10.0) * sf)) + win_len
                    rb0, rb1 = r0 - base_len, r0
                    if rb0 >= 0 and r1 <= ns:
                        so = ho[:, r0:r1] - ho[:, rb0:rb1].mean(-1, keepdims=True)
                        sr = hr[:, r0:r1] - hr[:, rb0:rb1].mean(-1, keepdims=True)
                        rw, _ = project_to_roi_grid(so, sr, xyz)
                        F_conn_l.append(compute_window_features(rw[:24], rw[24:]))
                        F_glm_l.append(extract_hrf_glm_features(rw[:24][None], rw[24:][None], sf=sf)[0])
                        y_l.append(0); sub_l.append(s); tr_l.append(not is_te); te_l.append(is_te)

    F_conn = np.stack(F_conn_l); F_glm = np.stack(F_glm_l)
    y_bin = np.array(y_l); subjs = np.array(sub_l); is_tr = np.array(tr_l); is_te = np.array(te_l)
    print(f"  fresh_motor extracted {len(y_bin)} windows across {len(np.unique(subjs))} healthy participants.", flush=True)
    return eval_models_on_split(F_conn, F_glm, y_bin, subjs, is_tr, is_te, "1. fresh_motor (Healthy UE Motor, 10 pts, 68ch)")


# ------------------------------------------------------------------------------
# 2. finemi — 18 Healthy Participants (Fine Hand/Finger MI, 24 ch, HF Parquet)
# ------------------------------------------------------------------------------
def run_finemi():
    print("\n[2/5] Evaluating finemi — 18 Healthy Participants (24 ch, Fine Hand MI)...", flush=True)
    p = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/finemi/0000.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    meta = pf.read(columns=["recording_id", "subject_id", "ch_names"]).to_pandas()
    common_chs = sorted(set.intersection(*[set(c) for c in meta["ch_names"]]))

    # Group recordings per subject; use chronological 70% train / 30% test runs per subject
    subj_runs = {}
    for rg, row in meta.iterrows():
        subj_runs.setdefault(row["subject_id"], []).append(rg)

    F_conn_l, F_glm_l, y_l, sub_l, tr_l, te_l = [], [], [], [], [], []
    for s, rgs in sorted(subj_runs.items()):
        if len(rgs) < 3:
            continue
        cut = max(1, int(round(0.7 * len(rgs))))
        for idx_r, rg in enumerate(rgs):
            is_te = idx_r >= cut
            row = pf.read_row_group(rg, columns=["sfreq", "ch_names", "hbo", "hbr", "events"]).slice(0, 1).to_pydict()
            imap = {n: i for i, n in enumerate(row["ch_names"][0])}
            sel = [imap[c] for c in common_chs]
            sf = float(row["sfreq"][0])
            ho, hr = clean_car(np.array(row["hbo"][0], dtype=np.float32)[sel], np.array(row["hbr"][0], dtype=np.float32)[sel], sf)
            ns = ho.shape[-1]
            win_len, base_len = int(round(6.0 * sf)), int(round(2.0 * sf))
            evs = sorted(row["events"][0], key=lambda e: float(e["onset"]))
            if not evs:
                continue

            # Pre-task Rest block (0 .. first_event - 3s) + late inter-trial Rest [onset + 12s, onset + 18s]
            first_on = float(evs[0]["onset"])
            t = 6.0
            while t + 6.0 < min(first_on - 3.0, 105.0):
                s0, s1 = int(round(t * sf)), int(round(t * sf)) + win_len
                b0, b1 = s0 - base_len, s0
                if b0 >= 0 and s1 <= ns:
                    so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
                    sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
                    F_conn_l.append(compute_window_features(so, sr))
                    F_glm_l.append(extract_hrf_glm_features(so[None], sr[None], sf=sf)[0])
                    y_l.append(0); sub_l.append(s); tr_l.append(not is_te); te_l.append(is_te)
                t += 6.0

            # Sample every 2nd MI event so trial count is balanced & fast
            for j, e in enumerate(evs):
                if j % 2 != 0:
                    continue
                on = float(e["onset"])
                nxt = float(evs[j + 1]["onset"]) if j + 1 < len(evs) else ns / sf
                # Active Fine-MI window: [onset + 2s, onset + 8s]
                s0, s1 = int(round((on + 2.0) * sf)), int(round((on + 2.0) * sf)) + win_len
                b0, b1 = int(round((on - 2.0) * sf)), int(round(on * sf))
                if b0 >= 0 and s1 <= ns:
                    so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
                    sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
                    F_conn_l.append(compute_window_features(so, sr))
                    F_glm_l.append(extract_hrf_glm_features(so[None], sr[None], sf=sf)[0])
                    y_l.append(1); sub_l.append(s); tr_l.append(not is_te); te_l.append(is_te)
                # Inter-trial rest window: [onset + 12s, onset + 18s] if gap >= 18s
                if nxt - on >= 18.0:
                    r0, r1 = int(round((on + 12.0) * sf)), int(round((on + 12.0) * sf)) + win_len
                    rb0, rb1 = r0 - base_len, r0
                    if rb0 >= 0 and r1 <= ns:
                        so = ho[:, r0:r1] - ho[:, rb0:rb1].mean(-1, keepdims=True)
                        sr = hr[:, r0:r1] - hr[:, rb0:rb1].mean(-1, keepdims=True)
                        F_conn_l.append(compute_window_features(so, sr))
                        F_glm_l.append(extract_hrf_glm_features(so[None], sr[None], sf=sf)[0])
                        y_l.append(0); sub_l.append(s); tr_l.append(not is_te); te_l.append(is_te)

    F_conn = np.stack(F_conn_l); F_glm = np.stack(F_glm_l)
    y_bin = np.array(y_l); subjs = np.array(sub_l); is_tr = np.array(tr_l); is_te = np.array(te_l)
    print(f"  finemi extracted {len(y_bin)} windows across {len(np.unique(subjs))} healthy participants.", flush=True)
    return eval_models_on_split(F_conn, F_glm, y_bin, subjs, is_tr, is_te, "3. finemi (Healthy Fine MI, 18 pts, 24ch)")


# ------------------------------------------------------------------------------
# 3. hefmi_ich — ICH Stroke + Healthy UE-MI (90 ch -> 24-ROI Grid, HF Parquet)
# ------------------------------------------------------------------------------
def run_hefmi_ich():
    print("\n[3/5] Evaluating hefmi_ich — ICH/Control UE-MI (90 ch -> 24-ROI Grid)...", flush=True)
    from build_67dataset_pool import project_to_roi_grid
    p = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/hefmi_ich/0000.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    meta = pf.read(columns=["recording_id", "subject_id"]).to_pandas()
    subj_rgs = {}
    for rg, row in meta.iterrows():
        subj_rgs.setdefault(row["subject_id"], []).append(rg)

    F_conn_l, F_glm_l, y_l, sub_l, tr_l, te_l = [], [], [], [], [], []
    for s, rgs in sorted(subj_rgs.items()):
        if len(rgs) < 2:
            continue
        for idx_r, rg in enumerate(rgs):
            is_te = (idx_r == len(rgs) - 1)  # Chronological last session held out
            row = pf.read_row_group(rg, columns=["sfreq", "hbo", "hbr", "channel_xyz", "events"]).slice(0, 1).to_pydict()
            sf = float(row["sfreq"][0])
            ho, hr = clean_car(np.array(row["hbo"][0], dtype=np.float32), np.array(row["hbr"][0], dtype=np.float32), sf)
            xyz = np.array(row["channel_xyz"][0], dtype=np.float32)
            ns = ho.shape[-1]
            win_len, base_len = int(round(8.0 * sf)), int(round(2.0 * sf))
            evs = sorted(row["events"][0], key=lambda e: float(e["onset"]))

            # Rest blocks: marker_30 & marker_31 (each ~60s rest)
            for idx_e, e in enumerate(evs):
                en, on = e["name"], float(e["onset"])
                nxt = float(evs[idx_e + 1]["onset"]) if idx_e + 1 < len(evs) else ns / sf
                if en in ("marker_30", "marker_31"):
                    t = on + 4.0
                    while t + 8.0 <= min(nxt - 2.0, on + 58.0):
                        s0, s1 = int(round(t * sf)), int(round(t * sf)) + win_len
                        b0, b1 = s0 - base_len, s0
                        if b0 >= 0 and s1 <= ns:
                            so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
                            sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
                            rw, _ = project_to_roi_grid(so, sr, xyz)
                            F_conn_l.append(compute_window_features(rw[:24], rw[24:]))
                            F_glm_l.append(extract_hrf_glm_features(rw[:24][None], rw[24:][None], sf=sf)[0])
                            y_l.append(0); sub_l.append(s); tr_l.append(not is_te); te_l.append(is_te)
                        t += 4.0
                elif en in ("marker_9", "marker_10", "marker_11", "marker_12"):
                    s0, s1 = int(round((on + 2.0) * sf)), int(round((on + 2.0) * sf)) + win_len
                    b0, b1 = int(round((on - 2.0) * sf)), int(round(on * sf))
                    if b0 >= 0 and s1 <= ns:
                        so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
                        sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
                        rw, _ = project_to_roi_grid(so, sr, xyz)
                        F_conn_l.append(compute_window_features(rw[:24], rw[24:]))
                        F_glm_l.append(extract_hrf_glm_features(rw[:24][None], rw[24:][None], sf=sf)[0])
                        y_l.append(1); sub_l.append(s); tr_l.append(not is_te); te_l.append(is_te)

    F_conn = np.stack(F_conn_l); F_glm = np.stack(F_glm_l)
    y_bin = np.array(y_l); subjs = np.array(sub_l); is_tr = np.array(tr_l); is_te = np.array(te_l)
    print(f"  hefmi_ich extracted {len(y_bin)} windows across {len(np.unique(subjs))} participants.", flush=True)
    return eval_models_on_split(F_conn, F_glm, y_bin, subjs, is_tr, is_te, "4. hefmi_ich (ICH/Ctrl MI, 90ch->24ROI)")


# ------------------------------------------------------------------------------
# 4 & 5. stroke_bci (ALL 15 patients) & mind (20 healthy) from cached superpool
# ------------------------------------------------------------------------------
def run_from_superpool():
    print("\n[4-5/5] Evaluating stroke_bci (ALL 15 pts, 28ch->24ROI) & mind (20 healthy, 49ch->24ROI)...", flush=True)
    sp = np.load(SUPERPOOL_PATH, allow_pickle=False)
    rw = sp["roi_waves"].astype(np.float32)
    y_raw = sp["y"].astype(np.int64)
    ds = sp["dataset"]
    sub = sp["subject"]
    run = sp["run"]

    all_rows = []
    for dname, label, has_lr in [
        ("stroke_bci", "2. stroke_bci (Stroke, 15 pts, 28ch)", True),
        ("mind",       "5. mind (Healthy 2D MI, 20 pts, 49ch)", False),
    ]:
        dm = (ds == dname) & (y_raw >= 0)
        idx = np.where(dm)[0]
        Xo, Xr = rw[idx, :24, :], rw[idx, 24:, :]
        F_conn = np.stack([compute_window_features(Xo[i], Xr[i]) for i in range(len(idx))], axis=0)
        F_glm = extract_hrf_glm_features(Xo, Xr, sf=7.5)
        yr = y_raw[idx]
        yb = (yr > 0).astype(int)
        sb = sub[idx]
        rn = run[idx]

        is_te = np.zeros(len(idx), dtype=bool)
        for s in sorted(np.unique(sb)):
            sm = sb == s
            s_runs = sorted(np.unique(rn[sm]))
            if len(s_runs) < 2:
                continue
            te_runs = s_runs[max(1, int(round(0.7 * len(s_runs)))):] if dname == "stroke_bci" else [s_runs[-1]]
            is_te |= (sm & np.isin(rn, te_runs))
        is_tr = ~is_te
        all_rows += eval_models_on_split(F_conn, F_glm, yb, sb, is_tr, is_te, label, extra_best_side=yr if has_lr else None)
    return all_rows


def main():
    t0 = time.time()
    all_rows = []
    all_rows += run_fresh_motor()
    all_rows += run_finemi()
    all_rows += run_hefmi_ich()
    all_rows += run_from_superpool()

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(RES_DIR, "uemi_5dataset_per_subject.csv"), index=False)

    summary = (
        df.groupby(["dataset", "method"])[["pooled_auc", "best_side_auc"]]
        .agg(["mean", "std", "count"])
        .round(3)
    )
    summary.to_csv(os.path.join(RES_DIR, "uemi_5dataset_benchmark.csv"))

    # Clean printable pivot
    piv_pooled = df.pivot_table(index="dataset", columns="method", values="pooled_auc", aggfunc="mean").round(3)
    piv_best = df.pivot_table(index="dataset", columns="method", values="best_side_auc", aggfunc="mean").round(3)
    n_pts = df.groupby("dataset")["subject"].nunique()

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("\n================ 5-DATASET UPPER EXTREMITY MI BENCHMARK (Pooled MI vs. Rest AUC) ================")
    piv_pooled["N_subjects"] = n_pts
    print(piv_pooled)
    print("\n================ UNILATERAL BEST-SIDE MI vs. REST AUC (Left/Right Hand Datasets) ================")
    print(piv_best.dropna(how="all"))

    # Plot 5-dataset generalization figure
    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
        "grid.color": "#334155", "grid.alpha": 0.45,
    })

    datasets_ord = sorted(df["dataset"].unique())
    meth_ord = [
        ("CAR+Conn -> Shrinkage LDA", "#34d399"),
        ("CAR+Conn -> Centroid Mahal.", "#38bdf8"),
        ("CAR+Conn -> NCA + Mahal.", "#f59e0b"),
        ("HRF-GLM Beta -> Shrinkage LDA", "#a78bfa"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.5, 1.0]})

    # Left panel: Grouped bars across all 5 UE-MI datasets (Pooled MI vs. Rest)
    ax = axes[0]
    x = np.arange(len(datasets_ord))
    w = 0.19
    for i, (m_name, col) in enumerate(meth_ord):
        means = [df[(df["dataset"] == d) & (df["method"] == m_name)]["pooled_auc"].mean() for d in datasets_ord]
        sems = [df[(df["dataset"] == d) & (df["method"] == m_name)]["pooled_auc"].std() /
                np.sqrt(max(1, len(df[(df["dataset"] == d) & (df["method"] == m_name)]))) for d in datasets_ord]
        ax.bar(x + (i - 1.5) * w, means, w, yerr=sems, capsize=2.5, label=m_name, color=col, alpha=0.92, edgecolor="#0f172a")
    ax.axhline(0.50, color="#f87171", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace(" (", "\n(") for d in datasets_ord], fontsize=8.5, fontweight="bold")
    ax.set_ylim(0.45, 0.88)
    ax.set_ylabel("Held-Out Cross-Run ROC-AUC (Mean ± SEM)")
    ax.set_title("MI vs. Rest Separation Across 5 Upper-Extremity MI Datasets (~90 Participants)", fontweight="bold", fontsize=10.5)
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)

    # Right panel: Per-participant distribution (boxplot + jitter) for Shrinkage LDA across all 5 datasets
    ax2 = axes[1]
    lda_df = df[df["method"] == "CAR+Conn -> Shrinkage LDA"]
    box_data = [lda_df[lda_df["dataset"] == d]["pooled_auc"].values for d in datasets_ord]
    bp = ax2.boxplot(box_data, patch_artist=True, widths=0.5,
                     medianprops=dict(color="#facc15", lw=2.2),
                     boxprops=dict(facecolor="#1e3a5f", edgecolor="#38bdf8", lw=1.3),
                     whiskerprops=dict(color="#94a3b8"), capprops=dict(color="#94a3b8"),
                     flierprops=dict(marker="o", markersize=4, markerfacecolor="#f87171", alpha=0.6))
    rng = np.random.default_rng(42)
    for i, vals in enumerate(box_data, 1):
        jit = rng.normal(0, 0.08, size=len(vals))
        ax2.scatter(np.full(len(vals), i) + jit, vals, c="#34d399", s=24, alpha=0.75, edgecolor="#0f172a", lw=0.4, zorder=5)
    ax2.axhline(0.50, color="#f87171", ls="--", lw=1.2)
    ax2.set_xticks(range(1, len(datasets_ord) + 1))
    ax2.set_xticklabels([d.split(" (")[0] for d in datasets_ord], rotation=20, ha="right", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0.35, 1.02)
    ax2.set_ylabel("Per-Participant Held-Out ROC-AUC")
    ax2.set_title("Responder Distribution per Dataset (Shrinkage LDA)", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="y")

    fig.suptitle("Upper-Extremity Motor Imagery Neurofeedback Generalization Across 5 Independent fNIRS Datasets",
                 fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_fig = os.path.join(FIG_DIR, "09_uemi_5dataset_generalization.png")
    plt.savefig(out_fig, dpi=160)
    plt.close()
    print(f"\nSaved {out_fig} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
