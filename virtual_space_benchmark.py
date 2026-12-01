"""
Upgraded 4-Method Virtual Space & Continuous Neurofeedback Benchmark
on `sposso22/fnirs-datasets` (`mind` healthy Motor Imagery cohort, 10 subjects, 30 runs).

Upgrades from ablation diagnostics:
  - 0.01 - 0.12 Hz bandpass filter (suppresses systemic respiration/cardiac & drift)
  - Common Average Reference (CAR) median subtraction to remove superficial scalp noise
    (essential because `mind` has no short-separation channels)
  - Local 3s pre-window baseline referencing (matches real-time neurofeedback trial zeroing)
  - Multi-domain hemodynamic + functional connectivity (upper-tri HbO correlation) features
  - Evaluates all 4 methods across:
      1) Within-Session Chronological (Calibrate first half + rest_open -> Test second half + rest_closed)
      2) Cross-Run (Calibrate Runs 1-2 -> Test Run 3)
      3) Cross-Subject Zero-Shot (5-Fold GroupKFold by Subject)
  - Also exports continuous sliding-window trajectories (0.5s step) for real-time crosshair
    drift analysis and the interactive Virtual Space Explorer.
"""

import os
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, silhouette_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from preprocessing import load_mind_shard, MI_EVENTS, REST_BLOCK_EVENTS

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def preprocess_run_car(rec, low: float = 0.01, high: float = 0.12):
    sf = rec["sfreq"]
    nyq = 0.5 * sf
    sos = butter(4, [low / nyq, high / nyq], btype="bandpass", output="sos")
    ho = sosfiltfilt(sos, rec["hbo"], axis=-1).astype(np.float32)
    hr = sosfiltfilt(sos, rec["hbr"], axis=-1).astype(np.float32)
    # Common Average Reference (median across channels removes global scalp Mayer waves)
    ho = ho - np.median(ho, axis=0, keepdims=True)
    hr = hr - np.median(hr, axis=0, keepdims=True)
    return ho, hr


def compute_window_features(so: np.ndarray, sr: np.ndarray) -> np.ndarray:
    """Compute hemodynamic + log-variance + functional connectivity features for one (C, T) window."""
    C, T = so.shape
    t_ax = np.linspace(-1.0, 1.0, T, dtype=np.float32)
    t_ax /= (np.sum(t_ax ** 2) + 1e-8)

    c_o = np.nan_to_num(np.corrcoef(so), nan=0.0)
    triu = c_o[np.triu_indices(C, k=1)]

    return np.concatenate([
        so.mean(axis=-1),
        so @ t_ax,
        np.log(so.var(axis=-1) + 1e-6),
        np.percentile(so, 90, axis=-1),
        sr.mean(axis=-1),
        sr @ t_ax,
        np.log(sr.var(axis=-1) + 1e-6),
        (so - sr).mean(axis=-1),
        triu,
    ]).astype(np.float32)


def extract_dataset_car(recordings, win_sec: float = 10.0, base_sec: float = 3.0, mi_off: float = 4.0):
    Xo_list, Xr_list, F_list, y_list = [], [], [], []
    subjs, runs, kinds, t_starts = [], [], [], []

    for rec in recordings:
        sf = rec["sfreq"]
        ho, hr = preprocess_run_car(rec)
        n_samp = ho.shape[-1]
        win_len = int(round(win_sec * sf))
        base_len = int(round(base_sec * sf))
        evs = rec["events"]

        for idx, e in enumerate(evs):
            en, on = e["name"], float(e["onset"])
            nxt = float(evs[idx + 1]["onset"]) if idx + 1 < len(evs) else n_samp / sf
            grabs = []
            if en in MI_EVENTS:
                grabs.append((on + mi_off, 1, en))
            elif en in REST_BLOCK_EVENTS:
                t = on + 6.0
                while t + win_sec <= min(nxt - 2.0, on + 86.0):
                    grabs.append((t, 0, en))
                    t += 4.0

            for t0, lbl, k in grabs:
                s0 = int(round(t0 * sf))
                s1 = s0 + win_len
                b0 = s0 - base_len
                b1 = s0
                if b0 < 0 or s1 > n_samp:
                    continue
                so = ho[:, s0:s1] - ho[:, b0:b1].mean(axis=-1, keepdims=True)
                sr = hr[:, s0:s1] - hr[:, b0:b1].mean(axis=-1, keepdims=True)
                Xo_list.append(so)
                Xr_list.append(sr)
                F_list.append(compute_window_features(so, sr))
                y_list.append(lbl)
                subjs.append(rec["subject_id"])
                runs.append(rec["recording_id"])
                kinds.append(k)
                t_starts.append(t0)

    return {
        "Xo": np.stack(Xo_list, axis=0),
        "Xr": np.stack(Xr_list, axis=0),
        "F": np.stack(F_list, axis=0),
        "y": np.array(y_list, dtype=np.int64),
        "subjs": np.array(subjs),
        "runs": np.array(runs),
        "kinds": np.array(kinds),
        "t_starts": np.array(t_starts, dtype=np.float32),
    }


def cohens_d(scores: np.ndarray, y: np.ndarray) -> float:
    s0, s1 = scores[y == 0], scores[y == 1]
    if len(s0) < 2 or len(s1) < 2:
        return 0.0
    pooled = np.sqrt(0.5 * (np.var(s0, ddof=1) + np.var(s1, ddof=1)) + 1e-8)
    return float((np.mean(s1) - np.mean(s0)) / pooled)


def eval_virtual_space(z2d: np.ndarray, scores: np.ndarray, y: np.ndarray) -> dict:
    auc = float(roc_auc_score(y, scores))
    bacc = float(balanced_accuracy_score(y, (scores > 0.0).astype(int)))
    d_val = cohens_d(scores, y)
    sil_2d = float(silhouette_score(z2d, y)) if len(np.unique(y)) > 1 and len(y) > 4 else 0.0
    sil_1d = float(silhouette_score(scores.reshape(-1, 1), y)) if len(np.unique(y)) > 1 and len(y) > 4 else 0.0
    rest_med = float(np.median(scores[y == 0]))
    mi_above = float(np.mean(scores[y == 1] > rest_med))
    return {
        "roc_auc": auc,
        "bal_acc": bacc,
        "cohens_d": d_val,
        "silhouette_2d": sil_2d,
        "silhouette_1d": sil_1d,
        "mi_above_rest_med": mi_above,
    }


# ---------------------------------------------------------------------------
# Method 1: Canonical Hemodynamic ROI Template (Zero-Calibration)
# ---------------------------------------------------------------------------
class CanonicalHemodynamicSpace:
    def __init__(self, n_channels: int = 49):
        self.n_ch = n_channels

    def fit(self, F_tr, y_tr, Xo_tr=None, Xr_tr=None):
        return self

    def transform(self, F, Xo=None, Xr=None):
        C = self.n_ch
        hbo_mean = F[:, 0:C].mean(axis=1)
        hbo_slope = F[:, C : 2 * C].mean(axis=1)
        hbr_mean = F[:, 4 * C : 5 * C].mean(axis=1)
        hb_diff = hbo_mean - hbr_mean
        z2d = np.column_stack([hb_diff, hbo_slope])
        scores = np.tanh(hb_diff / 0.35)
        return z2d, scores


# ---------------------------------------------------------------------------
# Method 2: Calibrated Centroid Distance Ratio (PCA + Mahalanobis)
# ---------------------------------------------------------------------------
class CentroidDistanceSpace:
    def __init__(self, n_components: int = 16, reg: float = 0.35):
        self.n_components = n_components
        self.reg = reg

    def fit(self, F_tr, y_tr, Xo_tr=None, Xr_tr=None):
        self.scaler = StandardScaler().fit(F_tr)
        Z = self.scaler.transform(F_tr)
        n_comp = min(self.n_components, Z.shape[0] - 2, Z.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=42).fit(Z)
        P = self.pca.transform(Z)

        self.mu0 = P[y_tr == 0].mean(axis=0)
        self.mu1 = P[y_tr == 1].mean(axis=0)

        P0 = P[y_tr == 0] - self.mu0
        P1 = P[y_tr == 1] - self.mu1
        cov = (P0.T @ P0 + P1.T @ P1) / max(len(P) - 2, 1)
        cov_reg = (1.0 - self.reg) * cov + self.reg * np.diag(np.diag(cov)) + 1e-4 * np.eye(n_comp)
        self.inv_cov = np.linalg.inv(cov_reg)

        diff = self.mu1 - self.mu0
        self.axis1 = diff / (np.linalg.norm(diff) + 1e-8)
        self.midpoint = 0.5 * (self.mu0 + self.mu1)
        P_c = P - self.midpoint
        P_orth = P_c - np.outer(P_c @ self.axis1, self.axis1)
        _, _, vt = np.linalg.svd(P_orth, full_matrices=False)
        self.axis2 = vt[0]
        return self

    def transform(self, F, Xo=None, Xr=None):
        P = self.pca.transform(self.scaler.transform(F))
        d0 = P - self.mu0
        d1 = P - self.mu1
        d_rest = np.sqrt(np.einsum("ij,jk,ik->i", d0, self.inv_cov, d0) + 1e-8)
        d_mi = np.sqrt(np.einsum("ij,jk,ik->i", d1, self.inv_cov, d1) + 1e-8)
        scores = (d_rest - d_mi) / (d_rest + d_mi + 1e-8)

        P_c = P - self.midpoint
        z2d = np.column_stack([P_c @ self.axis1, P_c @ self.axis2])
        return z2d, scores


# ---------------------------------------------------------------------------
# Method 3: Regularized Shrinkage LDA Virtual Space
# ---------------------------------------------------------------------------
class ShrinkageLDASpace:
    def fit(self, F_tr, y_tr, Xo_tr=None, Xr_tr=None):
        self.scaler = StandardScaler().fit(F_tr)
        Z = self.scaler.transform(F_tr)
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z, y_tr)
        w = self.lda.coef_[0]
        self.w_unit = w / (np.linalg.norm(w) + 1e-8)
        Z_orth = Z - np.outer(Z @ self.w_unit, self.w_unit)
        self.orth_pca = PCA(n_components=1, random_state=42).fit(Z_orth)
        dec_tr = self.lda.decision_function(Z)
        self.dec_std = float(np.std(dec_tr) + 1e-6)
        self.orth_std = float(np.std(self.orth_pca.transform(Z_orth)[:, 0]) + 1e-6)
        return self

    def transform(self, F, Xo=None, Xr=None):
        Z = self.scaler.transform(F)
        dec = self.lda.decision_function(Z)
        # Smooth continuous score in [-1, 1] via tanh of standardized discriminant
        scores = np.tanh(dec / (1.2 * self.dec_std))
        Z_orth = Z - np.outer(Z @ self.w_unit, self.w_unit)
        y_coord = self.orth_pca.transform(Z_orth)[:, 0] / self.orth_std
        z2d = np.column_stack([dec / self.dec_std, y_coord])
        return z2d, scores


# ---------------------------------------------------------------------------
# Method 4a: RBF-SVM Nonlinear Space
# ---------------------------------------------------------------------------
class RBFSVMSpace:
    def fit(self, F_tr, y_tr, Xo_tr=None, Xr_tr=None):
        self.scaler = StandardScaler().fit(F_tr)
        Z = self.scaler.transform(F_tr)
        n_comp = min(24, Z.shape[0] - 2, Z.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=42).fit(Z)
        P = self.pca.transform(Z)
        self.svm = SVC(kernel="rbf", C=1.5, gamma="scale", class_weight="balanced", random_state=42).fit(P, y_tr)
        dec_tr = self.svm.decision_function(P)
        self.dec_std = float(np.std(dec_tr) + 1e-6)
        self.orth_pca = PCA(n_components=1, random_state=42).fit(P)
        self.orth_std = float(np.std(self.orth_pca.transform(P)[:, 0]) + 1e-6)
        return self

    def transform(self, F, Xo=None, Xr=None):
        P = self.pca.transform(self.scaler.transform(F))
        dec = self.svm.decision_function(P)
        scores = np.tanh(dec / (1.2 * self.dec_std))
        y_coord = self.orth_pca.transform(P)[:, 0] / self.orth_std
        z2d = np.column_stack([dec / self.dec_std, y_coord])
        return z2d, scores


# ---------------------------------------------------------------------------
# Method 4b: Compact Spatiotemporal 1D-CNN with 2D Virtual-Space Bottleneck
# ---------------------------------------------------------------------------
class FNIRSNet2D(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Conv1d(32, 32, kernel_size=5, padding=2, stride=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(32 * 4, 24),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(24, 2),
        )
        self.head = nn.Linear(2, 1)

    def forward(self, x):
        z = self.encoder(x)
        logit = self.head(z).squeeze(-1)
        return z, logit


class CNNVirtualSpace:
    def __init__(self, epochs: int = 30, lr: float = 1.5e-3, batch_size: int = 32):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _stack(self, Xo, Xr):
        return np.concatenate([Xo, Xr], axis=1).astype(np.float32)

    def fit(self, F_tr, y_tr, Xo_tr=None, Xr_tr=None):
        torch.manual_seed(42)
        X = self._stack(Xo_tr, Xr_tr)
        self.mean_ = X.mean(axis=(0, 2), keepdims=True)
        self.std_ = X.std(axis=(0, 2), keepdims=True) + 1e-6
        Xn = (X - self.mean_) / self.std_

        self.model = FNIRSNet2D(Xn.shape[1]).to(self.device)
        pos_w = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], dtype=torch.float32, device=self.device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=2e-2)
        dl = DataLoader(TensorDataset(torch.from_numpy(Xn), torch.from_numpy(y_tr.astype(np.float32))),
                        batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for _ in range(self.epochs):
            for bx, by in dl:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                z, logit = self.model(bx)
                loss = bce(logit, by)
                if (by == 0).sum() > 1 and (by == 1).sum() > 1:
                    z0, z1 = z[by == 0], z[by == 1]
                    c0, c1 = z0.mean(dim=0), z1.mean(dim=0)
                    intra = ((z0 - c0) ** 2).mean() + ((z1 - c1) ** 2).mean()
                    inter = ((c1 - c0) ** 2).sum() + 1e-4
                    loss = loss + 0.08 * (intra / inter)
                loss.backward()
                opt.step()
        return self

    def transform(self, F, Xo=None, Xr=None):
        X = self._stack(Xo, Xr)
        Xn = (X - self.mean_) / self.std_
        self.model.eval()
        with torch.no_grad():
            z, logit = self.model(torch.from_numpy(Xn).to(self.device))
            z2d = z.cpu().numpy()
            probs = torch.sigmoid(logit).cpu().numpy()
        scores = 2.0 * probs - 1.0
        return z2d, scores


def build_continuous_trajectories(recs, data, target_subjects=("sub-01", "sub-06", "sub-09", "sub-04")):
    """
    For selected subjects (spanning distinct -> overlapping clusters), calibrate all 4 methods
    on the first half of Run 2 (or Runs 1-2) and simulate continuous real-time sliding-window
    crosshair trajectories (step = 1.0s) over a held-out segment containing BOTH Rest and MI!
    """
    trajectories = {}
    win_sec, base_sec, step_sec = 10.0, 3.0, 1.0

    for s in target_subjects:
        s_recs = [r for r in recs if r["subject_id"] == s]
        # Pick a run that has both rest_open and rest_closed
        rec = None
        for r in reversed(s_recs):
            ev_names = {e["name"] for e in r["events"]}
            if "rest_open" in ev_names and "rest_closed" in ev_names:
                rec = r
                break
        if rec is None:
            continue

        # Train models on all windows from first half of this run + other runs of this subject
        # (Strict chronological: exclude second half of `rec`!)
        r_mask = data["runs"] == rec["recording_id"]
        other_mask = (data["subjs"] == s) & (~r_mask)
        rc_events = [e for e in rec["events"] if e["name"] == "rest_closed"]
        t_split = float(rc_events[0]["onset"]) - 5.0  # Split right before rest_closed + 2nd MI block!

        tr_mask = other_mask | (r_mask & (data["t_starts"] < t_split - 15.0))
        te_mask = r_mask & (data["t_starts"] >= t_split)

        F_tr, y_tr, Xo_tr, Xr_tr = data["F"][tr_mask], data["y"][tr_mask], data["Xo"][tr_mask], data["Xr"][tr_mask]

        fitted = {
            "1_Canonical_ROI": CanonicalHemodynamicSpace(n_channels=Xo_tr.shape[1]).fit(F_tr, y_tr, Xo_tr, Xr_tr),
            "2_Centroid_Mahalanobis": CentroidDistanceSpace(n_components=16, reg=0.35).fit(F_tr, y_tr, Xo_tr, Xr_tr),
            "3_Shrinkage_LDA": ShrinkageLDASpace().fit(F_tr, y_tr, Xo_tr, Xr_tr),
            "4a_RBF_SVM": RBFSVMSpace().fit(F_tr, y_tr, Xo_tr, Xr_tr),
            "4b_1DCNN_2DSpace": CNNVirtualSpace(epochs=30).fit(F_tr, y_tr, Xo_tr, Xr_tr),
        }

        # Extract continuous 1s-stride sliding windows across [t_split, t_split + 240s]
        # (covers ~85s of rest_closed + ~5 consecutive MI trials!)
        ho, hr = preprocess_run_car(rec)
        sf = rec["sfreq"]
        win_len = int(round(win_sec * sf))
        base_len = int(round(base_sec * sf))
        n_samp = ho.shape[-1]

        t_start = max(t_split + 5.0, base_sec + 1.0)
        t_end = min(t_start + 240.0, (n_samp / sf) - win_sec - 1.0)
        t_grid = np.arange(t_start, t_end, step_sec)

        # Ground-truth phase label at each t in t_grid (window midpoint t + win_sec/2)
        evs = rec["events"]
        mi_onsets = [float(e["onset"]) for e in evs if e["name"] in MI_EVENTS]
        rc_onset = float(rc_events[0]["onset"])

        F_sl, Xo_sl, Xr_sl, phase_lbls, t_rel = [], [], [], [], []
        for t0 in t_grid:
            s0 = int(round(t0 * sf))
            s1 = s0 + win_len
            b0 = s0 - base_len
            b1 = s0
            if b0 < 0 or s1 > n_samp:
                continue
            so = ho[:, s0:s1] - ho[:, b0:b1].mean(axis=-1, keepdims=True)
            sr = hr[:, s0:s1] - hr[:, b0:b1].mean(axis=-1, keepdims=True)
            F_sl.append(compute_window_features(so, sr))
            Xo_sl.append(so)
            Xr_sl.append(sr)
            t_mid = t0 + 0.5 * win_sec
            # Label: 1 if inside [mi_onset + 2, mi_onset + 19], 0 if inside rest_closed [rc_onset, rc_onset + 88], else -1 (transition)
            if any((mo + 2.0) <= t_mid <= (mo + 19.0) for mo in mi_onsets):
                phase_lbls.append(1)
            elif rc_onset <= t_mid <= rc_onset + 88.0:
                phase_lbls.append(0)
            else:
                phase_lbls.append(-1)
            t_rel.append(round(float(t0 - t_start), 2))

        F_sl = np.stack(F_sl, axis=0)
        Xo_sl = np.stack(Xo_sl, axis=0)
        Xr_sl = np.stack(Xr_sl, axis=0)

        subj_out = {
            "subject_id": s,
            "recording_id": rec["recording_id"],
            "t_sec": t_rel,
            "phase": [int(p) for p in phase_lbls],  # 0=Rest, 1=MI, -1=Transition
            "methods": {},
        }

        for m_name, mdl in fitted.items():
            # Calibration cluster points (so explorer can draw Rest & MI clusters!)
            z_tr, s_tr = mdl.transform(F_tr, Xo_tr, Xr_tr)
            z_te, s_te = mdl.transform(data["F"][te_mask], data["Xo"][te_mask], data["Xr"][te_mask])
            z_sl, s_sl = mdl.transform(F_sl, Xo_sl, Xr_sl)

            # Standardize 2D coordinates by calibration cloud for clean plotting
            z_mu = z_tr.mean(axis=0)
            z_sd = z_tr.std(axis=0) + 1e-6
            z_tr_n = (z_tr - z_mu) / z_sd
            z_te_n = (z_te - z_mu) / z_sd
            z_sl_n = (z_sl - z_mu) / z_sd

            # Ensure MI centroid sits on +X side of 2D virtual space for intuitive visual target!
            c0 = z_tr_n[y_tr == 0].mean(axis=0)
            c1 = z_tr_n[y_tr == 1].mean(axis=0)
            if c1[0] < c0[0]:
                z_tr_n[:, 0] *= -1
                z_te_n[:, 0] *= -1
                z_sl_n[:, 0] *= -1
                c0[0] *= -1
                c1[0] *= -1

            te_auc = float(roc_auc_score(data["y"][te_mask], s_te))
            subj_out["methods"][m_name] = {
                "heldout_auc": round(te_auc, 3),
                "rest_centroid": [round(float(c0[0]), 3), round(float(c0[1]), 3)],
                "mi_centroid": [round(float(c1[0]), 3), round(float(c1[1]), 3)],
                "calib_rest_xy": np.round(z_tr_n[y_tr == 0], 3).tolist(),
                "calib_mi_xy": np.round(z_tr_n[y_tr == 1], 3).tolist(),
                "test_rest_xy": np.round(z_te_n[data["y"][te_mask] == 0], 3).tolist(),
                "test_mi_xy": np.round(z_te_n[data["y"][te_mask] == 1], 3).tolist(),
                "traj_xy": np.round(z_sl_n, 3).tolist(),
                "traj_score": np.round(s_sl, 4).tolist(),
            }

        trajectories[s] = subj_out
        print(f"  Exported continuous trajectory for {s} ({len(t_rel)} steps, held-out LDA AUC={subj_out['methods']['3_Shrinkage_LDA']['heldout_auc']:.3f})")

    return trajectories


def run_full_benchmark():
    t0 = time.time()
    print("Loading `mind` shard 0 (10 healthy participants, 30 runs)...")
    recs, chs, xyz = load_mind_shard(0)
    data = extract_dataset_car(recs)
    Xo, Xr, F, y = data["Xo"], data["Xr"], data["F"], data["y"]
    subjs, runs, kinds = data["subjs"], data["runs"], data["kinds"]
    print(f"Extracted {len(y)} CAR-cleaned 10s windows (Rest={(y==0).sum()}, MI={(y==1).sum()}), {F.shape[1]} features.")

    methods = {
        "1_Canonical_ROI": lambda: CanonicalHemodynamicSpace(n_channels=Xo.shape[1]),
        "2_Centroid_Mahalanobis": lambda: CentroidDistanceSpace(n_components=16, reg=0.35),
        "3_Shrinkage_LDA": lambda: ShrinkageLDASpace(),
        "4a_RBF_SVM": lambda: RBFSVMSpace(),
        "4b_1DCNN_2DSpace": lambda: CNNVirtualSpace(epochs=30),
    }

    rows = []
    saved_emb = {}

    # 1. Within-Session Chronological (Calibrate first half + rest_open -> Test second half + rest_closed)
    print("\n[1/3] Within-Session Chronological (Calibrate 1st half -> Live Feedback 2nd half)...")
    for m_name, m_fn in methods.items():
        for s in sorted(np.unique(subjs)):
            s_runs = sorted(np.unique(runs[subjs == s]))
            s_metrics = []
            for r_id in s_runs:
                rm = runs == r_id
                k_r = kinds[rm]
                if "rest_open" not in k_r or "rest_closed" not in k_r:
                    continue
                idx_r = np.where(rm)[0]
                mi_idx = idx_r[y[idx_r] == 1]
                mid = len(mi_idx) // 2
                tr_idx = np.concatenate([idx_r[k_r == "rest_open"], mi_idx[:mid]])
                te_idx = np.concatenate([idx_r[k_r == "rest_closed"], mi_idx[mid:]])
                mdl = m_fn().fit(F[tr_idx], y[tr_idx], Xo[tr_idx], Xr[tr_idx])
                z2d, sc = mdl.transform(F[te_idx], Xo[te_idx], Xr[te_idx])
                s_metrics.append(eval_virtual_space(z2d, sc, y[te_idx]))
            if s_metrics:
                avg_m = {k: float(np.mean([m[k] for m in s_metrics])) for k in s_metrics[0]}
                avg_m.update({"protocol": "Within-Session", "method": m_name, "subject": s})
                rows.append(avg_m)

    # 2. Cross-Run (Calibrate Runs 1-2 -> Test Held-Out Run 3)
    print("[2/3] Cross-Run (Calibrate Runs 1-2 -> Test Held-Out Run 3)...")
    for m_name, m_fn in methods.items():
        all_z, all_s, all_y, all_sub = [], [], [], []
        for s in sorted(np.unique(subjs)):
            s_mask = subjs == s
            s_runs = sorted(np.unique(runs[s_mask]))
            te_run = s_runs[-1]
            tr_mask = s_mask & (runs != te_run)
            te_mask = s_mask & (runs == te_run)
            mdl = m_fn().fit(F[tr_mask], y[tr_mask], Xo[tr_mask], Xr[tr_mask])
            z2d, sc = mdl.transform(F[te_mask], Xo[te_mask], Xr[te_mask])
            m = eval_virtual_space(z2d, sc, y[te_mask])
            m.update({"protocol": "Cross-Run", "method": m_name, "subject": s})
            rows.append(m)
            all_z.append(z2d); all_s.append(sc); all_y.append(y[te_mask]); all_sub.append(subjs[te_mask])
        saved_emb[f"crossrun_{m_name}_z2d"] = np.concatenate(all_z)
        saved_emb[f"crossrun_{m_name}_scores"] = np.concatenate(all_s)
        saved_emb[f"crossrun_{m_name}_y"] = np.concatenate(all_y)
        saved_emb[f"crossrun_{m_name}_subj"] = np.concatenate(all_sub)

    # 3. Cross-Subject Zero-Shot (5-Fold GroupKFold)
    print("[3/3] Cross-Subject Zero-Shot (5-Fold GroupKFold by Subject)...")
    gkf = GroupKFold(n_splits=5)
    for m_name, m_fn in methods.items():
        for tr_idx, te_idx in gkf.split(F, y, groups=subjs):
            mdl = m_fn().fit(F[tr_idx], y[tr_idx], Xo[tr_idx], Xr[tr_idx])
            z2d, sc = mdl.transform(F[te_idx], Xo[te_idx], Xr[te_idx])
            for s in sorted(np.unique(subjs[te_idx])):
                sm = subjs[te_idx] == s
                m = eval_virtual_space(z2d[sm], sc[sm], y[te_idx][sm])
                m.update({"protocol": "Cross-Subject", "method": m_name, "subject": s})
                rows.append(m)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(OUT_DIR, "per_subject_results.csv"), index=False)

    summary = (
        df_res.groupby(["protocol", "method"])[["roc_auc", "bal_acc", "cohens_d", "silhouette_2d", "silhouette_1d", "mi_above_rest_med"]]
        .agg(["mean", "std"])
        .round(3)
    )
    summary.to_csv(os.path.join(OUT_DIR, "benchmark_summary.csv"))
    np.savez_compressed(os.path.join(OUT_DIR, "virtual_space_embeddings.npz"), **saved_emb)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("\n================ UPGRADED BENCHMARK SUMMARY (Mean ± SD across 10 Healthy Subjects) ================")
    print(summary)

    print("\nExporting continuous real-time trajectories for interactive Virtual Space Explorer...")
    trajs = build_continuous_trajectories(recs, data)
    with open(os.path.join(OUT_DIR, "explorer_trajectories.json"), "w", encoding="utf-8") as f:
        json.dump(trajs, f)

    print(f"\nAll done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    run_full_benchmark()
