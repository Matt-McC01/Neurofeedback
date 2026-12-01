"""
Head-to-Head Benchmark of 6 Next-Generation fNIRS MI-vs-Rest Search Spaces
on BOTH `mind` (10 healthy participants, 49 ch) and `stroke_bci` (6 participants, 28 ch, Left/Right MI):

  1. Riemannian SPD Manifold:
     1a. Geodesic MDM Distance Ratio (exact Riemannian distance to Rest vs. MI mean)
     1b. Riemannian Tangent Space + Shrinkage LDA
  2. Supervised Metric Learning (Neighborhood Components Analysis — NCA 16-D)
  3. Motor + Rest-Only Pretrained 3D ROI-Grid NIR2Vec (filtered from 67-ds pool to remove negative transfer)
  4. Canonical Double-Gamma HRF-GLM Beta Space (per-channel beta_HbO, beta_HbR, t-stats)
  5. Common Spatial Patterns (CSP) + Motor-Cortex Spatial Filtering
  6. Cap-Agnostic 24-ROI CAR + Connectivity + CBSI (Cui et al. 2010 motion/breathing artifact removal)

Baseline reference from previous rounds:
  - Native CAR+Conn -> Shrinkage LDA (mind Within-Sess=0.640, Cross-Run=0.593; stroke_bci Best-Side=0.796)
  - Native CAR+Conn -> Centroid Mahal (mind Within-Sess=0.606, Cross-Run=0.631; stroke_bci Best-Side=0.759)
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.linalg import eigh
from scipy.stats import gamma as gamma_dist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import GroupKFold
from huggingface_hub import hf_hub_download
import matplotlib.pyplot as plt

from build_67dataset_pool import CACHE_PATH, project_to_roi_grid, TARGET_T
from preprocessing import load_mind_shard
from virtual_space_benchmark import (
    extract_dataset_car,
    compute_window_features,
    ShrinkageLDASpace,
    CentroidDistanceSpace,
    cohens_d,
)
from test_left_right_mi import load_stroke_bci_shard
from train_universal_67ds_spaces import train_method_a, encode_method_a, prepare_universal_inputs

BASE_DIR = os.path.dirname(__file__)
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


# ==============================================================================
# 1. Riemannian SPD Manifold Utilities (Log-Euclidean / Affine-Invariant)
# ==============================================================================
def spd_logm(C: np.ndarray) -> np.ndarray:
    vals, vecs = eigh(C)
    vals = np.maximum(vals, 1e-6)
    return (vecs * np.log(vals)) @ vecs.T


def spd_expm(S: np.ndarray) -> np.ndarray:
    vals, vecs = eigh(S)
    return (vecs * np.exp(np.clip(vals, -20, 20))) @ vecs.T


def spd_invsqrt(C: np.ndarray) -> np.ndarray:
    vals, vecs = eigh(C)
    vals = np.maximum(vals, 1e-6)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def compute_spd_covariances(Xo: np.ndarray, Xr: np.ndarray, reg: float = 0.15) -> np.ndarray:
    """Compute regularized SPD covariance matrices (N, C, C) for HbO+HbR difference (HbO - HbR)."""
    # Use neural coupling signal (HbO - HbR) per channel so C stays compact (28 or 49) & well-conditioned
    X = Xo - Xr
    N, C, T = X.shape
    covs = np.empty((N, C, C), dtype=np.float64)
    eye = np.eye(C, dtype=np.float64)
    for i in range(N):
        xi = X[i] - X[i].mean(axis=-1, keepdims=True)
        c = (xi @ xi.T) / max(T - 1, 1)
        tr = np.trace(c) / C
        covs[i] = (1.0 - reg) * c + reg * max(tr, 1e-4) * eye
    return covs


class RiemannianMDMSpace:
    """Exact Riemannian Geodesic Distance Ratio to Rest Mean vs. MI Mean (Log-Euclidean)."""
    def fit(self, covs_tr: np.ndarray, y_tr: np.ndarray):
        logs = np.array([spd_logm(c) for c in covs_tr])
        self.L0 = logs[y_tr == 0].mean(axis=0)
        self.L1 = logs[y_tr == 1].mean(axis=0)
        return self

    def transform(self, covs: np.ndarray):
        logs = np.array([spd_logm(c) for c in covs])
        d0 = np.linalg.norm(logs - self.L0, ord="fro", axis=(1, 2))
        d1 = np.linalg.norm(logs - self.L1, ord="fro", axis=(1, 2))
        scores = (d0 - d1) / (d0 + d1 + 1e-8)
        return scores


class RiemannianTangentLDASpace:
    """Projects SPD covariances into Tangent Space at the Riemannian Mean, then Shrinkage LDA."""
    def fit(self, covs_tr: np.ndarray, y_tr: np.ndarray):
        logs = np.array([spd_logm(c) for c in covs_tr])
        C_ref = spd_expm(logs.mean(axis=0))
        self.inv_sqrt_ref = spd_invsqrt(C_ref)
        T_tr = self._tangent_vecs(covs_tr)
        self.lda = ShrinkageLDASpace().fit(T_tr, y_tr)
        return self

    def _tangent_vecs(self, covs: np.ndarray) -> np.ndarray:
        N, C, _ = covs.shape
        iu = np.triu_indices(C)
        w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        vecs = np.empty((N, len(iu[0])), dtype=np.float32)
        for i in range(N):
            M = self.inv_sqrt_ref @ covs[i] @ self.inv_sqrt_ref
            S = spd_logm(0.5 * (M + M.T))
            vecs[i] = S[iu] * w
        return vecs

    def transform(self, covs: np.ndarray):
        T = self._tangent_vecs(covs)
        _, scores = self.lda.transform(T)
        return scores


# ==============================================================================
# 2. Supervised Metric Learning (NCA -> Centroid Mahalanobis / Shrinkage LDA)
# ==============================================================================
class NCAMetricSpace:
    def __init__(self, n_components: int = 12):
        self.n_components = n_components

    def fit(self, F_tr: np.ndarray, y_tr: np.ndarray):
        self.scaler = StandardScaler().fit(F_tr)
        Z = self.scaler.transform(F_tr)
        n_pca = min(32, Z.shape[0] - 2, Z.shape[1])
        self.pca = PCA(n_components=n_pca, random_state=42).fit(Z)
        P = self.pca.transform(Z)
        n_comp = min(self.n_components, n_pca)
        self.nca = NeighborhoodComponentsAnalysis(n_components=n_comp, max_iter=80, random_state=42)
        Q = self.nca.fit_transform(P, y_tr)
        self.readout = CentroidDistanceSpace(n_components=n_comp, reg=0.25).fit(Q, y_tr)
        return self

    def transform(self, F: np.ndarray):
        P = self.pca.transform(self.scaler.transform(F))
        Q = self.nca.transform(P)
        _, scores = self.readout.transform(Q)
        return scores


# ==============================================================================
# 4. Canonical Double-Gamma HRF-GLM Beta Space
# ==============================================================================
def extract_hrf_glm_features(Xo: np.ndarray, Xr: np.ndarray, sf: float = 7.5) -> np.ndarray:
    """
    Fit a fast per-window General Linear Model using a canonical double-gamma
    Hemodynamic Response Function (peak=6s, undershoot=16s) + linear drift + intercept.
    Extracts beta_HbO, beta_HbR, t_HbO, t_HbR, and (beta_HbO - beta_HbR) per channel.
    """
    N, C, T = Xo.shape
    t = np.arange(T, dtype=np.float64) / sf
    hrf = gamma_dist.pdf(t, 6.0, scale=1.0) - (1.0 / 6.0) * gamma_dist.pdf(t, 16.0, scale=1.0)
    hrf = hrf / (np.max(np.abs(hrf)) + 1e-8)
    # Design matrix: [HRF, linear_trend, constant]
    X_des = np.column_stack([hrf, np.linspace(-1.0, 1.0, T), np.ones(T)])
    pinv = np.linalg.pinv(X_des)  # (3, T)
    proj = X_des @ pinv           # (T, T)
    cov_b0 = float(np.linalg.inv(X_des.T @ X_des)[0, 0])

    feats = []
    for i in range(N):
        # Solve for all C channels at once: (C, T) @ (T, 3) -> (C, 3)
        bo = Xo[i] @ pinv.T
        br = Xr[i] @ pinv.T
        res_o = Xo[i] - Xo[i] @ proj.T
        res_r = Xr[i] - Xr[i] @ proj.T
        s2_o = np.sum(res_o ** 2, axis=-1) / max(T - 3, 1)
        s2_r = np.sum(res_r ** 2, axis=-1) / max(T - 3, 1)
        to = bo[:, 0] / np.sqrt(s2_o * cov_b0 + 1e-8)
        tr = br[:, 0] / np.sqrt(s2_r * cov_b0 + 1e-8)
        feats.append(np.concatenate([bo[:, 0], br[:, 0], bo[:, 0] - br[:, 0], to, tr, bo[:, 1], br[:, 1]]))
    return np.stack(feats, axis=0).astype(np.float32)


# ==============================================================================
# 5. Common Spatial Patterns (CSP) for fNIRS
# ==============================================================================
class FNIRSCSPSpace:
    """Learns spatial filters maximizing MI variance vs. Rest variance (HbO - HbR)."""
    def __init__(self, n_pairs: int = 6, reg: float = 0.15):
        self.n_pairs = n_pairs
        self.reg = reg

    def fit(self, Xo_tr: np.ndarray, Xr_tr: np.ndarray, y_tr: np.ndarray):
        covs = compute_spd_covariances(Xo_tr, Xr_tr, reg=self.reg)
        C0 = covs[y_tr == 0].mean(axis=0)
        C1 = covs[y_tr == 1].mean(axis=0)
        C_tot = C0 + C1
        # Generalized eigenvalue problem: C1 w = lambda (C0 + C1) w
        vals, vecs = eigh(C1, C_tot)
        order = np.argsort(vals)
        k = min(self.n_pairs, len(order) // 2)
        sel = np.concatenate([order[:k], order[-k:]])
        self.W = vecs[:, sel].T  # (2k, C)
        F_tr = self._project(Xo_tr, Xr_tr)
        self.lda = ShrinkageLDASpace().fit(F_tr, y_tr)
        return self

    def _project(self, Xo: np.ndarray, Xr: np.ndarray) -> np.ndarray:
        X = Xo - Xr
        N = X.shape[0]
        out = np.empty((N, self.W.shape[0] * 2), dtype=np.float32)
        for i in range(N):
            S = self.W @ X[i]  # (2k, T)
            var_log = np.log(np.var(S, axis=-1) + 1e-6)
            mean_v = np.mean(S, axis=-1)
            out[i] = np.concatenate([var_log, mean_v])
        return out

    def transform(self, Xo: np.ndarray, Xr: np.ndarray):
        F = self._project(Xo, Xr)
        _, scores = self.lda.transform(F)
        return scores


# ==============================================================================
# 6. CBSI (Cui et al. 2010) Motion/Breathing Artifact Removal + 24-ROI CAR+Conn
# ==============================================================================
def apply_cbsi(Xo: np.ndarray, Xr: np.ndarray) -> np.ndarray:
    """
    Correlation-Based Signal Improvement (Cui et al., 2010 NeuroImage):
    True neural activation drives HbO UP and HbR DOWN (negatively correlated),
    whereas motion/breathing/systemic noise drives both UP together.
    CBSI_HbO = 0.5 * (HbO - alpha * HbR), where alpha = std(HbO) / std(HbR).
    """
    alpha = (Xo.std(axis=-1, keepdims=True) + 1e-6) / (Xr.std(axis=-1, keepdims=True) + 1e-6)
    cbsi_o = 0.5 * (Xo - alpha * Xr)
    cbsi_r = -cbsi_o / (alpha + 1e-6)
    return cbsi_o.astype(np.float32), cbsi_r.astype(np.float32)


def extract_roi24_car_conn_features(Xo: np.ndarray, Xr: np.ndarray, xyz: np.ndarray, use_cbsi: bool = True) -> np.ndarray:
    if use_cbsi:
        Xo, Xr = apply_cbsi(Xo, Xr)
    feats = []
    for i in range(len(Xo)):
        rw, _ = project_to_roi_grid(Xo[i], Xr[i], xyz)
        ro, rr = rw[:24], rw[24:]
        feats.append(compute_window_features(ro, rr))
    return np.stack(feats, axis=0)


# ==============================================================================
# Main Benchmark Runner
# ==============================================================================
def run_all():
    t0 = time.time()

    # 1. Pretrain Motor + Rest-Only 3D ROI-Grid NIR2Vec from cached 67-dataset pool
    print("[1/4] Training Motor + Rest-Only 3D ROI-Grid NIR2Vec (filtered from 67-ds pool)...", flush=True)
    p_meta = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="meta/datasets.parquet", repo_type="dataset")
    df_meta = pd.read_parquet(p_meta)
    motor_rest_ds = set(df_meta[df_meta["category"].isin(["Motor", "Resting state"])]["name"].tolist())

    pool = np.load(CACHE_PATH, allow_pickle=False)
    mr_mask = np.isin(pool["ds_names"], list(motor_rest_ds))
    print(f"  Filtered pool to {mr_mask.sum()} windows across {len(np.unique(pool['ds_names'][mr_mask]))} Motor + Resting-State datasets.", flush=True)
    mod_mr, _, loss_mr = train_method_a(
        pool["roi_waves"][mr_mask].astype(np.float32),
        pool["roi_masks"][mr_mask].astype(np.float32),
        steps=600,
    )
    print(f"  Motor+Rest ROI-Grid NIR2Vec trained (masked MSE={loss_mr:.4f})", flush=True)

    # 2. Load `mind` (10 healthy, 49 ch)
    print("\n[2/4] Preparing `mind` (10 healthy participants, 49 ch)...", flush=True)
    recs_m, chs_m, xyz_m = load_mind_shard(0)
    dm = extract_dataset_car(recs_m)
    Xo_m, Xr_m, F_m, y_m = dm["Xo"], dm["Xr"], dm["F"], dm["y"]
    subjs_m, runs_m, kinds_m = dm["subjs"], dm["runs"], dm["kinds"]

    covs_m = compute_spd_covariances(Xo_m, Xr_m, reg=0.15)
    glm_m = extract_hrf_glm_features(Xo_m, Xr_m, sf=7.5)
    rw_m, _, _, _ = prepare_universal_inputs(Xo_m, Xr_m, xyz_m)
    Z_mr_m = encode_method_a(mod_mr, rw_m)
    roi24_cbsi_m = extract_roi24_car_conn_features(Xo_m, Xr_m, xyz_m, use_cbsi=True)
    # Also native CBSI + Connectivity (49 ch)
    cbsi_o_m, cbsi_r_m = apply_cbsi(Xo_m, Xr_m)
    F_cbsi_m = np.stack([compute_window_features(cbsi_o_m[i], cbsi_r_m[i]) for i in range(len(Xo_m))], axis=0)

    def eval_mind_method(name, fit_predict_fn):
        ws, cr = [], []
        for s in sorted(np.unique(subjs_m)):
            # Within-session
            ra = []
            for rid in sorted(np.unique(runs_m[subjs_m == s])):
                rm = runs_m == rid
                kr = kinds_m[rm]
                if "rest_open" not in kr or "rest_closed" not in kr:
                    continue
                ir = np.where(rm)[0]
                mi_i = ir[y_m[ir] == 1]
                mid = len(mi_i) // 2
                tr = np.concatenate([ir[kr == "rest_open"], mi_i[:mid]])
                te = np.concatenate([ir[kr == "rest_closed"], mi_i[mid:]])
                sc = fit_predict_fn(tr, te)
                ra.append(roc_auc_score(y_m[te], sc))
            if ra:
                ws.append(np.mean(ra))
            # Cross-run
            sm = subjs_m == s
            sr_ids = sorted(np.unique(runs_m[sm]))
            tr = np.where(sm & (runs_m != sr_ids[-1]))[0]
            te = np.where(sm & (runs_m == sr_ids[-1]))[0]
            sc_cr = fit_predict_fn(tr, te)
            cr.append(roc_auc_score(y_m[te], sc_cr))
        return {
            "space": name,
            "mind_ws_auc": round(float(np.mean(ws)), 3),
            "mind_cr_auc": round(float(np.mean(cr)), 3),
        }

    mind_specs = [
        ("1a. Riemannian Geodesic MDM",           lambda tr, te: RiemannianMDMSpace().fit(covs_m[tr], y_m[tr]).transform(covs_m[te])),
        ("1b. Riemannian Tangent Space + LDA",    lambda tr, te: RiemannianTangentLDASpace().fit(covs_m[tr], y_m[tr]).transform(covs_m[te])),
        ("2. Supervised Metric (NCA + Mahal.)",   lambda tr, te: NCAMetricSpace(12).fit(F_m[tr], y_m[tr]).transform(F_m[te])),
        ("3. Motor+Rest-Only 3D ROI-Grid NIR2Vec",lambda tr, te: ShrinkageLDASpace().fit(Z_mr_m[tr], y_m[tr]).transform(Z_mr_m[te])[1]),
        ("4. Canonical HRF-GLM Beta Space + LDA", lambda tr, te: ShrinkageLDASpace().fit(glm_m[tr], y_m[tr]).transform(glm_m[te])[1]),
        ("5. Common Spatial Patterns (CSP) + LDA",lambda tr, te: FNIRSCSPSpace(6).fit(Xo_m[tr], Xr_m[tr], y_m[tr]).transform(Xo_m[te], Xr_m[te])),
        ("6a. Cap-Agnostic 24-ROI CBSI+Conn LDA", lambda tr, te: ShrinkageLDASpace().fit(roi24_cbsi_m[tr], y_m[tr]).transform(roi24_cbsi_m[te])[1]),
        ("6b. Native CBSI + Connectivity LDA",    lambda tr, te: ShrinkageLDASpace().fit(F_cbsi_m[tr], y_m[tr]).transform(F_cbsi_m[te])[1]),
        ("Baseline: Native CAR+Conn LDA",         lambda tr, te: ShrinkageLDASpace().fit(F_m[tr], y_m[tr]).transform(F_m[te])[1]),
    ]

    print("[3/4] Running head-to-head benchmark on `mind` (49 ch)...", flush=True)
    results = {}
    for name, fn in mind_specs:
        r = eval_mind_method(name, fn)
        results[name] = r
        print(f"  {name:42s} | mind WS={r['mind_ws_auc']:.3f}, CR={r['mind_cr_auc']:.3f}", flush=True)

    # 3. Load `stroke_bci` (6 participants, 28 ch)
    print("\n[4/4] Running head-to-head benchmark on `stroke_bci` (28 ch, Left/Right MI)...", flush=True)
    p_sb = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/stroke_bci/0000.parquet", repo_type="dataset")
    row0_sb = pq.ParquetFile(p_sb).read_row_group(0, columns=["ch_names", "channel_xyz"]).slice(0, 1).to_pydict()
    recs_s, chs_s = load_stroke_bci_shard(0)
    ch_map = {n: c for n, c in zip(row0_sb["ch_names"][0], row0_sb["channel_xyz"][0])}
    xyz_s = np.array([ch_map[c] for c in chs_s], dtype=np.float32)

    Xo_s, Xr_s, y_s, subj_s, run_s = [], [], [], [], []
    lmap = {"Rest": 0, "Left imaging": 1, "Right imaging": 2}
    for rec in recs_s:
        sf = rec["sfreq"]
        ns = rec["hbo"].shape[-1]
        for e in rec["events"]:
            if e["name"] not in lmap:
                continue
            on = float(e["onset"])
            s0, s1 = int(round((on + 2.0) * sf)), int(round((on + 10.0) * sf))
            b0, b1 = int(round((on - 2.0) * sf)), int(round(on * sf))
            if b0 < 0 or s1 > ns:
                continue
            Xo_s.append(rec["hbo"][:, s0:s1] - rec["hbo"][:, b0:b1].mean(-1, keepdims=True))
            Xr_s.append(rec["hbr"][:, s0:s1] - rec["hbr"][:, b0:b1].mean(-1, keepdims=True))
            y_s.append(lmap[e["name"]])
            subj_s.append(rec["subject_id"])
            run_s.append(rec["recording_id"])

    sl = slice(None, None, 3)  # ~3,776 epochs across all 6 participants & runs
    Xo_s = np.stack(Xo_s)[sl]
    Xr_s = np.stack(Xr_s)[sl]
    y_s, subj_s, run_s = np.array(y_s)[sl], np.array(subj_s)[sl], np.array(run_s)[sl]

    F_s = np.stack([compute_window_features(Xo_s[i], Xr_s[i]) for i in range(len(Xo_s))], axis=0)
    covs_s = compute_spd_covariances(Xo_s, Xr_s, reg=0.15)
    glm_s = extract_hrf_glm_features(Xo_s, Xr_s, sf=7.5)
    rw_s, _, _, _ = prepare_universal_inputs(Xo_s, Xr_s, xyz_s)
    Z_mr_s = encode_method_a(mod_mr, rw_s)
    roi24_cbsi_s = extract_roi24_car_conn_features(Xo_s, Xr_s, xyz_s, use_cbsi=True)
    cbsi_o_s, cbsi_r_s = apply_cbsi(Xo_s, Xr_s)
    F_cbsi_s = np.stack([compute_window_features(cbsi_o_s[i], cbsi_r_s[i]) for i in range(len(Xo_s))], axis=0)

    def eval_stroke_method(fit_predict_fn):
        pooled_l, best_l = [], []
        for s in sorted(np.unique(subj_s)):
            s_runs = sorted(np.unique(run_s[subj_s == s]))
            cut = max(1, int(round(0.7 * len(s_runs))))
            tr_r, te_r = s_runs[:cut], s_runs[cut:]
            per = {}
            for tk, pos in [("pooled", [1, 2]), ("left", [1]), ("right", [2])]:
                sm = (subj_s == s) & np.isin(y_s, pos + [0])
                tr = np.where(sm & np.isin(run_s, tr_r))[0]
                te = np.where(sm & np.isin(run_s, te_r))[0]
                yt_tr = np.isin(y_s[tr], pos).astype(int)
                yt_te = np.isin(y_s[te], pos).astype(int)
                sc = fit_predict_fn(tr, yt_tr, te)
                per[tk] = roc_auc_score(yt_te, sc)
            pooled_l.append(per["pooled"])
            best_l.append(max(per["left"], per["right"]))
        return round(float(np.mean(pooled_l)), 3), round(float(np.mean(best_l)), 3)

    stroke_specs = [
        ("1a. Riemannian Geodesic MDM",           lambda tr, yt, te: RiemannianMDMSpace().fit(covs_s[tr], yt).transform(covs_s[te])),
        ("1b. Riemannian Tangent Space + LDA",    lambda tr, yt, te: RiemannianTangentLDASpace().fit(covs_s[tr], yt).transform(covs_s[te])),
        ("2. Supervised Metric (NCA + Mahal.)",   lambda tr, yt, te: NCAMetricSpace(12).fit(F_s[tr], yt).transform(F_s[te])),
        ("3. Motor+Rest-Only 3D ROI-Grid NIR2Vec",lambda tr, yt, te: ShrinkageLDASpace().fit(Z_mr_s[tr], yt).transform(Z_mr_s[te])[1]),
        ("4. Canonical HRF-GLM Beta Space + LDA", lambda tr, yt, te: ShrinkageLDASpace().fit(glm_s[tr], yt).transform(glm_s[te])[1]),
        ("5. Common Spatial Patterns (CSP) + LDA",lambda tr, yt, te: FNIRSCSPSpace(6).fit(Xo_s[tr], Xr_s[tr], yt).transform(Xo_s[te], Xr_s[te])),
        ("6a. Cap-Agnostic 24-ROI CBSI+Conn LDA", lambda tr, yt, te: ShrinkageLDASpace().fit(roi24_cbsi_s[tr], yt).transform(roi24_cbsi_s[te])[1]),
        ("6b. Native CBSI + Connectivity LDA",    lambda tr, yt, te: ShrinkageLDASpace().fit(F_cbsi_s[tr], yt).transform(F_cbsi_s[te])[1]),
        ("Baseline: Native CAR+Conn LDA",         lambda tr, yt, te: ShrinkageLDASpace().fit(F_s[tr], yt).transform(F_s[te])[1]),
    ]

    for name, fn in stroke_specs:
        p_auc, b_auc = eval_stroke_method(fn)
        results[name]["stroke_pooled_auc"] = p_auc
        results[name]["stroke_best_side_auc"] = b_auc
        print(f"  {name:42s} | stroke Pooled={p_auc:.3f}, Best-Side={b_auc:.3f}", flush=True)

    df = pd.DataFrame(list(results.values()))
    df["composite_score"] = (df["mind_ws_auc"] + df["mind_cr_auc"] + df["stroke_best_side_auc"]) / 3.0
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df.to_csv(os.path.join(RES_DIR, "nextgen_spaces_benchmark.csv"), index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n================ NEXT-GEN SEARCH SPACES LEADERBOARD (Sorted by Overall Composite AUC) ================")
    print(df.round(3).to_string(index=False))

    # Plot leaderboard figure
    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
        "grid.color": "#334155", "grid.alpha": 0.45,
    })
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=160)
    y_pos = np.arange(len(df))[::-1]
    h = 0.25
    ax.barh(y_pos + h, df["mind_ws_auc"], h, label="mind (49 ch) Within-Session AUC", color="#38bdf8")
    ax.barh(y_pos,     df["mind_cr_auc"], h, label="mind (49 ch) Cross-Run AUC", color="#34d399")
    ax.barh(y_pos - h, df["stroke_best_side_auc"], h, label="stroke_bci (28 ch) Best-Side Unilateral AUC", color="#f59e0b")
    ax.axvline(0.50, color="#f87171", ls="--", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"#{i+1} {s}" for i, s in enumerate(df["space"])], fontsize=9.5, fontweight="bold")
    ax.set_xlim(0.45, 0.88)
    ax.set_xlabel("Held-Out ROC-AUC (Higher = Cleaner MI vs. Rest Separation)")
    ax.set_title("Next-Generation fNIRS Search Spaces Leaderboard (Riemannian, NCA, HRF-GLM, CSP, CBSI, Motor-Only NIR2Vec)",
                 fontweight="bold", fontsize=11, pad=10)
    ax.grid(axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9)
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "06_nextgen_spaces_leaderboard.png")
    plt.savefig(out_fig, dpi=160)
    plt.close()
    print(f"\nSaved {out_fig} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    run_all()
