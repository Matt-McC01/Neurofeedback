"""
Trains and benchmarks Supercharged `NIR2Vec` (Motor-SSL + Supervised Contrastive Loss)
alongside ALL top models (`24-ROI CAR+Conn LDA`, `24-ROI NCA + Mahal.`, `24-ROI HRF-GLM`)
on the Expanded 4-Dataset Motor-MI Superpool (15,721 windows: 15 `stroke_bci` patients,
20 `mind` healthy participants, `finemi`, `hefmi_ich`).

Strict zero-leakage splits:
  - `stroke_bci` (15 patients): first 70% chronological runs = train, last 30% = test
  - `mind` (20 healthy): Runs 1-2 = train, Run 3 = held-out cross-run test
  - Cross-Dataset Zero-Shot:
      * Train strictly on `stroke_bci` (28 ch) + unlabeled -> Test ZERO-SHOT on `mind` (49 ch)
      * Train strictly on `mind` (49 ch) + unlabeled -> Test ZERO-SHOT on `stroke_bci` (28 ch)

Saves:
  - results/supercharged_multidataset_benchmark.csv
  - figures/08_supercharged_nir2vec_and_multidataset.png
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F_nn
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NeighborhoodComponentsAnalysis

from build_motor_mi_superpool import SUPERPOOL_PATH
from build_67dataset_pool import TARGET_T
from virtual_space_benchmark import compute_window_features, ShrinkageLDASpace, CentroidDistanceSpace
from benchmark_nextgen_spaces import extract_hrf_glm_features

BASE_DIR = os.path.dirname(__file__)
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# Supercharged NIR2Vec Architecture (Residual Multi-Scale 1D-CNN + SupCon Head)
# ==============================================================================
class TemporalMeans(nn.Module):
    def forward(self, x):
        return torch.stack([p.mean(-1) for p in torch.tensor_split(x, 3, dim=-1)], -1)


class SuperchargedNIR2Vec(nn.Module):
    def __init__(self, n_rois: int = 24, seq_len: int = TARGET_T, latent_dim: int = 32):
        super().__init__()
        self.in_ch = 2 * n_rois
        self.seq_len = seq_len
        self.conv1 = nn.Sequential(
            nn.Conv1d(self.in_ch, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.pool = TemporalMeans()
        self.proj = nn.Linear(64 * 3, latent_dim)
        # Masked-patch reconstruction decoder
        self.decoder = nn.Linear(latent_dim, self.in_ch * seq_len)
        # Contrastive projection head (used during SupCon training)
        self.supcon_head = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16),
        )

    def encode(self, x):
        h = self.conv1(x)
        h = h + self.conv2(h)
        h = h + self.conv3(h)
        z = self.proj(self.pool(h).flatten(1))
        return z

    def forward(self, x):
        z = self.encode(x)
        recon = self.decoder(z).reshape(-1, self.in_ch, self.seq_len)
        c = F_nn.normalize(self.supcon_head(z), dim=-1)
        return recon, z, c


def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.15) -> torch.Tensor:
    """Supervised Contrastive Loss (Khosla et al., 2020) on labeled subset of a batch."""
    valid = labels >= 0
    if valid.sum() < 4:
        return torch.tensor(0.0, device=features.device)
    f = features[valid]
    y = labels[valid]
    n = f.shape[0]
    sim = (f @ f.T) / temperature
    # Mask out self-contrast
    eye = torch.eye(n, dtype=torch.bool, device=f.device)
    sim = sim.masked_fill(eye, -1e9)
    pos_mask = (y[:, None] == y[None, :]) & (~eye)
    has_pos = pos_mask.sum(dim=1) > 0
    if not has_pos.any():
        return torch.tensor(0.0, device=f.device)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp(min=1.0)
    return -mean_log_pos[has_pos].mean()


def train_nir2vec(roi_waves, roi_masks, y_binary, train_mask, use_supcon=True, steps=700, batch_size=96, seed=42):
    """
    Train SuperchargedNIR2Vec strictly on `train_mask` samples.
    - Masked-patch reconstruction runs on ALL training samples (including unlabeled finemi/hefmi_ich).
    - SupCon loss runs on labeled training samples (y_binary in {0, 1}) when use_supcon=True.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_idx = np.where(train_mask)[0]
    X = torch.from_numpy(roi_waves[tr_idx].astype(np.float32))
    M = torch.from_numpy(np.concatenate([roi_masks[tr_idx], roi_masks[tr_idx]], axis=1).astype(np.float32))
    Y = torch.from_numpy(y_binary[tr_idx].astype(np.int64))

    model = SuperchargedNIR2Vec().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(seed + 100)

    N, C, T = X.shape
    n_patches = T // 5
    model.train()
    for step in range(steps):
        b_i = rng.integers(0, N, size=batch_size)
        bx = X[b_i].to(DEVICE)
        bm = M[b_i].to(DEVICE)[:, :, None]
        by = Y[b_i].to(DEVICE)

        pos = torch.rand(batch_size, n_patches, generator=gen).argsort(1)[:, :5]
        pmask = torch.zeros(batch_size, n_patches, dtype=torch.bool)
        pmask.scatter_(1, pos, True)
        tmask = pmask.repeat_interleave(5, dim=1)[:, None, :].to(DEVICE).expand_as(bx)

        recon, _, c_masked = model(bx.masked_fill(tmask, 0.0))
        vm = tmask.float() * bm
        loss_rec = ((recon - bx).square() * vm).sum() / (vm.sum() + 1e-6)

        if use_supcon:
            # Clean forward pass for contrastive MI vs Rest alignment
            _, _, c_clean = model(bx)
            loss_sc = supcon_loss(c_clean, by, temperature=0.18)
            loss = loss_rec + 0.35 * loss_sc
        else:
            loss = loss_rec

        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    return model


@torch.no_grad()
def encode_all(model, roi_waves):
    X = torch.from_numpy(roi_waves.astype(np.float32))
    outs = [model.encode(part.to(DEVICE)).cpu().numpy() for part in X.split(256)]
    return np.concatenate(outs, axis=0)


class NCA2DSpace:
    def __init__(self, n_components=12, max_fit_samples=250):
        self.n_components = n_components
        self.max_fit_samples = max_fit_samples

    def fit(self, F_tr, y_tr):
        self.scaler = StandardScaler().fit(F_tr)
        Z = self.scaler.transform(F_tr)
        n_pca = min(32, Z.shape[0] - 2, Z.shape[1])
        self.pca = PCA(n_components=n_pca, random_state=42).fit(Z)
        P = self.pca.transform(Z)
        n_c = min(self.n_components, n_pca)
        # Subsample evenly if large so O(N^2) NCA stays fast
        if len(P) > self.max_fit_samples:
            step = max(1, len(P) // self.max_fit_samples)
            P_fit, y_fit = P[::step][:self.max_fit_samples], y_tr[::step][:self.max_fit_samples]
        else:
            P_fit, y_fit = P, y_tr
        self.nca = NeighborhoodComponentsAnalysis(n_components=n_c, max_iter=35, random_state=42)
        self.nca.fit(P_fit, y_fit)
        Q = self.nca.transform(P)
        self.cen = CentroidDistanceSpace(n_components=n_c, reg=0.25).fit(Q, y_tr)
        return self

    def transform(self, F):
        Q = self.nca.transform(self.pca.transform(self.scaler.transform(F)))
        return self.cen.transform(Q)


def draw_ellipse(ax, pts, color, n_std=1.5):
    if len(pts) < 3:
        return
    mean = np.mean(pts, axis=0)
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = np.maximum(vals[order], 1e-6), vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(vals)
    ax.add_patch(Ellipse(xy=mean, width=w, height=h, angle=theta,
                         edgecolor=color, facecolor=color, alpha=0.16, lw=1.6))
    ax.scatter(mean[0], mean[1], c=color, s=85, marker="X", edgecolor="#0f172a", lw=1.0, zorder=6)


def norm_and_orient(z_tr, y_tr, z_te):
    mu, sd = z_tr.mean(0), z_tr.std(0) + 1e-6
    ztr, zte = (z_tr - mu) / sd, (z_te - mu) / sd
    if ztr[y_tr == 1, 0].mean() < ztr[y_tr == 0, 0].mean():
        ztr[:, 0] *= -1; zte[:, 0] *= -1
    return ztr, zte


def main():
    t0 = time.time()
    print(f"Loading Expanded Motor-MI Superpool from {SUPERPOOL_PATH}...", flush=True)
    sp = np.load(SUPERPOOL_PATH, allow_pickle=False)
    rw = sp["roi_waves"].astype(np.float32)  # (N, 48, 75)
    rm = sp["roi_masks"].astype(np.float32)  # (N, 24)
    y_raw = sp["y"].astype(np.int64)         # -1=unlabeled, 0=Rest, 1=MI/Left, 2=Right
    ds = sp["dataset"]
    sub = sp["subject"]
    run = sp["run"]
    y_bin = np.where(y_raw > 0, 1, y_raw)    # -1=unlabeled, 0=Rest, 1=MI

    # Build strict chronological train/test masks per participant (zero leakage!)
    is_test = np.zeros(len(y_raw), dtype=bool)
    for dname in ("stroke_bci", "mind"):
        dm = ds == dname
        for s in sorted(np.unique(sub[dm])):
            sm = dm & (sub == s)
            s_runs = sorted(np.unique(run[sm]))
            if len(s_runs) < 2:
                continue
            if dname == "stroke_bci":
                cut = max(1, int(round(0.7 * len(s_runs))))
                te_runs = s_runs[cut:]
            else:
                te_runs = [s_runs[-1]]
            is_test |= (sm & np.isin(run, te_runs))
    is_train = ~is_test
    print(f"Split: train={is_train.sum()} windows, held-out test={is_test.sum()} windows (15 stroke_bci + 20 mind).", flush=True)

    # Precompute 24-ROI CAR+Connectivity and 24-ROI HRF-GLM features for all labeled windows
    print("[1/5] Extracting cap-agnostic 24-ROI CAR+Connectivity & HRF-GLM features...", flush=True)
    labeled_mask = y_raw >= 0
    F_conn = np.zeros((len(y_raw), 24 * 8 + (24 * 23) // 2), dtype=np.float32)
    F_glm = np.zeros((len(y_raw), 24 * 7), dtype=np.float32)
    lab_idx = np.where(labeled_mask)[0]
    Xo_lab, Xr_lab = rw[lab_idx, :24, :], rw[lab_idx, 24:, :]
    for k, i in enumerate(lab_idx):
        F_conn[i] = compute_window_features(Xo_lab[k], Xr_lab[k])
    F_glm[lab_idx] = extract_hrf_glm_features(Xo_lab, Xr_lab, sf=7.5)

    # Train both Motor-SSL (unsupervised) and Supercharged (Motor-SSL + SupCon) strictly on `is_train`!
    print("[2/5] Training NIR2Vec-MotorSSL (Unsupervised, 15,721-window pool)...", flush=True)
    mod_ssl = train_nir2vec(rw, rm, y_bin, is_train, use_supcon=False, steps=700)
    Z_ssl = encode_all(mod_ssl, rw)

    print("[3/5] Training NIR2Vec-Supercharged (Motor-SSL + SupCon, strictly train runs)...", flush=True)
    mod_sup = train_nir2vec(rw, rm, y_bin, is_train, use_supcon=True, steps=700)
    Z_sup = encode_all(mod_sup, rw)

    # Also train strict Leave-One-Dataset-Out encoders for Cross-Dataset Zero-Shot evaluation!
    print("[4/5] Training Leave-One-Dataset-Out Cross-Dataset Zero-Shot encoders...", flush=True)
    mod_lodo_to_mind = train_nir2vec(rw, rm, y_bin, ds != "mind", use_supcon=True, steps=550)
    Z_lodo_mind = encode_all(mod_lodo_to_mind, rw)
    mod_lodo_to_stroke = train_nir2vec(rw, rm, y_bin, ds != "stroke_bci", use_supcon=True, steps=550)
    Z_lodo_stroke = encode_all(mod_lodo_to_stroke, rw)

    # Evaluate all 5 models on Expanded stroke_bci (ALL 15 patients) + Expanded mind (20 healthy)
    print("[5/5] Evaluating all 5 models across ALL 15 stroke_bci + 20 mind + Cross-Dataset Zero-Shot...", flush=True)
    models_eval = [
        ("1. NIR2Vec-Supercharged (Motor-SSL+SupCon)", Z_sup,  lambda: ShrinkageLDASpace(),           Z_lodo_mind, Z_lodo_stroke),
        ("2. NIR2Vec-MotorSSL (Unsupervised 15k)",     Z_ssl,  lambda: ShrinkageLDASpace(),           Z_ssl,       Z_ssl),
        ("3. 24-ROI CAR+Conn -> Shrinkage LDA",        F_conn, lambda: ShrinkageLDASpace(),           F_conn,      F_conn),
        ("4. 24-ROI CAR+Conn -> NCA + Mahal.",         F_conn, lambda: NCA2DSpace(12),                F_conn,      F_conn),
        ("5. 24-ROI HRF-GLM Beta -> Shrinkage LDA",    F_glm,  lambda: ShrinkageLDASpace(),           F_glm,       F_glm),
    ]

    summary_rows = []
    for m_name, X_feat, m_fn, X_to_mind, X_to_stroke in models_eval:
        # A. Expanded stroke_bci (ALL 15 patients: Pooled & Best-Side Unilateral)
        sb_pooled, sb_best = [], []
        for s in sorted(np.unique(sub[ds == "stroke_bci"])):
            sm = (ds == "stroke_bci") & (sub == s)
            per = {}
            for tk, pos in [("pooled", [1, 2]), ("left", [1]), ("right", [2])]:
                tm = sm & np.isin(y_raw, pos + [0])
                tr, te = tm & is_train, tm & is_test
                yt_tr, yt_te = np.isin(y_raw[tr], pos).astype(int), np.isin(y_raw[te], pos).astype(int)
                if len(np.unique(yt_tr)) < 2 or len(np.unique(yt_te)) < 2:
                    continue
                mdl = m_fn().fit(X_feat[tr], yt_tr)
                _, sc = mdl.transform(X_feat[te])
                per[tk] = roc_auc_score(yt_te, sc)
            if len(per) == 3:
                sb_pooled.append(per["pooled"])
                sb_best.append(max(per["left"], per["right"]))

        # B. Expanded mind (20 healthy participants: Cross-Run)
        mind_cr = []
        for s in sorted(np.unique(sub[ds == "mind"])):
            sm = (ds == "mind") & (sub == s)
            tr, te = sm & is_train, sm & is_test
            if len(np.unique(y_bin[tr])) < 2 or len(np.unique(y_bin[te])) < 2:
                continue
            mdl = m_fn().fit(X_feat[tr], y_bin[tr])
            _, sc = mdl.transform(X_feat[te])
            mind_cr.append(roc_auc_score(y_bin[te], sc))

        # C. Cross-Dataset Zero-Shot: stroke_bci (28 ch) -> mind (49 ch) AND mind -> stroke_bci
        # Use Shrinkage LDA on the shared 24-ROI representation (fast & clean zero-shot readout)
        tr_sb = (ds == "stroke_bci") & (y_bin >= 0)
        te_md = (ds == "mind") & (y_bin >= 0)
        mdl_s2m = ShrinkageLDASpace().fit(X_to_mind[tr_sb], y_bin[tr_sb])
        _, sc_s2m = mdl_s2m.transform(X_to_mind[te_md])
        auc_s2m = float(np.mean([
            roc_auc_score(y_bin[te_md][sub[te_md] == s], sc_s2m[sub[te_md] == s])
            for s in sorted(np.unique(sub[te_md])) if len(np.unique(y_bin[te_md][sub[te_md] == s])) == 2
        ]))

        mdl_m2s = ShrinkageLDASpace().fit(X_to_stroke[te_md], y_bin[te_md])
        _, sc_m2s = mdl_m2s.transform(X_to_stroke[tr_sb])
        auc_m2s = float(np.mean([
            roc_auc_score(y_bin[tr_sb][sub[tr_sb] == s], sc_m2s[sub[tr_sb] == s])
            for s in sorted(np.unique(sub[tr_sb])) if len(np.unique(y_bin[tr_sb][sub[tr_sb] == s])) == 2
        ]))

        row = {
            "model": m_name,
            "stroke15_pooled_auc": round(float(np.mean(sb_pooled)), 3),
            "stroke15_best_side_auc": round(float(np.mean(sb_best)), 3),
            "mind20_cross_run_auc": round(float(np.mean(mind_cr)), 3),
            "zeroshot_stroke_to_mind": round(auc_s2m, 3),
            "zeroshot_mind_to_stroke": round(auc_m2s, 3),
        }
        summary_rows.append(row)
        print(f"  {m_name:44s} | stroke15 Best={row['stroke15_best_side_auc']:.3f} | mind20 CR={row['mind20_cross_run_auc']:.3f} | LODO s->m={row['zeroshot_stroke_to_mind']:.3f}, m->s={row['zeroshot_mind_to_stroke']:.3f}", flush=True)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(RES_DIR, "supercharged_multidataset_benchmark.csv"), index=False)
    print("\n================ SUPERCHARGED MULTI-DATASET BENCHMARK (15,721 Windows) ================")
    print(df_sum.to_string(index=False))

    # ==========================================================================
    # Generate Separation Figure (`08_supercharged_nir2vec_and_multidataset.png`)
    # ==========================================================================
    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
        "grid.color": "#334155", "grid.alpha": 0.4,
    })

    fig = plt.figure(figsize=(17.5, 11.5), dpi=160)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1.0, 1.0], hspace=0.42, wspace=0.28)

    # Top panel: Expanded Cohort + Cross-Dataset Zero-Shot Bar Chart
    ax_top = fig.add_subplot(gs[0, :])
    x = np.arange(len(df_sum))
    w = 0.20
    ax_top.bar(x - 1.5 * w, df_sum["stroke15_best_side_auc"], w, label="stroke_bci (ALL 15 pts) Best-Side AUC", color="#34d399")
    ax_top.bar(x - 0.5 * w, df_sum["mind20_cross_run_auc"],   w, label="mind (20 healthy) Cross-Run AUC", color="#38bdf8")
    ax_top.bar(x + 0.5 * w, df_sum["zeroshot_stroke_to_mind"],w, label="Cross-Dataset Zero-Shot: stroke -> mind", color="#f59e0b")
    ax_top.bar(x + 1.5 * w, df_sum["zeroshot_mind_to_stroke"],w, label="Cross-Dataset Zero-Shot: mind -> stroke", color="#a78bfa")
    ax_top.axhline(0.50, color="#f87171", ls="--", lw=1.2)
    ax_top.set_xticks(x)
    ax_top.set_xticklabels([m.replace(" -> ", "\n") for m in df_sum["model"]], fontsize=8.5, fontweight="bold")
    ax_top.set_ylim(0.45, 0.88)
    ax_top.set_ylabel("Held-Out ROC-AUC")
    ax_top.set_title("Expanded 15,721-Window Multi-Dataset Benchmark (ALL 15 stroke_bci + 20 mind + Cross-Dataset Zero-Shot)",
                     fontweight="bold", fontsize=11.5, pad=8)
    ax_top.grid(axis="y")
    ax_top.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.5, ncol=2)

    # Bottom 2x4 grid: Held-out 2D Rest vs. MI clusters on Subject14 (stroke_bci, 28 ch) & sub-01 (mind, 49 ch)
    plot_models = [
        ("NIR2Vec-MotorSSL\n(Unsupervised 15k)",    Z_ssl,  lambda: ShrinkageLDASpace()),
        ("NIR2Vec-Supercharged\n(Motor-SSL+SupCon)",Z_sup,  lambda: ShrinkageLDASpace()),
        ("24-ROI CAR+Conn\nShrinkage LDA",          F_conn, lambda: ShrinkageLDASpace()),
        ("24-ROI CAR+Conn\nNCA + Centroid Mahal.",  F_conn, lambda: NCA2DSpace(12)),
    ]
    row_targets = [
        ("stroke_bci Subject14\n(Left MI vs Rest, 28 ch)", (ds == "stroke_bci") & (sub == "Subject14") & np.isin(y_raw, [0, 1]), [1]),
        ("mind sub-01\n(Healthy MI vs Rest, 49 ch)",       (ds == "mind") & (sub == "sub-01") & (y_bin >= 0),                    [1]),
    ]

    for r_i, (r_lbl, mask_s, pos_l) in enumerate(row_targets):
        tr_m = mask_s & is_train
        te_m = mask_s & is_test
        yt_tr = np.isin(y_raw[tr_m], pos_l).astype(int) if r_i == 0 else y_bin[tr_m]
        yt_te = np.isin(y_raw[te_m], pos_l).astype(int) if r_i == 0 else y_bin[te_m]

        for c_i, (m_lbl, Xf, m_fn) in enumerate(plot_models):
            ax = fig.add_subplot(gs[1 + r_i, c_i])
            mdl = m_fn().fit(Xf[tr_m], yt_tr)
            z_tr, _ = mdl.transform(Xf[tr_m])
            z_te, s_te = mdl.transform(Xf[te_m])
            _, z_te_n = norm_and_orient(z_tr, yt_tr, z_te)
            auc = float(roc_auc_score(yt_te, s_te))
            sil = float(silhouette_score(z_te_n, yt_te))

            r_pts = z_te_n[yt_te == 0]
            m_pts = z_te_n[yt_te == 1]
            if len(r_pts) > 120: r_pts = r_pts[::len(r_pts)//120]
            if len(m_pts) > 120: m_pts = m_pts[::len(m_pts)//120]

            draw_ellipse(ax, r_pts, "#60a5fa", n_std=1.5)
            draw_ellipse(ax, m_pts, "#34d399", n_std=1.5)
            ax.scatter(r_pts[:, 0], r_pts[:, 1], c="#60a5fa", edgecolor="#0f172a", lw=0.4, s=24, alpha=0.85,
                       label="Rest" if (r_i == 0 and c_i == 0) else None)
            ax.scatter(m_pts[:, 0], m_pts[:, 1], c="#34d399", edgecolor="#0f172a", lw=0.4, s=24, alpha=0.85,
                       label="Motor Imagery" if (r_i == 0 and c_i == 0) else None)
            ax.axvline(0, color="#64748b", ls=":", lw=0.8, alpha=0.6)
            ax.axhline(0, color="#64748b", ls=":", lw=0.8, alpha=0.6)
            ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
            ax.grid(True, alpha=0.3)
            if r_i == 0:
                ax.set_title(f"{m_lbl}\nHeld-Out AUC={auc:.3f} | Sil={sil:+.2f}", fontsize=9.2, fontweight="bold")
            else:
                ax.set_title(f"Held-Out AUC={auc:.3f} | Sil={sil:+.2f}", fontsize=9.2, fontweight="bold", color="#38bdf8")
            if c_i == 0:
                ax.set_ylabel(f"{r_lbl}\nOrthogonal Axis", fontsize=9, fontweight="bold")
            if r_i == 1:
                ax.set_xlabel("MI vs. Rest Axis (+ = MI)", fontsize=8.5)
            if r_i == 0 and c_i == 0:
                ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=7.5)

    out_fig = os.path.join(FIG_DIR, "08_supercharged_nir2vec_and_multidataset.png")
    plt.savefig(out_fig, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_fig} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
