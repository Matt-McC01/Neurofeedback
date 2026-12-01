"""
Generates `figures/07_top5_best_vs_worst_participants.png`:
A 4x5 visual grid comparing held-out 2D Rest (blue) vs. MI (emerald) clusters
for our Top 5 Search Spaces on:
  Row 1: BEST Healthy Participant (`mind` sub-01, 49 ch)
  Row 2: WORST Healthy Participant (`mind` sub-04, 49 ch)
  Row 3: BEST Bilateral Participant (`stroke_bci` Subject14, Left MI vs. Rest, 28 ch)
  Row 4: WORST Bilateral Participant (`stroke_bci` Subject15, Left MI vs. Rest, 28 ch)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from huggingface_hub import hf_hub_download

from build_67dataset_pool import CACHE_PATH
from preprocessing import load_mind_shard
from virtual_space_benchmark import (
    extract_dataset_car,
    compute_window_features,
    ShrinkageLDASpace,
    CentroidDistanceSpace,
)
from test_left_right_mi import load_stroke_bci_shard
from train_universal_67ds_spaces import train_method_a, encode_method_a, prepare_universal_inputs
from benchmark_nextgen_spaces import extract_hrf_glm_features

BASE_DIR = os.path.dirname(__file__)
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#334155",
    "grid.alpha": 0.4,
})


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
    mu = z_tr.mean(axis=0)
    sd = z_tr.std(axis=0) + 1e-6
    ztr = (z_tr - mu) / sd
    zte = (z_te - mu) / sd
    if ztr[y_tr == 1, 0].mean() < ztr[y_tr == 0, 0].mean():
        ztr[:, 0] *= -1
        zte[:, 0] *= -1
    return ztr, zte


class NCA2DSpace:
    def __init__(self, n_components=12):
        self.n_components = n_components

    def fit(self, F_tr, y_tr):
        self.scaler = StandardScaler().fit(F_tr)
        Z = self.scaler.transform(F_tr)
        n_pca = min(32, Z.shape[0] - 2, Z.shape[1])
        self.pca = PCA(n_components=n_pca, random_state=42).fit(Z)
        P = self.pca.transform(Z)
        n_c = min(self.n_components, n_pca)
        self.nca = NeighborhoodComponentsAnalysis(n_components=n_c, max_iter=80, random_state=42)
        Q = self.nca.fit_transform(P, y_tr)
        self.cen = CentroidDistanceSpace(n_components=n_c, reg=0.25).fit(Q, y_tr)
        return self

    def transform(self, F):
        Q = self.nca.transform(self.pca.transform(self.scaler.transform(F)))
        return self.cen.transform(Q)


def main():
    # 1. Train Motor+Rest-Only 3D ROI-Grid NIR2Vec (24 datasets)
    p_meta = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="meta/datasets.parquet", repo_type="dataset")
    df_meta = pd.read_parquet(p_meta)
    mr_ds = set(df_meta[df_meta["category"].isin(["Motor", "Resting state"])]["name"].tolist())
    pool = np.load(CACHE_PATH, allow_pickle=False)
    mr_mask = np.isin(pool["ds_names"], list(mr_ds))
    mod_mr, _, _ = train_method_a(
        pool["roi_waves"][mr_mask].astype(np.float32),
        pool["roi_masks"][mr_mask].astype(np.float32),
        steps=600,
    )

    # 2. Load `mind` (sub-01 best, sub-04 worst)
    recs_m, _, xyz_m = load_mind_shard(0)
    dm = extract_dataset_car(recs_m)

    # 3. Load `stroke_bci` (Subject14 best, Subject15 worst — Left MI vs Rest)
    p_sb = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/stroke_bci/0000.parquet", repo_type="dataset")
    row0_sb = pq.ParquetFile(p_sb).read_row_group(0, columns=["ch_names", "channel_xyz"]).slice(0, 1).to_pydict()
    recs_s, chs_s = load_stroke_bci_shard(0)
    ch_map = {n: c for n, c in zip(row0_sb["ch_names"][0], row0_sb["channel_xyz"][0])}
    xyz_s = np.array([ch_map[c] for c in chs_s], dtype=np.float32)

    def get_mind_split(subj):
        sm = dm["subjs"] == subj
        s_runs = sorted(np.unique(dm["runs"][sm]))
        tr = sm & (dm["runs"] != s_runs[-1])
        te = sm & (dm["runs"] == s_runs[-1])
        Xo_tr, Xr_tr, F_tr, y_tr = dm["Xo"][tr], dm["Xr"][tr], dm["F"][tr], dm["y"][tr]
        Xo_te, Xr_te, F_te, y_te = dm["Xo"][te], dm["Xr"][te], dm["F"][te], dm["y"][te]
        glm_tr = extract_hrf_glm_features(Xo_tr, Xr_tr, sf=7.5)
        glm_te = extract_hrf_glm_features(Xo_te, Xr_te, sf=7.5)
        rw_tr, _, _, _ = prepare_universal_inputs(Xo_tr, Xr_tr, xyz_m)
        rw_te, _, _, _ = prepare_universal_inputs(Xo_te, Xr_te, xyz_m)
        zmr_tr, zmr_te = encode_method_a(mod_mr, rw_tr), encode_method_a(mod_mr, rw_te)
        return F_tr, F_te, glm_tr, glm_te, zmr_tr, zmr_te, y_tr, y_te

    def get_stroke_split(subj):
        Xo_l, Xr_l, y_l, run_l = [], [], [], []
        lmap = {"Rest": 0, "Left imaging": 1}
        for rec in recs_s:
            if rec["subject_id"] != subj:
                continue
            sf, ns = rec["sfreq"], rec["hbo"].shape[-1]
            for e in rec["events"]:
                if e["name"] not in lmap:
                    continue
                on = float(e["onset"])
                s0, s1 = int(round((on + 2.0) * sf)), int(round((on + 10.0) * sf))
                b0, b1 = int(round((on - 2.0) * sf)), int(round(on * sf))
                if b0 < 0 or s1 > ns:
                    continue
                Xo_l.append(rec["hbo"][:, s0:s1] - rec["hbo"][:, b0:b1].mean(-1, keepdims=True))
                Xr_l.append(rec["hbr"][:, s0:s1] - rec["hbr"][:, b0:b1].mean(-1, keepdims=True))
                y_l.append(lmap[e["name"]])
                run_l.append(rec["recording_id"])
        Xo_a, Xr_a, y_a, run_a = np.stack(Xo_l), np.stack(Xr_l), np.array(y_l), np.array(run_l)
        s_runs = sorted(np.unique(run_a))
        cut = max(1, int(round(0.7 * len(s_runs))))
        tr = np.isin(run_a, s_runs[:cut])
        te = np.isin(run_a, s_runs[cut:])
        # Subsample evenly if huge so scatter plots are clean & readable
        tr_idx = np.where(tr)[0][::2]
        te_idx = np.where(te)[0][::2]
        Xo_tr, Xr_tr, y_tr = Xo_a[tr_idx], Xr_a[tr_idx], y_a[tr_idx]
        Xo_te, Xr_te, y_te = Xo_a[te_idx], Xr_a[te_idx], y_a[te_idx]
        F_tr = np.stack([compute_window_features(Xo_tr[i], Xr_tr[i]) for i in range(len(Xo_tr))])
        F_te = np.stack([compute_window_features(Xo_te[i], Xr_te[i]) for i in range(len(Xo_te))])
        glm_tr = extract_hrf_glm_features(Xo_tr, Xr_tr, sf=7.5)
        glm_te = extract_hrf_glm_features(Xo_te, Xr_te, sf=7.5)
        rw_tr, _, _, _ = prepare_universal_inputs(Xo_tr, Xr_tr, xyz_s)
        rw_te, _, _, _ = prepare_universal_inputs(Xo_te, Xr_te, xyz_s)
        zmr_tr, zmr_te = encode_method_a(mod_mr, rw_tr), encode_method_a(mod_mr, rw_te)
        return F_tr, F_te, glm_tr, glm_te, zmr_tr, zmr_te, y_tr, y_te

    row_specs = [
        ("BEST Healthy\n(mind sub-01, 49 ch)",       get_mind_split("sub-01")),
        ("WORST Healthy\n(mind sub-04, 49 ch)",      get_mind_split("sub-04")),
        ("BEST Bilateral\n(stroke Subject14, 28 ch)",get_stroke_split("Subject14")),
        ("WORST Bilateral\n(stroke Subject15, 28 ch)",get_stroke_split("Subject15")),
    ]

    col_titles = [
        "#1 CAR+Conn\nShrinkage LDA",
        "#2 Supervised Metric\n(NCA + Mahal.)",
        "#3 Canonical HRF-GLM\nBeta Space + LDA",
        "#4 Motor+Rest-Only\n3D ROI-Grid NIR2Vec",
        "#5 CAR+Conn\nCentroid Mahal. Ratio",
    ]

    fig, axes = plt.subplots(4, 5, figsize=(18.5, 13.5), dpi=160)

    for r_idx, (r_lbl, pack) in enumerate(row_specs):
        F_tr, F_te, glm_tr, glm_te, zmr_tr, zmr_te, y_tr, y_te = pack
        methods = [
            (ShrinkageLDASpace(),            F_tr,   F_te),
            (NCA2DSpace(12),                 F_tr,   F_te),
            (ShrinkageLDASpace(),            glm_tr, glm_te),
            (ShrinkageLDASpace(),            zmr_tr, zmr_te),
            (CentroidDistanceSpace(16, 0.35),F_tr,   F_te),
        ]
        for c_idx, (mdl, Xtr, Xte) in enumerate(methods):
            ax = axes[r_idx, c_idx]
            mdl.fit(Xtr, y_tr)
            z_tr, _ = mdl.transform(Xtr)
            z_te, s_te = mdl.transform(Xte)
            _, z_te_n = norm_and_orient(z_tr, y_tr, z_te)
            auc = float(roc_auc_score(y_te, s_te))
            sil = float(silhouette_score(z_te_n, y_te))

            r_pts = z_te_n[y_te == 0]
            m_pts = z_te_n[y_te == 1]
            # Limit scatter points to 120/class for crisp visual readability
            if len(r_pts) > 120: r_pts = r_pts[::len(r_pts)//120]
            if len(m_pts) > 120: m_pts = m_pts[::len(m_pts)//120]

            draw_ellipse(ax, r_pts, "#60a5fa", n_std=1.5)
            draw_ellipse(ax, m_pts, "#34d399", n_std=1.5)
            ax.scatter(r_pts[:, 0], r_pts[:, 1], c="#60a5fa", edgecolor="#0f172a", lw=0.4, s=22, alpha=0.85,
                       label="Rest" if (r_idx == 0 and c_idx == 0) else None)
            ax.scatter(m_pts[:, 0], m_pts[:, 1], c="#34d399", edgecolor="#0f172a", lw=0.4, s=22, alpha=0.85,
                       label="Motor Imagery" if (r_idx == 0 and c_idx == 0) else None)

            ax.axvline(0, color="#64748b", ls=":", lw=0.8, alpha=0.6)
            ax.axhline(0, color="#64748b", ls=":", lw=0.8, alpha=0.6)
            ax.set_xlim(-3.2, 3.2)
            ax.set_ylim(-3.2, 3.2)
            ax.grid(True, alpha=0.3)

            auc_col = "#34d399" if auc >= 0.78 else ("#f59e0b" if auc >= 0.60 else "#f87171")
            if r_idx == 0:
                ax.set_title(f"{col_titles[c_idx]}\nAUC={auc:.3f} | Sil={sil:+.2f}",
                             fontsize=9.2, fontweight="bold", color="#e2e8f0")
            else:
                ax.set_title(f"AUC={auc:.3f} | Sil={sil:+.2f}",
                             fontsize=9.2, fontweight="bold", color=auc_col)
            if c_idx == 0:
                ax.set_ylabel(f"{r_lbl}\nOrthogonal Axis", fontsize=9.2, fontweight="bold")
            if r_idx == 3:
                ax.set_xlabel("MI vs. Rest Axis (+ = MI)", fontsize=8.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.965), fontsize=10.5)
    fig.suptitle("Held-Out MI vs. Rest Clusters: Top 5 Search Spaces — Best vs. Worst Participants",
                 fontsize=14, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIG_DIR, "07_top5_best_vs_worst_participants.png")
    plt.savefig(out, dpi=160)
    plt.close()
    print("Saved:", out)


if __name__ == "__main__":
    main()
