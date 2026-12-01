"""
Generates the definitive ranked comparison figure (`figures/05_ranked_search_spaces_clusters.png`)
comparing ALL 8 fNIRS MI-vs-Rest search/latent spaces tested in this project, ordered
from Best (#1) to Worst (#8), with:
  - Top panel: Ranked bar chart of Personalized Separation (mind Within-Session & Cross-Run AUC,
    plus stroke_bci Best-Side AUC where evaluated)
  - Bottom 2x4 grid: Real held-out 2D Rest vs. MI cluster visualizations (sub-01, held-out run)
    ordered #1 Best -> #8 Worst so cluster separability can be visually compared side-by-side.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.metrics import roc_auc_score, silhouette_score

from preprocessing import load_mind_shard
from virtual_space_benchmark import (
    extract_dataset_car,
    CanonicalHemodynamicSpace,
    CentroidDistanceSpace,
    ShrinkageLDASpace,
    RBFSVMSpace,
    CNNVirtualSpace,
)
from test_nir2vec_space import fit_nir2vec_ssl
from build_67dataset_pool import CACHE_PATH
from train_universal_67ds_spaces import (
    train_method_a, encode_method_a,
    train_method_b, encode_method_b,
    prepare_universal_inputs,
)

BASE_DIR = os.path.dirname(__file__)
RES_DIR = os.path.join(BASE_DIR, "results")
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
    "grid.alpha": 0.45,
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
    ax.scatter(mean[0], mean[1], c=color, s=90, marker="X", edgecolor="#0f172a", lw=1.1, zorder=6)


def norm_and_orient(z_tr, y_tr, z_te):
    mu = z_tr.mean(axis=0)
    sd = z_tr.std(axis=0) + 1e-6
    ztr = (z_tr - mu) / sd
    zte = (z_te - mu) / sd
    if ztr[y_tr == 1, 0].mean() < ztr[y_tr == 0, 0].mean():
        ztr[:, 0] *= -1
        zte[:, 0] *= -1
    return ztr, zte


def main():
    # Official cohort-level metrics from our saved benchmark CSVs
    # Composite Personalized Rank = mean(mind Within-Session AUC, mind Cross-Run AUC)
    ranking_table = [
        {"rank": 1, "key": "rbf_svm",        "name": "#1 CAR+Conn -> RBF-SVM",                  "ws": 0.631, "cr": 0.629, "cs": 0.528, "sb": None},
        {"rank": 2, "key": "centroid_mahal", "name": "#2 CAR+Conn -> Centroid Ratio (Mahal.)",  "ws": 0.606, "cr": 0.631, "cs": 0.522, "sb": 0.759},
        {"rank": 3, "key": "shrinkage_lda",  "name": "#3 CAR+Conn -> Shrinkage LDA",            "ws": 0.640, "cr": 0.593, "cs": 0.505, "sb": 0.796},
        {"rank": 4, "key": "cnn_2d",         "name": "#4 Spatiotemporal 1D-CNN (2D Space)",     "ws": 0.646, "cr": 0.557, "cs": 0.504, "sb": None},
        {"rank": 5, "key": "roi_grid_67",    "name": "#5 Universal 67-ds 3D ROI-Grid NIR2Vec",  "ws": 0.621, "cr": 0.572, "cs": 0.542, "sb": 0.684},
        {"rank": 6, "key": "nir2vec_mind",   "name": "#6 Single-Dataset NIR2Vec-SSL (16-D)",    "ws": 0.618, "cr": 0.560, "cs": 0.480, "sb": None},
        {"rank": 7, "key": "coord_trans_67", "name": "#7 Universal 67-ds Spatial Transformer",  "ws": 0.531, "cr": 0.550, "cs": 0.596, "sb": 0.621},
        {"rank": 8, "key": "canonical_roi",  "name": "#8 Zero-Calib Canonical ROI (HbO-HbR)",   "ws": 0.503, "cr": 0.501, "cs": 0.502, "sb": None},
    ]
    # Re-sort strictly by composite personalized score (with stroke_bci tie-breaker / display)
    # Wait: let's compute exact mean(ws, cr) and also include stroke_bci in the table!
    for r in ranking_table:
        r["mean_mind"] = round(0.5 * (r["ws"] + r["cr"]), 3)
    ranking_table.sort(key=lambda r: -r["mean_mind"])
    for i, r in enumerate(ranking_table, 1):
        r["rank"] = i
        r["name"] = f"#{i} " + r["name"].split(" ", 1)[1]

    # Build held-out 2D clusters for sub-01 (Train Runs 1-2 -> Held-Out Run 3) across all 8 spaces
    print("Loading `mind` shard 0 and 67-dataset pool to render held-out clusters for sub-01...", flush=True)
    recs, chs, xyz = load_mind_shard(0)
    dm = extract_dataset_car(recs)
    Xo, Xr, F, y = dm["Xo"], dm["Xr"], dm["F"], dm["y"]
    subjs, runs = dm["subjs"], dm["runs"]

    s_mask = subjs == "sub-01"
    s_runs = sorted(np.unique(runs[s_mask]))
    tr = s_mask & (runs != s_runs[-1])
    te = s_mask & (runs == s_runs[-1])

    # Precompute latent spaces for NIR2Vec-mind, 67ds ROI-Grid, and 67ds Coord-Transformer
    X_wave = np.concatenate([Xo, Xr], axis=1)
    Z_n2v, _, _ = fit_nir2vec_ssl(X_wave, steps=250)

    pool = np.load(CACHE_PATH, allow_pickle=False)
    mod_a, _, _ = train_method_a(pool["roi_waves"].astype(np.float32), pool["roi_masks"].astype(np.float32), steps=500)
    mod_b, _, _ = train_method_b(pool["tok_waves"].astype(np.float32), pool["tok_xyzs"].astype(np.float32), pool["pad_masks"], steps=400)
    rw_s, tw_s, tx_s, pm_s = prepare_universal_inputs(Xo[s_mask], Xr[s_mask], xyz)
    Z_a_sub = encode_method_a(mod_a, rw_s)
    Z_b_sub = encode_method_b(mod_b, tw_s, tx_s, pm_s)
    # Local train/test masks inside sub-01
    tr_loc = runs[s_mask] != s_runs[-1]
    te_loc = runs[s_mask] == s_runs[-1]
    y_sub = y[s_mask]

    clusters = {}

    def _fit_eval(key, mdl, F_tr, y_tr, F_te, y_te, Xo_tr=None, Xr_tr=None, Xo_te=None, Xr_te=None):
        mdl.fit(F_tr, y_tr, Xo_tr, Xr_tr)
        z_tr, _ = mdl.transform(F_tr, Xo_tr, Xr_tr)
        z_te, s_te = mdl.transform(F_te, Xo_te, Xr_te)
        _, z_te_n = norm_and_orient(z_tr, y_tr, z_te)
        auc = float(roc_auc_score(y_te, s_te))
        sil = float(silhouette_score(z_te_n, y_te))
        clusters[key] = (z_te_n, y_te, auc, sil)

    _fit_eval("rbf_svm",        RBFSVMSpace(),                          F[tr], y[tr], F[te], y[te])
    _fit_eval("centroid_mahal", CentroidDistanceSpace(16, 0.35),        F[tr], y[tr], F[te], y[te])
    _fit_eval("shrinkage_lda",  ShrinkageLDASpace(),                    F[tr], y[tr], F[te], y[te])
    _fit_eval("cnn_2d",         CNNVirtualSpace(epochs=30),             F[tr], y[tr], F[te], y[te], Xo[tr], Xr[tr], Xo[te], Xr[te])
    _fit_eval("nir2vec_mind",   ShrinkageLDASpace(),                    Z_n2v[tr], y[tr], Z_n2v[te], y[te])
    _fit_eval("roi_grid_67",    ShrinkageLDASpace(),                    Z_a_sub[tr_loc], y_sub[tr_loc], Z_a_sub[te_loc], y_sub[te_loc])
    _fit_eval("coord_trans_67", ShrinkageLDASpace(),                    Z_b_sub[tr_loc], y_sub[tr_loc], Z_b_sub[te_loc], y_sub[te_loc])
    _fit_eval("canonical_roi",  CanonicalHemodynamicSpace(Xo.shape[1]), F[tr], y[tr], F[te], y[te])

    # Render combined publication figure
    fig = plt.figure(figsize=(16.5, 11.8), dpi=160)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 1.0, 1.0], hspace=0.42, wspace=0.28)

    # Top row spans all 4 columns: Ranked horizontal bar chart
    ax_bar = fig.add_subplot(gs[0, :])
    y_pos = np.arange(len(ranking_table))[::-1]
    h = 0.26
    ax_bar.barh(y_pos + h, [r["ws"] for r in ranking_table], h, label="mind (49 ch) Within-Session AUC", color="#38bdf8")
    ax_bar.barh(y_pos,     [r["cr"] for r in ranking_table], h, label="mind (49 ch) Cross-Run AUC", color="#34d399")
    ax_bar.barh(y_pos - h, [r["cs"] for r in ranking_table], h, label="mind (49 ch) Cross-Subject Zero-Shot AUC", color="#94a3b8", alpha=0.85)

    # Overlay stroke_bci Best-Side AUC as amber diamonds where tested
    sb_x, sb_y = [], []
    for yp, r in zip(y_pos, ranking_table):
        if r["sb"] is not None:
            sb_x.append(r["sb"]); sb_y.append(yp)
    ax_bar.scatter(sb_x, sb_y, color="#f59e0b", marker="D", s=75, zorder=6, edgecolor="#0f172a", lw=1.0,
                   label="stroke_bci (28 ch) Best-Side Unilateral AUC")

    ax_bar.axvline(0.50, color="#f87171", ls="--", lw=1.3, label="Chance (0.50)")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([r["name"] for r in ranking_table], fontsize=9.5, fontweight="bold")
    ax_bar.set_xlim(0.42, 0.85)
    ax_bar.set_xlabel("Held-Out ROC-AUC (Higher = Better Rest vs. MI Separation)")
    ax_bar.set_title("Definitive Ranking of All 8 Tested fNIRS Search / Latent Spaces (Best → Worst Personalized Separation)",
                     fontweight="bold", fontsize=11.5, pad=8)
    ax_bar.grid(axis="x")
    ax_bar.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.5, ncol=2)

    # Bottom 2x4 grid: Held-out 2D clusters for sub-01 ordered #1 -> #8
    for idx, r in enumerate(ranking_table):
        row = 1 + (idx // 4)
        col = idx % 4
        ax = fig.add_subplot(gs[row, col])
        z_te_n, y_te, auc, sil = clusters[r["key"]]
        r_pts = z_te_n[y_te == 0]
        m_pts = z_te_n[y_te == 1]

        draw_ellipse(ax, r_pts, "#60a5fa", n_std=1.5)
        draw_ellipse(ax, m_pts, "#34d399", n_std=1.5)
        ax.scatter(r_pts[:, 0], r_pts[:, 1], c="#60a5fa", edgecolor="#0f172a", lw=0.5, s=30, alpha=0.9,
                   label="Rest" if idx == 0 else None)
        ax.scatter(m_pts[:, 0], m_pts[:, 1], c="#34d399", edgecolor="#0f172a", lw=0.5, s=30, alpha=0.9,
                   label="Motor Imagery" if idx == 0 else None)

        ax.axvline(0, color="#64748b", ls=":", lw=0.9, alpha=0.6)
        ax.axhline(0, color="#64748b", ls=":", lw=0.9, alpha=0.6)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.grid(True, alpha=0.3)
        short_title = r["name"].replace("CAR+Conn -> ", "").replace("Universal 67-ds ", "67-ds ")
        ax.set_title(f"{short_title}\nsub-01 Held-Out AUC={auc:.3f} | Sil={sil:+.2f}",
                     fontsize=9, fontweight="bold")
        if row == 2:
            ax.set_xlabel("MI vs. Rest Axis (+ = MI)", fontsize=8)
        if col == 0:
            ax.set_ylabel("Orthogonal Axis", fontsize=8)
        if idx == 0:
            ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=7.5)

    out = os.path.join(FIG_DIR, "05_ranked_search_spaces_clusters.png")
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print("Saved ranked comparison figure:", out)


if __name__ == "__main__":
    main()
