"""
Generate publication-quality diagnostic figures for the Rest vs. MI Virtual Space
and Continuous Crosshair Neurofeedback Benchmark (`sposso22/fnirs-datasets` -> `mind`).
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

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
    "grid.alpha": 0.5,
    "font.size": 10,
})

METHOD_LABELS = {
    "1_Canonical_ROI": "1. Canonical ROI\n(Zero-Calib)",
    "2_Centroid_Mahalanobis": "2. Centroid Ratio\n(Mahalanobis)",
    "3_Shrinkage_LDA": "3. Shrinkage LDA\n(Linear)",
    "4a_RBF_SVM": "4a. RBF-SVM\n(Kernel)",
    "4b_1DCNN_2DSpace": "4b. 1D-CNN\n(2D Bottleneck)",
}
METHOD_ORDER = list(METHOD_LABELS.keys())
COLORS = {
    "Within-Session": "#38bdf8",
    "Cross-Run": "#34d399",
    "Cross-Subject": "#94a3b8",
    "rest": "#60a5fa",
    "mi": "#34d399",
    "accent": "#f59e0b",
}


def draw_cov_ellipse(ax, pts, color, n_std=1.5, label=None):
    if len(pts) < 3:
        return
    mean = np.mean(pts, axis=0)
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = np.maximum(vals[order], 1e-6), vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(vals)
    ell = Ellipse(xy=mean, width=w, height=h, angle=theta, edgecolor=color, facecolor=color, alpha=0.14, lw=1.8)
    ax.add_patch(ell)
    ax.scatter(mean[0], mean[1], c=color, s=110, marker="X", edgecolor="#0f172a", lw=1.2, zorder=6, label=label)


def fig1_method_comparison():
    df = pd.read_csv(os.path.join(RES_DIR, "per_subject_results.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=160)

    protocols = ["Within-Session", "Cross-Run", "Cross-Subject"]
    x = np.arange(len(METHOD_ORDER))
    width = 0.25

    for ax, metric, title, ref_line in [
        (axes[0], "roc_auc", "MI vs. Rest Separation (ROC-AUC)", 0.5),
        (axes[1], "cohens_d", "Continuous Score Effect Size (Cohen's d)", 0.0),
    ]:
        for i, prot in enumerate(protocols):
            sub = df[df["protocol"] == prot]
            means = [sub[sub["method"] == m][metric].mean() for m in METHOD_ORDER]
            sems = [sub[sub["method"] == m][metric].std() / np.sqrt(10) for m in METHOD_ORDER]
            ax.bar(x + (i - 1) * width, means, width, yerr=sems, capsize=3,
                   label=prot, color=COLORS[prot], alpha=0.9, edgecolor="#0f172a")
        ax.axhline(ref_line, color="#f87171", ls="--", lw=1.2, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], fontsize=8.5)
        ax.set_title(title, fontweight="bold", pad=10)
        ax.grid(axis="y")
        ax.legend(frameon=False, fontsize=8.5)

    # Panel 3: Per-subject responder spectrum (Within-Session across top 3 calibrated methods)
    ax = axes[2]
    ws = df[df["protocol"] == "Within-Session"]
    subjs = sorted(ws["subject"].unique())
    top_methods = [("2_Centroid_Mahalanobis", "#f59e0b", "Centroid Ratio"),
                   ("3_Shrinkage_LDA", "#38bdf8", "Shrinkage LDA"),
                   ("4b_1DCNN_2DSpace", "#34d399", "1D-CNN 2D")]
    # Sort subjects by mean AUC across calibrated methods
    order_s = (
        ws[ws["method"].isin([m[0] for m in top_methods])]
        .groupby("subject")["roc_auc"].mean().sort_values(ascending=False).index.tolist()
    )
    xs = np.arange(len(order_s))
    for m_key, col, lbl in top_methods:
        vals = [ws[(ws["method"] == m_key) & (ws["subject"] == s)]["roc_auc"].values[0] for s in order_s]
        ax.plot(xs, vals, marker="o", lw=1.8, ms=5.5, color=col, label=lbl, alpha=0.9)
    ax.axhline(0.5, color="#f87171", ls="--", lw=1.2, alpha=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(order_s, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Within-Session ROC-AUC")
    ax.set_title("Responder Spectrum (Distinct -> Overlapping)", fontweight="bold", pad=10)
    ax.set_ylim(0.35, 0.95)
    ax.grid(True)
    ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle("fNIRS Rest vs. Motor Imagery Virtual Space Benchmark — Healthy Cohort (mind, N=10)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIG_DIR, "01_method_comparison.png")
    plt.savefig(out, dpi=160)
    plt.close()
    print("Saved", out)


def fig2_virtual_space_clusters():
    with open(os.path.join(RES_DIR, "explorer_trajectories.json"), "r", encoding="utf-8") as f:
        trajs = json.load(f)

    subjs = ["sub-01", "sub-06", "sub-09", "sub-04"]
    m_keys = ["2_Centroid_Mahalanobis", "3_Shrinkage_LDA", "4b_1DCNN_2DSpace"]
    m_titles = ["Centroid Distance Ratio (Mahalanobis)", "Shrinkage LDA Virtual Space", "1D-CNN 2D Bottleneck Space"]

    fig, axes = plt.subplots(len(m_keys), len(subjs), figsize=(15.5, 10.5), dpi=160)
    for r, (mk, mt) in enumerate(zip(m_keys, m_titles)):
        for c, s in enumerate(subjs):
            ax = axes[r, c]
            md = trajs[s]["methods"][mk]
            cal_r = np.array(md["calib_rest_xy"])
            cal_m = np.array(md["calib_mi_xy"])
            te_r = np.array(md["test_rest_xy"])
            te_m = np.array(md["test_mi_xy"])

            # Background calibration clouds (faint)
            ax.scatter(cal_r[:, 0], cal_r[:, 1], c=COLORS["rest"], alpha=0.18, s=16)
            ax.scatter(cal_m[:, 0], cal_m[:, 1], c=COLORS["mi"], alpha=0.18, s=16)
            draw_cov_ellipse(ax, cal_r, COLORS["rest"], n_std=1.5, label="Rest centroid" if (r == 0 and c == 0) else None)
            draw_cov_ellipse(ax, cal_m, COLORS["mi"], n_std=1.5, label="MI target" if (r == 0 and c == 0) else None)

            # Held-out test points (crisp)
            if len(te_r):
                ax.scatter(te_r[:, 0], te_r[:, 1], c=COLORS["rest"], edgecolor="#0f172a", lw=0.6, s=36, alpha=0.95,
                           label="Held-out Rest" if (r == 0 and c == 0) else None)
            if len(te_m):
                ax.scatter(te_m[:, 0], te_m[:, 1], c=COLORS["mi"], edgecolor="#0f172a", lw=0.6, s=36, alpha=0.95,
                           label="Held-out MI" if (r == 0 and c == 0) else None)

            ax.axvline(0, color="#64748b", ls=":", lw=0.9, alpha=0.6)
            ax.axhline(0, color="#64748b", ls=":", lw=0.9, alpha=0.6)
            ax.set_xlim(-3.2, 3.2)
            ax.set_ylim(-3.2, 3.2)
            ax.grid(True, alpha=0.3)
            auc = md["heldout_auc"]
            tag = "Distinct" if auc >= 0.78 else ("Overlapping" if auc >= 0.62 else "Low-Sep")
            if r == 0:
                ax.set_title(f"{s} ({tag})\nHeld-out AUC = {auc:.3f}", fontweight="bold", fontsize=10)
            else:
                ax.set_title(f"Held-out AUC = {auc:.3f}", fontsize=9.5, color="#cbd5e1")
            if c == 0:
                ax.set_ylabel(f"{mt}\nOrthogonal Axis", fontsize=9, fontweight="bold")
            if r == len(m_keys) - 1:
                ax.set_xlabel("MI vs. Rest Axis (+ = MI Target)", fontsize=8.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.96), fontsize=9.5)
    fig.suptitle("2D Rest vs. Motor Imagery Virtual Cluster Spaces (Calibration Ellipses + Held-Out Trials)",
                 fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "02_virtual_space_clusters.png")
    plt.savefig(out, dpi=160)
    plt.close()
    print("Saved", out)


def fig3_crosshair_drift():
    with open(os.path.join(RES_DIR, "explorer_trajectories.json"), "r", encoding="utf-8") as f:
        trajs = json.load(f)

    fig, axes = plt.subplots(2, 1, figsize=(14.5, 7.2), dpi=160, sharex=True)
    for ax, s, label in [
        (axes[0], "sub-01", "sub-01 — Distinct Clusters (Held-out LDA AUC = 0.939)"),
        (axes[1], "sub-06", "sub-06 — Partially Overlapping Clusters (Held-out LDA AUC = 0.777)"),
    ]:
        td = trajs[s]
        t = np.array(td["t_sec"])
        phase = np.array(td["phase"])
        sc_lda = np.array(td["methods"]["3_Shrinkage_LDA"]["traj_score"])
        sc_cen = np.array(td["methods"]["2_Centroid_Mahalanobis"]["traj_score"])

        # Simulate continuous crosshair distance-to-target r(t) in [0, 1]:
        # dr/dt = -alpha * s(t)  (closer to MI -> s>0 -> r drifts toward 0 = bullseye;
        #                         closer to Rest -> s<0 -> r drifts toward 1 = outer edge)
        r_dist = np.zeros_like(sc_lda)
        r_cur = 0.5
        for i, val in enumerate(sc_lda):
            # Continuous graded drift with soft centering & bounds [0.05, 0.98]
            r_cur = np.clip(r_cur - 0.14 * val, 0.05, 0.98)
            r_dist[i] = r_cur

        # Shade ground-truth Rest (blue) and MI (green)
        for i in range(len(t) - 1):
            if phase[i] == 0:
                ax.axvspan(t[i], t[i + 1], color=COLORS["rest"], alpha=0.14)
            elif phase[i] == 1:
                ax.axvspan(t[i], t[i + 1], color=COLORS["mi"], alpha=0.16)

        ax.plot(t, sc_lda, color="#38bdf8", lw=1.4, alpha=0.75, label="LDA Similarity Score s(t) [-1=Rest, +1=MI]")
        ax.plot(t, sc_cen, color="#f59e0b", lw=1.2, alpha=0.65, ls="--", label="Centroid Distance Ratio s(t)")
        # Plot proximity to target (1 - r_dist) mapped to [-1, +1] so upward = closer to bullseye!
        prox = 1.0 - 2.0 * r_dist  # +1 = on target, -1 = far from target
        ax.plot(t, prox, color="#34d399", lw=2.6, label="Crosshair Target Proximity (Up = Drifts to Bullseye)")
        ax.axhline(0, color="#94a3b8", ls=":", lw=1.0)
        ax.set_ylim(-1.12, 1.12)
        ax.set_ylabel("Score / Proximity")
        ax.set_title(label, fontweight="bold", loc="left")
        ax.grid(True, alpha=0.35)
        ax.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.5)

    axes[-1].set_xlabel("Held-Out Real-Time Session Elapsed Time (s) — Shaded Blue = Rest Block, Shaded Green = Motor Imagery Trials")
    fig.suptitle("Continuous Graded Crosshair Drift Driven by Real Held-Out fNIRS Signals (mind)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "03_crosshair_drift_trajectories.png")
    plt.savefig(out, dpi=160)
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    fig1_method_comparison()
    fig2_virtual_space_clusters()
    fig3_crosshair_drift()
