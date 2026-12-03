"""
Pure Geometric Cluster Separation Analysis (ZERO ML Classifiers, ZERO AUC).

Measures how naturally Rest and Motor Imagery (MI) separate in raw geometric space
using strictly unsupervised / geometric cluster metrics:
  1. Overlap % (exact shared histogram/KDE area along the Rest-to-MI centroid axis; LOWER = BETTER)
  2. Silhouette Score in the native space (HIGHER = BETTER, [-1, +1])
  3. Centroid Separation (Fisher distance = ||mu_MI - mu_Rest|| / avg_spread; HIGHER = BETTER)
  4. 5-NN Geometric Purity (% of 5 nearest Euclidean neighbors sharing the same state; HIGHER = BETTER)
  5. Davies-Bouldin Index (within-cluster scatter / between-cluster distance; LOWER = BETTER)

Compares 8 pure representations (NO supervised classifier involved):
  1. Raw HbO/HbR Mean (No CAR)
  2. CAR-Cleaned HbO/HbR Mean (0.01-0.12 Hz + CAR + local baseline)
  3. CAR + Hemodynamic Stats (mean, slope, peak, std, HbO-HbR)
  4. CAR + Functional Connectivity (channel correlations)
  5. Canonical HRF-GLM Betas (beta_HbO, beta_HbR, t-stats)
  6. Cap-Agnostic 24-ROI 3D Grid (HbO/HbR ROI means)
  7. Motor-Cortex Only ROIs (8 bilateral M1/PMC/SMA ROIs — HbO/HbR mean & slope)
  8. Unsupervised NIR2Vec-MotorSSL (32-D latent space, zero labels)

Evaluated per participant on `stroke_bci` (15 patients, Left MI vs Rest) and
`finemi` (18 healthy participants, Fine Hand MI vs Rest).
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.signal import butter, sosfiltfilt, resample
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from huggingface_hub import hf_hub_download

from build_motor_mi_superpool import SUPERPOOL_PATH, clean_car
from build_67dataset_pool import project_to_roi_grid, TARGET_T
from train_supercharged_nir2vec import train_nir2vec, encode_all
from benchmark_nextgen_spaces import extract_hrf_glm_features

BASE_DIR = os.path.dirname(__file__)
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Motor-cortex ROI indices inside our 24-ROI grid:
# Left: 2=L-SMA, 3=L-PMC, 4=L-M1_med, 5=L-M1_hand, 6=L-S1
# Right: 14=R-SMA, 15=R-PMC, 16=R-M1_med, 17=R-M1_hand, 18=R-S1
MOTOR_ROI_IDX = [2, 3, 4, 5, 6, 14, 15, 16, 17, 18]


def distribution_overlap_pct(X: np.ndarray, y: np.ndarray, n_bins: int = 40) -> float:
    """
    Project points onto the simple geometric line connecting the Rest centroid and MI centroid
    (no ML, just the vector mu_MI - mu_Rest), then compute the exact % overlapping area
    between the Rest and MI probability densities (0% = zero overlap, 100% = identical).
    """
    x0, x1 = X[y == 0], X[y == 1]
    mu0, mu1 = x0.mean(axis=0), x1.mean(axis=0)
    axis = mu1 - mu0
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        return 100.0
    u = axis / norm
    p0 = x0 @ u
    p1 = x1 @ u
    lo = min(np.percentile(p0, 1), np.percentile(p1, 1))
    hi = max(np.percentile(p0, 99), np.percentile(p1, 99))
    if hi <= lo + 1e-8:
        return 100.0
    bins = np.linspace(lo, hi, n_bins + 1)
    h0, _ = np.histogram(p0, bins=bins, density=False)
    h1, _ = np.histogram(p1, bins=bins, density=False)
    h0 = h0 / (h0.sum() + 1e-8)
    h1 = h1 / (h1.sum() + 1e-8)
    return float(100.0 * np.sum(np.minimum(h0, h1)))


def centroid_separation(X: np.ndarray, y: np.ndarray) -> float:
    """Euclidean distance between Rest and MI centroids divided by average cluster radius."""
    x0, x1 = X[y == 0], X[y == 1]
    mu0, mu1 = x0.mean(axis=0), x1.mean(axis=0)
    dist = np.linalg.norm(mu1 - mu0)
    r0 = np.sqrt(np.mean(np.sum((x0 - mu0) ** 2, axis=1)) + 1e-8)
    r1 = np.sqrt(np.mean(np.sum((x1 - mu1) ** 2, axis=1)) + 1e-8)
    return float(dist / (0.5 * (r0 + r1)))


def knn_purity(X: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    """Unsupervised geometric neighborhood purity: % of k nearest Euclidean neighbors with same label."""
    k_eff = min(k + 1, len(X))
    nn = NearestNeighbors(n_neighbors=k_eff).fit(X)
    idx = nn.kneighbors(X, return_distance=False)[:, 1:]  # exclude self
    same = (y[idx] == y[:, None]).mean()
    return float(100.0 * same)


def measure_pure_geometry(X: np.ndarray, y: np.ndarray) -> dict:
    Xs = StandardScaler().fit_transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
    return {
        "overlap_pct": distribution_overlap_pct(Xs, y),
        "silhouette": float(silhouette_score(Xs, y)),
        "centroid_sep": centroid_separation(Xs, y),
        "knn5_purity_pct": knn_purity(Xs, y, k=5),
        "davies_bouldin": float(davies_bouldin_score(Xs, y)),
    }


def extract_all_representations(Xo: np.ndarray, Xr: np.ndarray, sf: float = 7.5, Z_nir2vec=None):
    """Build pure geometric feature spaces from (N, C, T) CAR-cleaned windows."""
    N, C, T = Xo.shape
    t_ax = np.linspace(-1.0, 1.0, T, dtype=np.float32)
    t_ax /= (np.sum(t_ax ** 2) + 1e-8)

    # 1. Simple HbO/HbR Mean
    f_mean = np.concatenate([Xo.mean(-1), Xr.mean(-1)], axis=-1)

    # 2. HbO - HbR Neural Coupling (Mean + Slope)
    diff = Xo - Xr
    f_coupling = np.concatenate([diff.mean(-1), np.tensordot(diff, t_ax, axes=([-1], [0]))], axis=-1)

    # 3. Hemodynamic Stats (mean, slope, peak, std)
    f_hemo = np.concatenate([
        Xo.mean(-1), np.tensordot(Xo, t_ax, axes=([-1], [0])), np.percentile(Xo, 90, -1), Xo.std(-1),
        Xr.mean(-1), np.tensordot(Xr, t_ax, axes=([-1], [0])), np.percentile(Xr, 10, -1), diff.mean(-1),
    ], axis=-1)

    # 4. Functional Connectivity (upper-tri HbO correlation)
    iu = np.triu_indices(C, k=1)
    f_conn = np.stack([np.nan_to_num(np.corrcoef(Xo[i]))[iu] for i in range(N)], axis=0).astype(np.float32)

    # 5. Canonical HRF-GLM Betas
    f_glm = extract_hrf_glm_features(Xo, Xr, sf=sf)

    # 6. Unsupervised PCA-5 of Hemodynamic Stats (denoised low-D geometric space)
    f_pca5 = PCA(n_components=min(5, f_hemo.shape[1], N - 1), random_state=42).fit_transform(
        StandardScaler().fit_transform(f_hemo)
    )

    reps = {
        "1. CAR HbO/HbR Means": f_mean,
        "2. CAR (HbO - HbR) Coupling": f_coupling,
        "3. CAR Hemodynamic Stats": f_hemo,
        "4. CAR Functional Connectivity": f_conn,
        "5. Canonical HRF-GLM Betas": f_glm,
        "6. Unsupervised PCA-5 (Hemo)": f_pca5,
    }

    if C == 24:
        # Motor-cortex 10 ROIs only (L/R SMA, PMC, M1, S1)
        mo, mr = Xo[:, MOTOR_ROI_IDX, :], Xr[:, MOTOR_ROI_IDX, :]
        md = mo - mr
        reps["7. Motor-Cortex 10-ROI Only"] = np.concatenate([
            mo.mean(-1), np.tensordot(mo, t_ax, axes=([-1], [0])),
            mr.mean(-1), md.mean(-1),
        ], axis=-1)

    if Z_nir2vec is not None:
        reps["8. Unsupervised NIR2Vec-15k (32-D)"] = Z_nir2vec

    return reps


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


def main():
    t0 = time.time()
    print("Loading 15,721-window Motor-MI Superpool (24-ROI grid)...", flush=True)
    sp = np.load(SUPERPOOL_PATH, allow_pickle=False)
    rw = sp["roi_waves"].astype(np.float32)
    rm = sp["roi_masks"].astype(np.float32)
    y_raw = sp["y"].astype(np.int64)
    ds = sp["dataset"]
    sub = sp["subject"]

    # Train purely UNSUPERVISED NIR2Vec-MotorSSL (zero labels!)
    print("Training purely unsupervised NIR2Vec-MotorSSL (zero labels)...", flush=True)
    y_dummy = np.full(len(y_raw), -1, dtype=np.int64)
    mod_ssl = train_nir2vec(rw, rm, y_dummy, np.ones(len(y_raw), dtype=bool), use_supcon=False, steps=500)
    Z_ssl = encode_all(mod_ssl, rw)

    # Also load `finemi` (18 healthy, 24 native ch -> 24-ROI grid) for healthy UE-MI pure geometry!
    print("Loading `finemi` (18 healthy participants, Fine Hand MI)...", flush=True)
    p_fm = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/finemi/0000.parquet", repo_type="dataset")
    pf_fm = pq.ParquetFile(p_fm)
    meta_fm = pf_fm.read(columns=["subject_id"]).to_pandas()
    fm_rw, fm_y, fm_sub = [], [], []
    # Take up to 3 runs per healthy participant (fast & balanced across all 18 healthy participants)
    seen_cnt = {}
    for rg, row_m in meta_fm.iterrows():
        s = row_m["subject_id"]
        if seen_cnt.get(s, 0) >= 3:
            continue
        seen_cnt[s] = seen_cnt.get(s, 0) + 1
        row = pf_fm.read_row_group(rg, columns=["sfreq", "hbo", "hbr", "channel_xyz", "events"]).slice(0, 1).to_pydict()
        sf = float(row["sfreq"][0])
        ho, hr = clean_car(np.array(row["hbo"][0], dtype=np.float32), np.array(row["hbr"][0], dtype=np.float32), sf)
        xyz = np.array(row["channel_xyz"][0], dtype=np.float32)
        ns = ho.shape[-1]
        win_len, base_len = int(round(6.0 * sf)), int(round(2.0 * sf))
        evs = sorted(row["events"][0], key=lambda e: float(e["onset"]))
        if not evs:
            continue
        # Pre-task rest
        t = 6.0
        while t + 6.0 < min(float(evs[0]["onset"]) - 3.0, 105.0):
            s0, s1 = int(round(t * sf)), int(round(t * sf)) + win_len
            b0, b1 = s0 - base_len, s0
            if b0 >= 0 and s1 <= ns:
                so = resample(ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                sr = resample(hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                rw_i, _ = project_to_roi_grid(so, sr, xyz)
                fm_rw.append(rw_i); fm_y.append(0); fm_sub.append(s)
            t += 6.0
        for j, e in enumerate(evs):
            if j % 2 != 0:
                continue
            on = float(e["onset"])
            nxt = float(evs[j + 1]["onset"]) if j + 1 < len(evs) else ns / sf
            s0, s1 = int(round((on + 2.0) * sf)), int(round((on + 2.0) * sf)) + win_len
            b0, b1 = int(round((on - 2.0) * sf)), int(round(on * sf))
            if b0 >= 0 and s1 <= ns:
                so = resample(ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                sr = resample(hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                rw_i, _ = project_to_roi_grid(so, sr, xyz)
                fm_rw.append(rw_i); fm_y.append(1); fm_sub.append(s)
            if nxt - on >= 18.0:
                r0, r1 = int(round((on + 12.0) * sf)), int(round((on + 12.0) * sf)) + win_len
                rb0, rb1 = r0 - base_len, r0
                if rb0 >= 0 and r1 <= ns:
                    so = resample(ho[:, r0:r1] - ho[:, rb0:rb1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                    sr = resample(hr[:, r0:r1] - hr[:, rb0:rb1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                    rw_i, _ = project_to_roi_grid(so, sr, xyz)
                    fm_rw.append(rw_i); fm_y.append(0); fm_sub.append(s)

    fm_rw = np.stack(fm_rw, axis=0)
    fm_y = np.array(fm_y, dtype=np.int64)
    fm_sub = np.array(fm_sub)
    fm_Z_ssl = encode_all(mod_ssl, fm_rw)

    all_rows = []
    # Evaluate pure geometric separation per participant on BOTH datasets
    datasets_to_eval = [
        ("finemi (18 Healthy, Fine Hand MI)", fm_rw[:, :24], fm_rw[:, 24:], fm_y, fm_sub, fm_Z_ssl),
        ("stroke_bci (15 Stroke, Left MI vs Rest)",
         rw[(ds == "stroke_bci") & np.isin(y_raw, [0, 1]), :24],
         rw[(ds == "stroke_bci") & np.isin(y_raw, [0, 1]), 24:],
         y_raw[(ds == "stroke_bci") & np.isin(y_raw, [0, 1])],
         sub[(ds == "stroke_bci") & np.isin(y_raw, [0, 1])],
         Z_ssl[(ds == "stroke_bci") & np.isin(y_raw, [0, 1])]),
    ]

    # Save Subject14 (stroke) & best healthy finemi participant for pure unsupervised PCA 2D plots!
    viz_store = {}
    for ds_lbl, Xo_d, Xr_d, y_d, sub_d, Z_d in datasets_to_eval:
        print(f"\nMeasuring pure geometric separation on {ds_lbl}...", flush=True)
        for s in sorted(np.unique(sub_d)):
            sm = sub_d == s
            if (y_d[sm] == 0).sum() < 10 or (y_d[sm] == 1).sum() < 10:
                continue
            reps = extract_all_representations(Xo_d[sm], Xr_d[sm], sf=7.5, Z_nir2vec=Z_d[sm])
            for r_name, Xr_mat in reps.items():
                m = measure_pure_geometry(Xr_mat, y_d[sm])
                m.update({"dataset": ds_lbl, "representation": r_name, "subject": s})
                all_rows.append(m)
            if s in ("Subject14", "subject1"):
                viz_store[s] = (reps, y_d[sm])

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(RES_DIR, "pure_geometric_separation.csv"), index=False)

    summary = (
        df.groupby(["dataset", "representation"])[["overlap_pct", "silhouette", "centroid_sep", "knn5_purity_pct", "davies_bouldin"]]
        .mean()
        .round(3)
    )
    overall = (
        df.groupby("representation")[["overlap_pct", "silhouette", "centroid_sep", "knn5_purity_pct", "davies_bouldin"]]
        .mean()
        .sort_values("overlap_pct", ascending=True)  # Ranked strictly by MINIMUM OVERLAP %!
        .round(3)
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n================ PURE GEOMETRIC SEPARATION (ZERO ML, RANKED BY MINIMUM OVERLAP %) ================")
    print(overall)
    print("\n--- Breakdown by Dataset ---")
    print(summary)

    # Plot pure unsupervised geometric cluster figure (NO classifiers!)
    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
        "grid.color": "#334155", "grid.alpha": 0.4,
    })

    rep_order = overall.index.tolist()
    fig = plt.figure(figsize=(17.5, 11.5), dpi=160)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1.0, 1.0], hspace=0.45, wspace=0.28)

    # Top row: Horizontal bar chart of MINIMUM OVERLAP % (shorter bar = less overlap = better!)
    ax_bar = fig.add_subplot(gs[0, :])
    y_pos = np.arange(len(rep_order))[::-1]
    h = 0.34
    fm_ov = [df[(df["dataset"].str.startswith("finemi")) & (df["representation"] == r)]["overlap_pct"].mean() for r in rep_order]
    sb_ov = [df[(df["dataset"].str.startswith("stroke")) & (df["representation"] == r)]["overlap_pct"].mean() for r in rep_order]
    ax_bar.barh(y_pos + h/2, fm_ov, h, label="finemi (18 Healthy, Fine Hand MI) — Overlap % (Lower = Better)", color="#38bdf8")
    ax_bar.barh(y_pos - h/2, sb_ov, h, label="stroke_bci (15 Stroke, Left MI vs Rest) — Overlap % (Lower = Better)", color="#34d399")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([f"#{i+1} {r}" for i, r in enumerate(rep_order)], fontsize=9.2, fontweight="bold")
    ax_bar.set_xlim(40, 95)
    ax_bar.set_xlabel("MI vs. Rest Distribution Overlap % (LOWER = LESS OVERLAP / BETTER PURE GEOMETRIC SEPARATION)")
    ax_bar.set_title("Pure Geometric MI vs. Rest Separation (ZERO ML Classifiers, Ranked by Minimum Overlap %)",
                     fontweight="bold", fontsize=11.5, pad=8)
    ax_bar.grid(axis="x")
    ax_bar.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9)

    # Bottom 2x4 grid: Unsupervised 2D PCA of each representation (NO labels used to project!)
    # Show Subject14 (stroke_bci) ordered #1 Least Overlap -> #8 Most Overlap
    reps_viz, y_viz = viz_store["Subject14"]
    for idx, r_name in enumerate(rep_order):
        r_i = 1 + idx // 4
        c_i = idx % 4
        ax = fig.add_subplot(gs[r_i, c_i])
        Xm = StandardScaler().fit_transform(np.nan_to_num(reps_viz[r_name]))
        # Pure UNSUPERVISED PCA (zero labels used!)
        p2 = PCA(n_components=2, random_state=42).fit_transform(Xm)
        p2 = (p2 - p2.mean(0)) / (p2.std(0) + 1e-6)
        ov = distribution_overlap_pct(Xm, y_viz)
        sil = float(silhouette_score(Xm, y_viz))

        r_pts = p2[y_viz == 0]
        m_pts = p2[y_viz == 1]
        if len(r_pts) > 140: r_pts = r_pts[::len(r_pts)//140]
        if len(m_pts) > 140: m_pts = m_pts[::len(m_pts)//140]

        draw_ellipse(ax, r_pts, "#60a5fa", n_std=1.5)
        draw_ellipse(ax, m_pts, "#34d399", n_std=1.5)
        ax.scatter(r_pts[:, 0], r_pts[:, 1], c="#60a5fa", edgecolor="#0f172a", lw=0.3, s=20, alpha=0.8,
                   label="Rest" if idx == 0 else None)
        ax.scatter(m_pts[:, 0], m_pts[:, 1], c="#34d399", edgecolor="#0f172a", lw=0.3, s=20, alpha=0.8,
                   label="Motor Imagery" if idx == 0 else None)
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
        ax.grid(True, alpha=0.3)
        short = r_name.split(". ", 1)[1]
        ax.set_title(f"#{idx+1} {short}\nOverlap={ov:.1f}% | Sil={sil:+.3f}", fontsize=8.8, fontweight="bold")
        if r_i == 2:
            ax.set_xlabel("Unsupervised PC1 (No Labels)", fontsize=8)
        if c_i == 0:
            ax.set_ylabel("Unsupervised PC2", fontsize=8)
        if idx == 0:
            ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=7.5)

    out_fig = os.path.join(FIG_DIR, "10_pure_geometric_overlap_no_ml.png")
    plt.savefig(out_fig, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_fig} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
