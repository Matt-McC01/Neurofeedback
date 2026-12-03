"""
Generates `figures/11_each_method_best_vs_worst_overlap.png`:
Side-by-side Rest (blue) vs. Motor Imagery (green) clouds for the BEST healthy
performer (`finemi subject16`) and WORST healthy performer (`finemi subject6`)
across 6 methods — 3 Pure Raw Physics / Unsupervised Spaces (NO ML) and
3 Calibrated / Rotated Spaces (held-out chronological test runs!) — labeled
strictly with exact Distribution Overlap % and Silhouette (no AUC).
"""

import os
import warnings
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from huggingface_hub import hf_hub_download

from build_motor_mi_superpool import SUPERPOOL_PATH, clean_car
from build_67dataset_pool import project_to_roi_grid, TARGET_T
from train_supercharged_nir2vec import train_nir2vec, encode_all
from benchmark_nextgen_spaces import extract_hrf_glm_features
from virtual_space_benchmark import ShrinkageLDASpace, CentroidDistanceSpace
from pure_geometric_separation import distribution_overlap_pct, MOTOR_ROI_IDX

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
                         edgecolor=color, facecolor=color, alpha=0.17, lw=1.8))
    ax.scatter(mean[0], mean[1], c=color, s=100, marker="X", edgecolor="#0f172a", lw=1.1, zorder=6)


def load_finemi_subject(pf, meta, subj_id):
    rgs = meta.index[meta["subject_id"] == subj_id].tolist()
    cut = max(1, int(round(0.7 * len(rgs))))
    rw_l, y_l, is_te_l = [], [], []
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
        t = 6.0
        while t + 6.0 < min(float(evs[0]["onset"]) - 3.0, 105.0):
            s0, s1 = int(round(t * sf)), int(round(t * sf)) + win_len
            b0, b1 = s0 - base_len, s0
            if b0 >= 0 and s1 <= ns:
                so = resample(ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                sr = resample(hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                rw_i, _ = project_to_roi_grid(so, sr, xyz)
                rw_l.append(rw_i); y_l.append(0); is_te_l.append(is_te)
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
                rw_l.append(rw_i); y_l.append(1); is_te_l.append(is_te)
            if nxt - on >= 18.0:
                r0, r1 = int(round((on + 12.0) * sf)), int(round((on + 12.0) * sf)) + win_len
                rb0, rb1 = r0 - base_len, r0
                if rb0 >= 0 and r1 <= ns:
                    so = resample(ho[:, r0:r1] - ho[:, rb0:rb1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                    sr = resample(hr[:, r0:r1] - hr[:, rb0:rb1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                    rw_i, _ = project_to_roi_grid(so, sr, xyz)
                    rw_l.append(rw_i); y_l.append(0); is_te_l.append(is_te)
    return np.stack(rw_l), np.array(y_l, dtype=np.int64), np.array(is_te_l, dtype=bool)


def make_hemo_features(rw):
    Xo, Xr = rw[:, :24, :], rw[:, 24:, :]
    t_ax = np.linspace(-1.0, 1.0, Xo.shape[-1], dtype=np.float32)
    t_ax /= (np.sum(t_ax ** 2) + 1e-8)
    diff = Xo - Xr
    f_hemo = np.concatenate([
        Xo.mean(-1), np.tensordot(Xo, t_ax, axes=([-1], [0])), np.percentile(Xo, 90, -1), Xo.std(-1),
        Xr.mean(-1), np.tensordot(Xr, t_ax, axes=([-1], [0])), np.percentile(Xr, 10, -1), diff.mean(-1),
    ], axis=-1)
    mo, mr = Xo[:, MOTOR_ROI_IDX, :], Xr[:, MOTOR_ROI_IDX, :]
    f_motor = np.concatenate([mo.mean(-1), np.tensordot(mo, t_ax, axes=([-1], [0])), mr.mean(-1), (mo - mr).mean(-1)], axis=-1)
    f_glm = extract_hrf_glm_features(Xo, Xr, sf=7.5)
    return f_hemo, f_motor, f_glm


def norm_orient_2d(z_tr, y_tr, z_te):
    mu, sd = z_tr.mean(0), z_tr.std(0) + 1e-6
    ztr, zte = (z_tr - mu) / sd, (z_te - mu) / sd
    if ztr[y_tr == 1, 0].mean() < ztr[y_tr == 0, 0].mean():
        ztr[:, 0] *= -1; zte[:, 0] *= -1
    return zte


def main():
    print("Training unsupervised NIR2Vec-15k for comparison...", flush=True)
    sp = np.load(SUPERPOOL_PATH, allow_pickle=False)
    rw_sp = sp["roi_waves"].astype(np.float32)
    rm_sp = sp["roi_masks"].astype(np.float32)
    mod_ssl = train_nir2vec(rw_sp, rm_sp, np.full(len(rw_sp), -1, dtype=np.int64),
                            np.ones(len(rw_sp), dtype=bool), use_supcon=False, steps=450)

    print("Loading BEST (subject16) and WORST (subject6) healthy `finemi` participants...", flush=True)
    p_fm = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/finemi/0000.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p_fm)
    meta = pf.read(columns=["subject_id"]).to_pandas()

    subjs = [
        ("BEST Healthy Performer (finemi subject16)",  *load_finemi_subject(pf, meta, "subject16")),
        ("WORST Healthy Performer (finemi subject6)",  *load_finemi_subject(pf, meta, "subject6")),
    ]

    method_names = [
        "1. RAW PHYSICS (No ML)\nCAR Hemodynamic Stats (PCA-2)",
        "2. RAW PHYSICS (No ML)\nMotor-Cortex 10-ROI Only (PCA-2)",
        "3. UNSUPERVISED LATENT (No Labels)\nNIR2Vec-15k 32-D (PCA-2)",
        "4. CALIBRATED ROTATION (Held-Out)\nCAR Hemo -> Shrinkage LDA",
        "5. CALIBRATED ROTATION (Held-Out)\nCAR Hemo -> NCA Metric Space",
        "6. CALIBRATED ROTATION (Held-Out)\nHRF-GLM Betas -> Shrinkage LDA",
    ]

    fig, axes = plt.subplots(6, 2, figsize=(12.5, 20.5), dpi=150)

    for col_i, (col_title, rw, y, is_te) in enumerate(subjs):
        is_tr = ~is_te
        f_hemo, f_motor, f_glm = make_hemo_features(rw)
        z_n2v = encode_all(mod_ssl, rw)

        # Compute 2D projections & exact Overlap % + Silhouette on the HELD-OUT test runs!
        panels = []

        # 1-3: Pure unsupervised PCA-2 (fitted on train runs, applied to held-out test runs — zero labels!)
        for X_raw in (f_hemo, f_motor, z_n2v):
            sc = StandardScaler().fit(X_raw[is_tr])
            X_tr_s, X_te_s = sc.transform(X_raw[is_tr]), sc.transform(X_raw[is_te])
            pca = PCA(n_components=2, random_state=42).fit(X_tr_s)
            z_tr, z_te = pca.transform(X_tr_s), pca.transform(X_te_s)
            z_te_n = norm_orient_2d(z_tr, y[is_tr], z_te)
            ov = distribution_overlap_pct(X_te_s, y[is_te])
            sil = float(silhouette_score(z_te_n, y[is_te]))
            panels.append((z_te_n, y[is_te], ov, sil))

        # 4: Shrinkage LDA on CAR Hemo
        lda = ShrinkageLDASpace().fit(f_hemo[is_tr], y[is_tr])
        z_tr, _ = lda.transform(f_hemo[is_tr]); z_te, _ = lda.transform(f_hemo[is_te])
        z_te_n = norm_orient_2d(z_tr, y[is_tr], z_te)
        panels.append((z_te_n, y[is_te], distribution_overlap_pct(z_te_n, y[is_te]), float(silhouette_score(z_te_n, y[is_te]))))

        # 5: NCA Metric Learning on CAR Hemo
        sc = StandardScaler().fit(f_hemo[is_tr])
        pca_n = PCA(n_components=min(24, is_tr.sum() - 2), random_state=42).fit(sc.transform(f_hemo[is_tr]))
        P_tr, P_te = pca_n.transform(sc.transform(f_hemo[is_tr])), pca_n.transform(sc.transform(f_hemo[is_te]))
        nca = NeighborhoodComponentsAnalysis(n_components=10, max_iter=50, random_state=42).fit(P_tr, y[is_tr])
        cen = CentroidDistanceSpace(n_components=10, reg=0.25).fit(nca.transform(P_tr), y[is_tr])
        z_tr, _ = cen.transform(nca.transform(P_tr)); z_te, _ = cen.transform(nca.transform(P_te))
        z_te_n = norm_orient_2d(z_tr, y[is_tr], z_te)
        panels.append((z_te_n, y[is_te], distribution_overlap_pct(z_te_n, y[is_te]), float(silhouette_score(z_te_n, y[is_te]))))

        # 6: HRF-GLM Betas -> Shrinkage LDA
        lda_g = ShrinkageLDASpace().fit(f_glm[is_tr], y[is_tr])
        z_tr, _ = lda_g.transform(f_glm[is_tr]); z_te, _ = lda_g.transform(f_glm[is_te])
        z_te_n = norm_orient_2d(z_tr, y[is_tr], z_te)
        panels.append((z_te_n, y[is_te], distribution_overlap_pct(z_te_n, y[is_te]), float(silhouette_score(z_te_n, y[is_te]))))

        for row_i, (z2, y_te, ov, sil) in enumerate(panels):
            ax = axes[row_i, col_i]
            r_pts, m_pts = z2[y_te == 0], z2[y_te == 1]
            draw_ellipse(ax, r_pts, "#60a5fa", n_std=1.5)
            draw_ellipse(ax, m_pts, "#34d399", n_std=1.5)
            ax.scatter(r_pts[:, 0], r_pts[:, 1], c="#60a5fa", edgecolor="#0f172a", lw=0.4, s=28, alpha=0.88,
                       label="Rest" if (row_i == 0 and col_i == 0) else None)
            ax.scatter(m_pts[:, 0], m_pts[:, 1], c="#34d399", edgecolor="#0f172a", lw=0.4, s=28, alpha=0.88,
                       label="Motor Imagery" if (row_i == 0 and col_i == 0) else None)
            ax.axvline(0, color="#64748b", ls=":", lw=0.9, alpha=0.6)
            ax.axhline(0, color="#64748b", ls=":", lw=0.9, alpha=0.6)
            ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2)
            ax.grid(True, alpha=0.32)

            ov_col = "#34d399" if ov <= 28 else ("#f59e0b" if ov <= 48 else "#f87171")
            if row_i == 0:
                ax.set_title(f"{col_title}\nOverlap = {ov:.1f}%  |  2D Sil = {sil:+.2f}",
                             fontsize=10.2, fontweight="bold", color="#e2e8f0")
            else:
                ax.set_title(f"Overlap = {ov:.1f}%  |  2D Sil = {sil:+.2f}",
                             fontsize=10.0, fontweight="bold", color=ov_col)
            if col_i == 0:
                ax.set_ylabel(f"{method_names[row_i]}\nAxis 2", fontsize=9.2, fontweight="bold")
            if row_i == 5:
                ax.set_xlabel("Axis 1 (Rest ←   → Motor Imagery)", fontsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.976), fontsize=11)
    fig.suptitle("Each Search Space: BEST vs. WORST Healthy Performer Side-by-Side (Held-Out Overlap %)",
                 fontsize=13.5, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIG_DIR, "11_each_method_best_vs_worst_overlap.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved:", out)


if __name__ == "__main__":
    main()
