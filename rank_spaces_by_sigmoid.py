"""
Ranks all 6 fNIRS search spaces strictly by Sigmoid Probability Calibration Metrics
(NO AUC!) across 18 healthy `finemi` participants and 15 `stroke_bci` patients:

For each participant (strict chronological 70% calibration -> 30% held-out test):
  - Projects onto the 1D Rest -> MI axis of each search space
  - Fits a logistic sigmoid P(MI | x) = 1 / (1 + exp(-k * (x - x0))) on calibration runs
  - Evaluates on held-out runs using 3 Sigmoid-specific neurofeedback metrics:
      1. Sigmoid Probability Gap = Mean P(MI | MI) - Mean P(MI | Rest)  [HIGHER = BETTER, 0..100%]
      2. Brier Score = Mean((P(MI | x) - y)^2)                          [LOWER = BETTER, 0.00=perfect, 0.25=coin flip]
      3. Plateau Certainty % = % of held-out windows cleanly parked on the correct
         flat plateau (P >= 0.70 during MI OR P <= 0.30 during Rest)    [HIGHER = BETTER]

Saves:
  - results/sigmoid_space_ranking.csv
  - figures/12_sigmoid_space_ranking.png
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
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from huggingface_hub import hf_hub_download

from build_motor_mi_superpool import SUPERPOOL_PATH, clean_car
from build_67dataset_pool import project_to_roi_grid, TARGET_T
from train_supercharged_nir2vec import train_nir2vec, encode_all
from benchmark_nextgen_spaces import extract_hrf_glm_features
from virtual_space_benchmark import ShrinkageLDASpace, CentroidDistanceSpace
from pure_geometric_separation import MOTOR_ROI_IDX

BASE_DIR = os.path.dirname(__file__)
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def fit_eval_sigmoid(x_tr_1d: np.ndarray, y_tr: np.ndarray, x_te_1d: np.ndarray, y_te: np.ndarray):
    """Fit a 1D logistic sigmoid P(MI | x) strictly on calibration data; evaluate on held-out test."""
    mu, sd = float(np.mean(x_tr_1d)), float(np.std(x_tr_1d) + 1e-6)
    z_tr = ((x_tr_1d - mu) / sd).reshape(-1, 1)
    z_te = ((x_te_1d - mu) / sd).reshape(-1, 1)

    lr = LogisticRegression(C=1.0, class_weight="balanced", random_state=42).fit(z_tr, y_tr)
    p_te = lr.predict_proba(z_te)[:, 1]

    prob_gap = float(100.0 * (p_te[y_te == 1].mean() - p_te[y_te == 0].mean()))
    brier = float(np.mean((p_te - y_te) ** 2))
    # Plateau Certainty: cleanly parked on top (>=0.70) during MI or bottom (<=0.30) during Rest
    plateau_ok = ((y_te == 1) & (p_te >= 0.70)) | ((y_te == 0) & (p_te <= 0.30))
    plateau_pct = float(100.0 * np.mean(plateau_ok))
    # Uncertain middle zone (0.35 < P < 0.65)
    uncertain_pct = float(100.0 * np.mean((p_te > 0.35) & (p_te < 0.65)))
    return {
        "prob_gap_pct": prob_gap,
        "brier_score": brier,
        "plateau_certainty_pct": plateau_pct,
        "uncertain_mid_pct": uncertain_pct,
        "z_te": z_te.ravel(),
        "p_te": p_te,
        "lr": lr,
    }


def make_features(rw):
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


def get_1d_projection_all_methods(f_hemo, f_motor, f_glm, z_n2v, y, is_tr, is_te):
    """Returns dict of {method_name: (x_tr_1d, x_te_1d)} for 6 spaces."""
    out = {}

    # 1. Raw Physics: CAR Hemodynamic Stats -> Rest-to-MI Centroid Line (No ML)
    def centroid_line(X):
        sc = StandardScaler().fit(X[is_tr])
        Xtr, Xte = sc.transform(X[is_tr]), sc.transform(X[is_te])
        axis = Xtr[y[is_tr] == 1].mean(0) - Xtr[y[is_tr] == 0].mean(0)
        axis /= (np.linalg.norm(axis) + 1e-8)
        return Xtr @ axis, Xte @ axis

    out["1. Raw CAR Hemo (Centroid Line)"] = centroid_line(f_hemo)
    out["2. Raw Motor 10-ROI (Centroid Line)"] = centroid_line(f_motor)
    out["3. Unsup. NIR2Vec-15k (Centroid Line)"] = centroid_line(z_n2v)

    # 4. CAR Hemo -> Shrinkage LDA Line
    lda = ShrinkageLDASpace().fit(f_hemo[is_tr], y[is_tr])
    out["4. CAR Hemo -> Shrinkage LDA"] = (lda.transform(f_hemo[is_tr])[0][:, 0], lda.transform(f_hemo[is_te])[0][:, 0])

    # 5. HRF-GLM Betas -> Shrinkage LDA Line
    lda_g = ShrinkageLDASpace().fit(f_glm[is_tr], y[is_tr])
    out["5. HRF-GLM Betas -> Shrinkage LDA"] = (lda_g.transform(f_glm[is_tr])[0][:, 0], lda_g.transform(f_glm[is_te])[0][:, 0])

    # 6. CAR Hemo -> Supervised Metric (NCA + Centroid Line)
    sc = StandardScaler().fit(f_hemo[is_tr])
    pca = PCA(n_components=min(24, is_tr.sum() - 2), random_state=42).fit(sc.transform(f_hemo[is_tr]))
    Ptr, Pte = pca.transform(sc.transform(f_hemo[is_tr])), pca.transform(sc.transform(f_hemo[is_te]))
    if len(Ptr) > 220:
        step = max(1, len(Ptr) // 220)
        Pf, yf = Ptr[::step][:220], y[is_tr][::step][:220]
    else:
        Pf, yf = Ptr, y[is_tr]
    nca = NeighborhoodComponentsAnalysis(n_components=min(10, Ptr.shape[1]), max_iter=35, random_state=42).fit(Pf, yf)
    Qtr, Qte = nca.transform(Ptr), nca.transform(Pte)
    cen = CentroidDistanceSpace(n_components=Qtr.shape[1], reg=0.25).fit(Qtr, y[is_tr])
    out["6. CAR Hemo -> NCA Metric Space"] = (cen.transform(Qtr)[0][:, 0], cen.transform(Qte)[0][:, 0])

    return out


def main():
    t0 = time.time()
    print("Training unsupervised NIR2Vec-15k...", flush=True)
    sp = np.load(SUPERPOOL_PATH, allow_pickle=False)
    rw_sp = sp["roi_waves"].astype(np.float32)
    rm_sp = sp["roi_masks"].astype(np.float32)
    y_sp = sp["y"].astype(np.int64)
    ds_sp = sp["dataset"]
    sub_sp = sp["subject"]
    run_sp = sp["run"]

    mod_ssl = train_nir2vec(rw_sp, rm_sp, np.full(len(rw_sp), -1, dtype=np.int64),
                            np.ones(len(rw_sp), dtype=bool), use_supcon=False, steps=450)
    Z_sp = encode_all(mod_ssl, rw_sp)

    rows = []
    viz_curves = {}  # Store subject16 (finemi) held-out S-curves for visualization!

    # 1. Evaluate on ALL 18 healthy `finemi` participants
    print("Evaluating Sigmoid ranking on 18 healthy `finemi` participants...", flush=True)
    p_fm = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/finemi/0000.parquet", repo_type="dataset")
    pf_fm = pq.ParquetFile(p_fm)
    meta_fm = pf_fm.read(columns=["subject_id"]).to_pandas()

    for s in sorted(meta_fm["subject_id"].unique()):
        rgs = meta_fm.index[meta_fm["subject_id"] == s].tolist()
        if len(rgs) < 3:
            continue
        cut = max(1, int(round(0.7 * len(rgs))))
        rw_l, y_l, te_l = [], [], []
        for idx_r, rg in enumerate(rgs):
            is_te = idx_r >= cut
            row = pf_fm.read_row_group(rg, columns=["sfreq", "hbo", "hbr", "channel_xyz", "events"]).slice(0, 1).to_pydict()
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
                    rw_l.append(project_to_roi_grid(so, sr, xyz)[0]); y_l.append(0); te_l.append(is_te)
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
                    rw_l.append(project_to_roi_grid(so, sr, xyz)[0]); y_l.append(1); te_l.append(is_te)
                if nxt - on >= 18.0:
                    r0, r1 = int(round((on + 12.0) * sf)), int(round((on + 12.0) * sf)) + win_len
                    rb0, rb1 = r0 - base_len, r0
                    if rb0 >= 0 and r1 <= ns:
                        so = resample(ho[:, r0:r1] - ho[:, rb0:rb1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                        sr = resample(hr[:, r0:r1] - hr[:, rb0:rb1].mean(-1, keepdims=True), TARGET_T, axis=-1).astype(np.float32)
                        rw_l.append(project_to_roi_grid(so, sr, xyz)[0]); y_l.append(0); te_l.append(is_te)
        rw_s = np.stack(rw_l); y_s = np.array(y_l, dtype=np.int64); is_te = np.array(te_l, dtype=bool); is_tr = ~is_te
        f_hemo, f_motor, f_glm = make_features(rw_s)
        z_n2v = encode_all(mod_ssl, rw_s)
        projs = get_1d_projection_all_methods(f_hemo, f_motor, f_glm, z_n2v, y_s, is_tr, is_te)
        for m_name, (xtr, xte) in projs.items():
            res = fit_eval_sigmoid(xtr, y_s[is_tr], xte, y_s[is_te])
            rows.append({
                "dataset": "finemi (18 Healthy)", "method": m_name, "subject": s,
                "prob_gap_pct": res["prob_gap_pct"], "brier_score": res["brier_score"],
                "plateau_certainty_pct": res["plateau_certainty_pct"], "uncertain_mid_pct": res["uncertain_mid_pct"],
            })
            if s == "subject16":
                viz_curves[m_name] = (res["z_te"], y_s[is_te], res["p_te"], res["lr"], res["prob_gap_pct"], res["brier_score"], res["plateau_certainty_pct"])

    # 2. Evaluate on ALL 15 `stroke_bci` patients (Left MI vs Rest)
    print("Evaluating Sigmoid ranking on 15 `stroke_bci` patients...", flush=True)
    sb_mask = (ds_sp == "stroke_bci") & np.isin(y_sp, [0, 1])
    for s in sorted(np.unique(sub_sp[sb_mask])):
        sm = sb_mask & (sub_sp == s)
        s_runs = sorted(np.unique(run_sp[sm]))
        cut = max(1, int(round(0.7 * len(s_runs))))
        rw_s = rw_sp[sm]; y_s = y_sp[sm]; z_n2v = Z_sp[sm]
        is_te = np.isin(run_sp[sm], s_runs[cut:]); is_tr = ~is_te
        f_hemo, f_motor, f_glm = make_features(rw_s)
        projs = get_1d_projection_all_methods(f_hemo, f_motor, f_glm, z_n2v, y_s, is_tr, is_te)
        for m_name, (xtr, xte) in projs.items():
            res = fit_eval_sigmoid(xtr, y_s[is_tr], xte, y_s[is_te])
            rows.append({
                "dataset": "stroke_bci (15 Stroke)", "method": m_name, "subject": s,
                "prob_gap_pct": res["prob_gap_pct"], "brier_score": res["brier_score"],
                "plateau_certainty_pct": res["plateau_certainty_pct"], "uncertain_mid_pct": res["uncertain_mid_pct"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "sigmoid_space_ranking.csv"), index=False)

    overall = (
        df.groupby("method")[["prob_gap_pct", "brier_score", "plateau_certainty_pct", "uncertain_mid_pct"]]
        .mean()
        .sort_values("prob_gap_pct", ascending=False)
        .round(3)
    )
    by_ds = (
        df.groupby(["dataset", "method"])[["prob_gap_pct", "brier_score", "plateau_certainty_pct"]]
        .mean()
        .round(3)
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n================ SIGMOID-BASED SEARCH SPACE RANKING (33 Participants, Held-Out Runs) ================")
    print(overall)
    print("\n--- Breakdown by Dataset ---")
    print(by_ds)

    # Plot Sigmoid ranking + actual held-out S-curves for subject16!
    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
        "grid.color": "#334155", "grid.alpha": 0.4,
    })

    m_order = overall.index.tolist()
    fig = plt.figure(figsize=(16.5, 11.2), dpi=160)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.0, 1.0], hspace=0.45, wspace=0.28)

    # Top row: Sigmoid Probability Gap % & Plateau Certainty % bar chart
    ax_bar = fig.add_subplot(gs[0, :])
    y_pos = np.arange(len(m_order))[::-1]
    h = 0.34
    gaps_fm = [df[(df["dataset"].str.startswith("finemi")) & (df["method"] == m)]["prob_gap_pct"].mean() for m in m_order]
    gaps_sb = [df[(df["dataset"].str.startswith("stroke")) & (df["method"] == m)]["prob_gap_pct"].mean() for m in m_order]
    ax_bar.barh(y_pos + h/2, gaps_fm, h, label="finemi (18 Healthy) — Sigmoid Prob. Gap % (Higher = Better)", color="#38bdf8")
    ax_bar.barh(y_pos - h/2, gaps_sb, h, label="stroke_bci (15 Stroke) — Sigmoid Prob. Gap % (Higher = Better)", color="#34d399")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([f"#{i+1} {m}  (Brier={overall.loc[m, 'brier_score']:.3f}, Plateau={overall.loc[m, 'plateau_certainty_pct']:.0f}%)"
                            for i, m in enumerate(m_order)], fontsize=8.8, fontweight="bold")
    ax_bar.set_xlabel("Held-Out Sigmoid Probability Gap: Mean P(MI | MI) − Mean P(MI | Rest) (%)")
    ax_bar.set_title("Search Space Ranking by Sigmoid Certainty (Higher Gap & Plateau % + Lower Brier = Better)",
                     fontweight="bold", fontsize=11.5, pad=8)
    ax_bar.grid(axis="x")
    ax_bar.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9)

    # Bottom 2x3 grid: Held-out S-curves on `subject16` ordered #1 -> #6
    x_grid = np.linspace(-3.0, 3.0, 200)
    for idx, m in enumerate(m_order):
        r_i = 1 + idx // 3
        c_i = idx % 3
        ax = fig.add_subplot(gs[r_i, c_i])
        z_te, y_te, p_te, lr, gap, brier, plat = viz_curves[m]
        p_curve = lr.predict_proba(x_grid.reshape(-1, 1))[:, 1]
        ax.plot(x_grid, p_curve, color="#38bdf8", lw=2.4, label="Fitted Sigmoid P(MI|x)" if idx == 0 else None)
        ax.axhline(0.70, color="#34d399", ls=":", lw=1.0, alpha=0.7)
        ax.axhline(0.30, color="#60a5fa", ls=":", lw=1.0, alpha=0.7)
        ax.axhspan(0.30, 0.70, color="#f59e0b", alpha=0.07)

        # Plot held-out Rest (blue) and MI (green) dots directly on the S-curve!
        z_clip = np.clip(z_te, -2.95, 2.95)
        ax.scatter(z_clip[y_te == 0], p_te[y_te == 0], c="#60a5fa", edgecolor="#0f172a", lw=0.4, s=26, alpha=0.88,
                   label="Held-Out Rest" if idx == 0 else None)
        ax.scatter(z_clip[y_te == 1], p_te[y_te == 1], c="#34d399", edgecolor="#0f172a", lw=0.4, s=26, alpha=0.88,
                   label="Held-Out MI" if idx == 0 else None)
        ax.set_xlim(-3.0, 3.0); ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        short = m.split(". ", 1)[1]
        ax.set_title(f"#{idx+1} {short}\nsubject16: Gap={gap:.0f}% | Brier={brier:.3f} | Plateau={plat:.0f}%",
                     fontsize=8.8, fontweight="bold")
        if r_i == 2:
            ax.set_xlabel("1D Line Position x (Rest ←   → MI)", fontsize=8.5)
        if c_i == 0:
            ax.set_ylabel("Sigmoid P(MI | x)", fontsize=8.5)
        if idx == 0:
            ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=7.5)

    out_fig = os.path.join(FIG_DIR, "12_sigmoid_space_ranking.png")
    plt.savefig(out_fig, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_fig} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
