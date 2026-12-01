"""
Exports real held-out continuous trajectories for the Left-Hand vs. Right-Hand vs. Rest
neurofeedback mechanic from `stroke_bci` (`sposso22/fnirs-datasets`).

For each selected participant (`Subject12`, `Subject14`, `Subject13`, `Subject11`):
  - Calibrates on the first 70% of chronological runs.
  - Evaluates continuously (1.0s sliding window) on a held-out run from the last 30%.
  - Exports 3 target modes for both `3_Shrinkage_LDA` and `2_Centroid_Mahalanobis`:
      * `left`:   Left-Hand MI vs. Rest  (target = Left imaging)
      * `right`:  Right-Hand MI vs. Rest (target = Right imaging)
      * `pooled`: Pooled MI vs. Rest     (target = Left + Right imaging)
  - Ground-truth phase codes in timeline:
      * 0 = Rest
      * 1 = Left-Hand MI
      * 2 = Right-Hand MI
      * -1 = Transition / inter-event
"""

import os
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import roc_auc_score

from test_left_right_mi import load_stroke_bci_shard, extract_lr_epochs
from virtual_space_benchmark import compute_window_features, ShrinkageLDASpace, CentroidDistanceSpace

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def export_lr_trajectories(target_subjects=("Subject12", "Subject14", "Subject13", "Subject11")):
    t0 = time.time()
    recs, chs = load_stroke_bci_shard(0)
    F, y_raw, subjs, runs = extract_lr_epochs(recs, win_sec=8.0, offset_sec=2.0, base_sec=2.0)

    out = {}
    win_sec, base_sec, step_sec = 8.0, 2.0, 1.0

    for s in target_subjects:
        s_recs = [r for r in recs if r["subject_id"] == s]
        s_run_ids = sorted(set(r["recording_id"] for r in s_recs))
        if len(s_run_ids) < 3:
            continue
        cut = max(1, int(round(0.7 * len(s_run_ids))))
        tr_run_ids = set(s_run_ids[:cut])
        te_run_ids = s_run_ids[cut:]

        # Pick a held-out run with plenty of Rest, Left, and Right events
        rec = None
        for r in s_recs:
            if r["recording_id"] in te_run_ids:
                ev_names = {e["name"] for e in r["events"]}
                if {"Rest", "Left imaging", "Right imaging"}.issubset(ev_names):
                    rec = r
                    break
        if rec is None:
            continue

        # Build continuous 1s sliding-window timeline over up to 240s of this held-out run
        sf = rec["sfreq"]
        ho, hr = rec["hbo"], rec["hbr"]
        n_samp = ho.shape[-1]
        win_len = int(round(win_sec * sf))
        base_len = int(round(base_sec * sf))
        evs = rec["events"]

        first_on = float(evs[0]["onset"])
        t_start = max(base_sec + 1.0, first_on)
        t_end = min(t_start + 240.0, (n_samp / sf) - win_sec - 1.0)
        t_grid = np.arange(t_start, t_end, step_sec)

        F_sl, phase_sl, t_rel = [], [], []
        for t_cur in t_grid:
            s0 = int(round(t_cur * sf))
            s1 = s0 + win_len
            b0 = s0 - base_len
            b1 = s0
            if b0 < 0 or s1 > n_samp:
                continue
            so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
            sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
            F_sl.append(compute_window_features(so, sr))

            t_mid = t_cur + 0.5 * win_sec
            # Find most recent event before t_mid within 12s
            ph = -1
            for e in evs:
                on = float(e["onset"])
                if on <= t_mid <= on + 11.0:
                    if e["name"] == "Rest":
                        ph = 0
                    elif e["name"] == "Left imaging":
                        ph = 1
                    elif e["name"] == "Right imaging":
                        ph = 2
            phase_sl.append(ph)
            t_rel.append(round(float(t_cur - t_start), 2))

        F_sl = np.stack(F_sl, axis=0)

        subj_entry = {
            "subject_id": s,
            "cohort": "stroke_bci",
            "recording_id": rec["recording_id"],
            "has_lr": True,
            "t_sec": t_rel,
            "phase": [int(p) for p in phase_sl],  # 0=Rest, 1=Left MI, 2=Right MI, -1=Trans
            "modes": {},
        }

        tr_base = (subjs == s) & np.isin(runs, list(tr_run_ids))
        te_base = (subjs == s) & np.isin(runs, te_run_ids)

        mode_specs = {
            "left": ([1], [0]),
            "right": ([2], [0]),
            "pooled": ([1, 2], [0]),
        }

        for mode_key, (pos_lbls, neg_lbls) in mode_specs.items():
            tr_m = tr_base & np.isin(y_raw, pos_lbls + neg_lbls)
            te_m = te_base & np.isin(y_raw, pos_lbls + neg_lbls)
            y_tr = np.isin(y_raw[tr_m], pos_lbls).astype(int)
            y_te = np.isin(y_raw[te_m], pos_lbls).astype(int)
            F_tr, F_te = F[tr_m], F[te_m]

            # Also keep non-target hand calibration points if unilateral
            other_lbl = [2] if mode_key == "left" else ([1] if mode_key == "right" else [])
            other_m = tr_base & np.isin(y_raw, other_lbl) if other_lbl else np.zeros(len(y_raw), dtype=bool)

            mode_methods = {}
            for m_name, m_fn in [
                ("3_Shrinkage_LDA", lambda: ShrinkageLDASpace()),
                ("2_Centroid_Mahalanobis", lambda: CentroidDistanceSpace(n_components=12, reg=0.35)),
            ]:
                mdl = m_fn().fit(F_tr, y_tr)
                z_tr, _ = mdl.transform(F_tr)
                z_te, s_te = mdl.transform(F_te)
                z_sl, s_sl = mdl.transform(F_sl)
                z_oth = mdl.transform(F[other_m])[0] if other_m.sum() > 0 else np.zeros((0, 2))

                z_mu = z_tr.mean(axis=0)
                z_sd = z_tr.std(axis=0) + 1e-6
                z_tr_n = (z_tr - z_mu) / z_sd
                z_sl_n = (z_sl - z_mu) / z_sd
                z_oth_n = (z_oth - z_mu) / z_sd if len(z_oth) else z_oth

                c0 = z_tr_n[y_tr == 0].mean(axis=0)
                c1 = z_tr_n[y_tr == 1].mean(axis=0)
                if c1[0] < c0[0]:
                    z_tr_n[:, 0] *= -1
                    z_sl_n[:, 0] *= -1
                    if len(z_oth_n):
                        z_oth_n[:, 0] *= -1
                    c0[0] *= -1
                    c1[0] *= -1

                auc = float(roc_auc_score(y_te, s_te))
                # Subsample calibration clouds to max 160 points per class so HTML stays snappy
                rng = np.random.default_rng(42)
                r_pts = z_tr_n[y_tr == 0]
                m_pts = z_tr_n[y_tr == 1]
                if len(r_pts) > 160:
                    r_pts = r_pts[rng.choice(len(r_pts), 160, replace=False)]
                if len(m_pts) > 160:
                    m_pts = m_pts[rng.choice(len(m_pts), 160, replace=False)]
                if len(z_oth_n) > 120:
                    z_oth_n = z_oth_n[rng.choice(len(z_oth_n), 120, replace=False)]

                mode_methods[m_name] = {
                    "heldout_auc": round(auc, 3),
                    "rest_centroid": [round(float(c0[0]), 3), round(float(c0[1]), 3)],
                    "mi_centroid": [round(float(c1[0]), 3), round(float(c1[1]), 3)],
                    "calib_rest_xy": np.round(r_pts, 3).tolist(),
                    "calib_mi_xy": np.round(m_pts, 3).tolist(),
                    "calib_other_xy": np.round(z_oth_n, 3).tolist(),
                    "traj_xy": np.round(z_sl_n, 3).tolist(),
                    "traj_score": np.round(s_sl, 4).tolist(),
                }
            subj_entry["modes"][mode_key] = mode_methods

        out[s] = subj_entry
        print(
            f"Exported {s} ({len(t_rel)} steps) | LDA AUC: "
            f"Left={subj_entry['modes']['left']['3_Shrinkage_LDA']['heldout_auc']:.3f}, "
            f"Right={subj_entry['modes']['right']['3_Shrinkage_LDA']['heldout_auc']:.3f}, "
            f"Pooled={subj_entry['modes']['pooled']['3_Shrinkage_LDA']['heldout_auc']:.3f}"
        )

    out_path = os.path.join(OUT_DIR, "lr_trajectories.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    export_lr_trajectories()
