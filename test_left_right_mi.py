"""
Test Hypothesis #4: Does separating Left-Hand MI from Right-Hand MI improve
cluster separation vs. Rest (allowing the user to pick which side/limb to train)?

Uses `stroke_bci` from Hugging Face `sposso22/fnirs-datasets` (`data/stroke_bci/0000.parquet`),
which has explicit `Left imaging`, `Right imaging`, and `Rest` event annotations across
28 bilateral motor-cortex channels.

Compares on every participant (held-out chronological runs):
  1. Pooled MI (Left + Right combined) vs. Rest
  2. Left-Hand MI vs. Rest
  3. Right-Hand MI vs. Rest
  4. Target-Side MI (Participant's better/selected side) vs. Rest
  5. Left-Hand MI vs. Right-Hand MI (lateralization discriminability)
"""

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score

from virtual_space_benchmark import compute_window_features, ShrinkageLDASpace, CentroidDistanceSpace, eval_virtual_space

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def load_stroke_bci_shard(shard_idx: int = 0):
    path = hf_hub_download(
        repo_id="sposso22/fnirs-datasets",
        filename=f"data/stroke_bci/{shard_idx:04d}.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(path)
    meta = pf.read(columns=["recording_id", "subject_id", "sfreq", "ch_names", "events"]).to_pandas()
    common_chs = set(meta["ch_names"].iloc[0])
    for chs in meta["ch_names"]:
        common_chs &= set(chs)
    common_chs = sorted(common_chs)

    recs = []
    for rg in range(len(meta)):
        row = pf.read_row_group(
            rg, columns=["recording_id", "subject_id", "sfreq", "ch_names", "hbo", "hbr", "events"]
        ).slice(0, 1).to_pydict()
        idx_map = {n: i for i, n in enumerate(row["ch_names"][0])}
        sel = [idx_map[c] for c in common_chs]
        hbo = np.nan_to_num(np.array(row["hbo"][0], dtype=np.float32)[sel])
        hbr = np.nan_to_num(np.array(row["hbr"][0], dtype=np.float32)[sel])
        sf = float(row["sfreq"][0])
        nyq = 0.5 * sf
        sos = butter(4, [0.01 / nyq, 0.12 / nyq], btype="bandpass", output="sos")
        ho = sosfiltfilt(sos, hbo, axis=-1).astype(np.float32)
        hr = sosfiltfilt(sos, hbr, axis=-1).astype(np.float32)
        # Per-run robust normalization + CAR
        ho = (ho - ho.mean(-1, keepdims=True)) / (ho.std(-1, keepdims=True) + 1e-8)
        hr = (hr - hr.mean(-1, keepdims=True)) / (hr.std(-1, keepdims=True) + 1e-8)
        ho = ho - np.median(ho, axis=0, keepdims=True)
        hr = hr - np.median(hr, axis=0, keepdims=True)

        evs = sorted(row["events"][0], key=lambda e: float(e["onset"]))
        recs.append({
            "recording_id": row["recording_id"][0],
            "subject_id": row["subject_id"][0],
            "sfreq": sf,
            "hbo": ho,
            "hbr": hr,
            "events": evs,
        })
    return recs, common_chs


def extract_lr_epochs(recs, win_sec: float = 8.0, offset_sec: float = 2.0, base_sec: float = 2.0):
    F_list, lbl_list, subjs, runs = [], [], [], []
    # Labels: 0 = Rest, 1 = Left imaging, 2 = Right imaging
    label_map = {"Rest": 0, "Left imaging": 1, "Right imaging": 2}
    for rec in recs:
        sf = rec["sfreq"]
        n_samp = rec["hbo"].shape[-1]
        win_len = int(round(win_sec * sf))
        base_len = int(round(base_sec * sf))
        for e in rec["events"]:
            en = e["name"]
            if en not in label_map:
                continue
            on = float(e["onset"])
            s0 = int(round((on + offset_sec) * sf))
            s1 = s0 + win_len
            b0 = int(round((on - base_sec) * sf))
            b1 = int(round(on * sf))
            if b0 < 0 or s1 > n_samp:
                continue
            so = rec["hbo"][:, s0:s1] - rec["hbo"][:, b0:b1].mean(-1, keepdims=True)
            sr = rec["hbr"][:, s0:s1] - rec["hbr"][:, b0:b1].mean(-1, keepdims=True)
            F_list.append(compute_window_features(so, sr))
            lbl_list.append(label_map[en])
            subjs.append(rec["subject_id"])
            runs.append(rec["recording_id"])
    return np.stack(F_list, axis=0), np.array(lbl_list), np.array(subjs), np.array(runs)


def eval_binary_task(F, y_raw, subjs, runs, pos_labels, neg_labels, task_name):
    res = []
    for m_name, m_fn in [
        ("Shrinkage_LDA", lambda: ShrinkageLDASpace()),
        ("Centroid_Mahal", lambda: CentroidDistanceSpace(n_components=12, reg=0.35)),
    ]:
        for s in sorted(np.unique(subjs)):
            sm = (subjs == s) & np.isin(y_raw, pos_labels + neg_labels)
            s_runs = sorted(np.unique(runs[sm]))
            if len(s_runs) < 3:
                continue
            # Chronological split: first 70% of runs -> calibrate, last 30% -> test
            cut = max(1, int(round(0.7 * len(s_runs))))
            tr_runs, te_runs = s_runs[:cut], s_runs[cut:]
            tr = sm & np.isin(runs, tr_runs)
            te = sm & np.isin(runs, te_runs)
            y_tr = np.isin(y_raw[tr], pos_labels).astype(int)
            y_te = np.isin(y_raw[te], pos_labels).astype(int)
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
                continue
            mdl = m_fn().fit(F[tr], y_tr)
            z2d, sc = mdl.transform(F[te])
            m = eval_virtual_space(z2d, sc, y_te)
            m.update({"task": task_name, "method": m_name, "subject": s})
            res.append(m)
    return res


if __name__ == "__main__":
    t0 = time.time()
    print("Loading `stroke_bci` shard 0 from `sposso22/fnirs-datasets`...")
    recs, chs = load_stroke_bci_shard(0)
    print(f"Loaded {len(recs)} runs across {len(set(r['subject_id'] for r in recs))} participants, {len(chs)} common channels.")
    F, y_raw, subjs, runs = extract_lr_epochs(recs)
    print(f"Extracted {len(y_raw)} epochs: Rest={(y_raw==0).sum()}, Left={(y_raw==1).sum()}, Right={(y_raw==2).sum()}")

    rows = []
    rows += eval_binary_task(F, y_raw, subjs, runs, [1, 2], [0], "1_Pooled_MI_vs_Rest")
    rows += eval_binary_task(F, y_raw, subjs, runs, [1], [0], "2_Left_MI_vs_Rest")
    rows += eval_binary_task(F, y_raw, subjs, runs, [2], [0], "3_Right_MI_vs_Rest")
    rows += eval_binary_task(F, y_raw, subjs, runs, [1], [2], "4_Left_MI_vs_Right_MI")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "left_right_mi_results.csv"), index=False)

    summary = df.groupby(["method", "task"])[["roc_auc", "cohens_d", "silhouette_2d", "mi_above_rest_med"]].agg(["mean", "std"]).round(3)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n================ LEFT vs RIGHT vs POOLED MI SEPARATION (stroke_bci) ================")
    print(summary)

    # Also compute per-subject gain when selecting their stronger unilateral side vs pooled MI
    for m_name in ["Shrinkage_LDA", "Centroid_Mahal"]:
        sub = df[df["method"] == m_name].pivot(index="subject", columns="task", values="roc_auc")
        if {"1_Pooled_MI_vs_Rest", "2_Left_MI_vs_Rest", "3_Right_MI_vs_Rest"}.issubset(sub.columns):
            sub["Best_Side_vs_Rest"] = sub[["2_Left_MI_vs_Rest", "3_Right_MI_vs_Rest"]].max(axis=1)
            sub["Gain_vs_Pooled"] = sub["Best_Side_vs_Rest"] - sub["1_Pooled_MI_vs_Rest"]
            print(f"\n--- Per-subject AUC ({m_name}) ---")
            print(sub[["1_Pooled_MI_vs_Rest", "2_Left_MI_vs_Rest", "3_Right_MI_vs_Rest", "Best_Side_vs_Rest", "Gain_vs_Pooled"]].round(3))
            print(f"Mean Best-Side AUC: {sub['Best_Side_vs_Rest'].mean():.3f} vs Pooled: {sub['1_Pooled_MI_vs_Rest'].mean():.3f} (Mean Gain: {sub['Gain_vs_Pooled'].mean():+.3f})")

    print(f"\nDone in {time.time() - t0:.1f}s.")
