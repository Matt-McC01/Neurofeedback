"""
Per-participant MI vs. Rest separation inside the 67-dataset universal 3D ROI-Grid
latent space (32-D) on both `mind` (10 healthy participants, 49 ch) and
`stroke_bci` (6 participants, 28 ch).
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, silhouette_score
from huggingface_hub import hf_hub_download

from build_67dataset_pool import CACHE_PATH
from train_universal_67ds_spaces import train_method_a, encode_method_a, prepare_universal_inputs
from preprocessing import load_mind_shard
from virtual_space_benchmark import extract_dataset_car, ShrinkageLDASpace, cohens_d
from test_left_right_mi import load_stroke_bci_shard

pool = np.load(CACHE_PATH, allow_pickle=False)
mod_a, _, _ = train_method_a(pool["roi_waves"].astype(np.float32), pool["roi_masks"].astype(np.float32), steps=600)

# 1. Healthy `mind` (49 ch)
recs_m, chs_m, xyz_m = load_mind_shard(0)
dm = extract_dataset_car(recs_m)
rw_m, _, _, _ = prepare_universal_inputs(dm["Xo"], dm["Xr"], xyz_m)
Z_m = encode_method_a(mod_a, rw_m)

print("=== PER-PARTICIPANT: 67-Dataset 3D ROI-Grid Latent Space (32-D) on `mind` (Healthy, 49 ch) ===")
print(f"{'Subject':8s} | {'Within-Sess AUC':>15s} | {'Within-Sess d':>13s} | {'Cross-Run AUC':>13s} | {'2D Sil':>7s}")
for s in sorted(np.unique(dm["subjs"])):
    ws_a, ws_d, ws_s = [], [], []
    for rid in sorted(np.unique(dm["runs"][dm["subjs"] == s])):
        rm = dm["runs"] == rid
        kr = dm["kinds"][rm]
        if "rest_open" not in kr or "rest_closed" not in kr:
            continue
        ir = np.where(rm)[0]
        mi_i = ir[dm["y"][ir] == 1]
        mid = len(mi_i) // 2
        tr = np.concatenate([ir[kr == "rest_open"], mi_i[:mid]])
        te = np.concatenate([ir[kr == "rest_closed"], mi_i[mid:]])
        mdl = ShrinkageLDASpace().fit(Z_m[tr], dm["y"][tr])
        z2d, sc = mdl.transform(Z_m[te])
        ws_a.append(roc_auc_score(dm["y"][te], sc))
        ws_d.append(cohens_d(sc, dm["y"][te]))
        ws_s.append(silhouette_score(z2d, dm["y"][te]))
    sm = dm["subjs"] == s
    s_runs = sorted(np.unique(dm["runs"][sm]))
    tr = sm & (dm["runs"] != s_runs[-1])
    te = sm & (dm["runs"] == s_runs[-1])
    mdl = ShrinkageLDASpace().fit(Z_m[tr], dm["y"][tr])
    _, sc_cr = mdl.transform(Z_m[te])
    cr_a = roc_auc_score(dm["y"][te], sc_cr)
    print(f"{s:8s} | {np.mean(ws_a):15.3f} | {np.mean(ws_d):+13.3f} | {cr_a:13.3f} | {np.mean(ws_s):+7.3f}")

# 2. Bilateral `stroke_bci` (28 ch)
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

sl = slice(None, None, 3)
rw_s, _, _, _ = prepare_universal_inputs(np.stack(Xo_s)[sl], np.stack(Xr_s)[sl], xyz_s)
Z_s = encode_method_a(mod_a, rw_s)
y_s, subj_s, run_s = np.array(y_s)[sl], np.array(subj_s)[sl], np.array(run_s)[sl]

print("\n=== PER-PARTICIPANT: 67-Dataset 3D ROI-Grid Latent Space (32-D) on `stroke_bci` (28 ch) ===")
print(f"{'Subject':10s} | {'Pooled AUC':>10s} | {'Left AUC':>8s} | {'Right AUC':>9s} | {'Best-Side AUC':>13s} | {'Best-Side d':>11s}")
for s in sorted(np.unique(subj_s)):
    s_runs = sorted(np.unique(run_s[subj_s == s]))
    cut = max(1, int(round(0.7 * len(s_runs))))
    tr_r, te_r = s_runs[:cut], s_runs[cut:]
    out = {}
    for tk, pos in [("pooled", [1, 2]), ("left", [1]), ("right", [2])]:
        sm = (subj_s == s) & np.isin(y_s, pos + [0])
        tr, te = sm & np.isin(run_s, tr_r), sm & np.isin(run_s, te_r)
        yt_tr, yt_te = np.isin(y_s[tr], pos).astype(int), np.isin(y_s[te], pos).astype(int)
        mdl = ShrinkageLDASpace().fit(Z_s[tr], yt_tr)
        _, sc = mdl.transform(Z_s[te])
        out[tk] = (roc_auc_score(yt_te, sc), cohens_d(sc, yt_te))
    best_a, best_d = out["left"] if out["left"][0] >= out["right"][0] else out["right"]
    print(f"{s:10s} | {out['pooled'][0]:10.3f} | {out['left'][0]:8.3f} | {out['right'][0]:9.3f} | {best_a:13.3f} | {best_d:+11.3f}")
