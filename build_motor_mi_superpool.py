"""
Builds the Expanded Multi-Dataset Motor-Imagery Superpool (saved outside OneDrive at
`~/.cache/motor_mi_superpool.npz`) combining:
  1. `stroke_bci` ALL 2 shards (15 stroke patients, 237 runs, 28 ch) — labeled Rest / Left MI / Right MI
  2. `mind` Shards 0 & 1 (20 healthy participants, 60 runs, 49 ch) — labeled Rest / MI
  3. `finemi` Shard 0 (18 healthy participants, 24 ch, unlabeled MI+Rest pretraining windows)
  4. `hefmi_ich` Shard 0 (ICH + healthy MI, 90 ch, unlabeled MI+Rest pretraining windows)

Every window is cleaned (0.01-0.12 Hz bandpass + CAR median subtraction + local baseline)
and projected onto the canonical 24-ROI bilateral 3D cortical grid so all 4 datasets
(24 ch, 28 ch, 49 ch, 90 ch) live in one unified anatomical space.
"""

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, resample
from huggingface_hub import hf_hub_download

from build_67dataset_pool import project_to_roi_grid, TARGET_T, HTTPRangeFile

SUPERPOOL_PATH = os.path.join(os.path.expanduser("~"), ".cache", "motor_mi_superpool.npz")
MI_EVENTS_MIND = {"mi_l2r", "mi_t2b", "mi_ul2lr", "mi_ur2ll"}
REST_EVENTS_MIND = {"rest_open", "rest_closed"}


def clean_car(hbo: np.ndarray, hbr: np.ndarray, sf: float):
    hbo = np.nan_to_num(hbo.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    hbr = np.nan_to_num(hbr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nyq = 0.5 * sf
    sos = butter(4, [0.01 / nyq, min(0.12, nyq * 0.85) / nyq], btype="bandpass", output="sos")
    ho = sosfiltfilt(sos, hbo, axis=-1).astype(np.float32)
    hr = sosfiltfilt(sos, hbr, axis=-1).astype(np.float32)
    ho = (ho - ho.mean(axis=-1, keepdims=True)) / (ho.std(axis=-1, keepdims=True) + 1e-6)
    hr = (hr - hr.mean(axis=-1, keepdims=True)) / (hr.std(axis=-1, keepdims=True) + 1e-6)
    ho = ho - np.median(ho, axis=0, keepdims=True)
    hr = hr - np.median(hr, axis=0, keepdims=True)
    return ho, hr


def collect_stroke_bci_all():
    """Load BOTH shards (0000 & 0001) of `stroke_bci` -> all 15 patients."""
    rw_l, rm_l, y_l, ds_l, sub_l, run_l = [], [], [], [], [], []
    # Labels: 0 = Rest, 1 = Left MI, 2 = Right MI
    lmap = {"Rest": 0, "Left imaging": 1, "Right imaging": 2}

    for shard in (0, 1):
        print(f"  Loading stroke_bci shard {shard}...", flush=True)
        p = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename=f"data/stroke_bci/{shard:04d}.parquet", repo_type="dataset")
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            row = pf.read_row_group(
                rg, columns=["recording_id", "subject_id", "sfreq", "hbo", "hbr", "channel_xyz", "events"]
            ).slice(0, 1).to_pydict()
            sf = float(row["sfreq"][0])
            ho, hr = clean_car(np.array(row["hbo"][0], dtype=np.float32), np.array(row["hbr"][0], dtype=np.float32), sf)
            xyz = np.array(row["channel_xyz"][0], dtype=np.float32)
            ns = ho.shape[-1]
            evs = sorted(row["events"][0], key=lambda e: float(e["onset"]))
            # Keep every 2nd event to stay compact & balanced (~10,000+ clean windows across all 15 subjects)
            for idx, e in enumerate(evs):
                if idx % 2 != 0:
                    continue
                en = e["name"]
                if en not in lmap:
                    continue
                on = float(e["onset"])
                s0, s1 = int(round((on + 2.0) * sf)), int(round((on + 10.0) * sf))
                b0, b1 = int(round((on - 2.0) * sf)), int(round(on * sf))
                if b0 < 0 or s1 > ns:
                    continue
                so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
                sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
                if so.shape[-1] != TARGET_T:
                    so = resample(so, TARGET_T, axis=-1).astype(np.float32)
                    sr = resample(sr, TARGET_T, axis=-1).astype(np.float32)
                rw, rm = project_to_roi_grid(so, sr, xyz)
                rw_l.append(rw); rm_l.append(rm); y_l.append(lmap[en])
                ds_l.append("stroke_bci"); sub_l.append(row["subject_id"][0]); run_l.append(row["recording_id"][0])

    print(f"  stroke_bci total: {len(y_l)} windows across {len(set(sub_l))} patients.", flush=True)
    return rw_l, rm_l, y_l, ds_l, sub_l, run_l


def collect_mind_shards(shards=(0, 1)):
    """Load Shards 0 & 1 of `mind` -> 20 healthy participants, 60 runs."""
    rw_l, rm_l, y_l, ds_l, sub_l, run_l = [], [], [], [], [], []
    for shard in shards:
        print(f"  Loading mind shard {shard}...", flush=True)
        p = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename=f"data/mind/{shard:04d}.parquet", repo_type="dataset")
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            row = pf.read_row_group(
                rg, columns=["recording_id", "subject_id", "sfreq", "hbo", "hbr", "channel_xyz", "events"]
            ).slice(0, 1).to_pydict()
            sf = float(row["sfreq"][0])
            ho, hr = clean_car(np.array(row["hbo"][0], dtype=np.float32), np.array(row["hbr"][0], dtype=np.float32), sf)
            xyz = np.array(row["channel_xyz"][0], dtype=np.float32)
            ns = ho.shape[-1]
            win_len, base_len = int(round(10.0 * sf)), int(round(3.0 * sf))
            evs = sorted(row["events"][0], key=lambda e: float(e["onset"]))

            for idx, e in enumerate(evs):
                en, on = e["name"], float(e["onset"])
                nxt = float(evs[idx + 1]["onset"]) if idx + 1 < len(evs) else ns / sf
                grabs = []
                if en in MI_EVENTS_MIND:
                    grabs.append((on + 4.0, 1))
                elif en in REST_EVENTS_MIND:
                    t = on + 6.0
                    while t + 10.0 <= min(nxt - 2.0, on + 86.0):
                        grabs.append((t, 0))
                        t += 4.0
                for t0, lbl in grabs:
                    s0, s1 = int(round(t0 * sf)), int(round(t0 * sf)) + win_len
                    b0, b1 = s0 - base_len, s0
                    if b0 < 0 or s1 > ns:
                        continue
                    so = ho[:, s0:s1] - ho[:, b0:b1].mean(-1, keepdims=True)
                    sr = hr[:, s0:s1] - hr[:, b0:b1].mean(-1, keepdims=True)
                    if so.shape[-1] != TARGET_T:
                        so = resample(so, TARGET_T, axis=-1).astype(np.float32)
                        sr = resample(sr, TARGET_T, axis=-1).astype(np.float32)
                    rw, rm = project_to_roi_grid(so, sr, xyz)
                    rw_l.append(rw); rm_l.append(rm); y_l.append(lbl)
                    ds_l.append("mind"); sub_l.append(row["subject_id"][0]); run_l.append(row["recording_id"][0])

    print(f"  mind total: {len(y_l)} windows across {len(set(sub_l))} healthy participants.", flush=True)
    return rw_l, rm_l, y_l, ds_l, sub_l, run_l


def collect_unlabeled_mi_dataset(ds_name: str, max_recs: int = 20, win_per_rec: int = 24):
    """Stream unlabeled Motor Imagery windows via HTTP Range from `finemi` or `hefmi_ich`."""
    print(f"  Streaming {ds_name} (up to {max_recs} recordings)...", flush=True)
    url = f"https://huggingface.co/datasets/sposso22/fnirs-datasets/resolve/main/data/{ds_name}/0000.parquet"
    rw_l, rm_l, y_l, ds_l, sub_l, run_l = [], [], [], [], [], []
    hf = HTTPRangeFile(url)
    pf = pq.ParquetFile(hf)
    n_rg = min(max_recs, pf.num_row_groups)
    rg_indices = sorted(set(np.linspace(0, pf.num_row_groups - 1, n_rg, dtype=int).tolist()))
    for rg in rg_indices:
        row = pf.read_row_group(rg, columns=["recording_id", "subject_id", "sfreq", "hbo", "hbr", "channel_xyz"]).slice(0, 1).to_pydict()
        sf = float(row["sfreq"][0])
        ho, hr = clean_car(np.array(row["hbo"][0], dtype=np.float32), np.array(row["hbr"][0], dtype=np.float32), sf)
        xyz = np.array(row["channel_xyz"][0], dtype=np.float32)
        ns = ho.shape[-1]
        win_len = int(round(10.0 * sf))
        if ns < win_len + int(4 * sf):
            continue
        starts = np.linspace(int(2 * sf), ns - win_len - 1, win_per_rec, dtype=int)
        for s0 in sorted(set(starts.tolist())):
            so = ho[:, s0 : s0 + win_len]
            sr = hr[:, s0 : s0 + win_len]
            if so.shape[-1] != TARGET_T:
                so = resample(so, TARGET_T, axis=-1).astype(np.float32)
                sr = resample(sr, TARGET_T, axis=-1).astype(np.float32)
            so = so - so[:, :11].mean(-1, keepdims=True)
            sr = sr - sr[:, :11].mean(-1, keepdims=True)
            rw, rm = project_to_roi_grid(so, sr, xyz)
            rw_l.append(rw); rm_l.append(rm); y_l.append(-1)  # -1 = unlabeled SSL only
            ds_l.append(ds_name); sub_l.append(row["subject_id"][0]); run_l.append(row["recording_id"][0])
    print(f"  {ds_name} total: {len(y_l)} unlabeled windows ({hf.bytes_read/1e6:.1f} MB streamed).", flush=True)
    return rw_l, rm_l, y_l, ds_l, sub_l, run_l


def main():
    t0 = time.time()
    print("Building Expanded Multi-Dataset Motor-MI Superpool...", flush=True)
    parts = [
        collect_stroke_bci_all(),
        collect_mind_shards((0, 1)),
        collect_unlabeled_mi_dataset("finemi", max_recs=24, win_per_rec=25),
        collect_unlabeled_mi_dataset("hefmi_ich", max_recs=20, win_per_rec=25),
    ]
    rw = np.concatenate([np.stack(p[0], axis=0) for p in parts], axis=0).astype(np.float16)
    rm = np.concatenate([np.stack(p[1], axis=0) for p in parts], axis=0).astype(np.float16)
    y = np.concatenate([np.array(p[2], dtype=np.int8) for p in parts], axis=0)
    ds = np.concatenate([np.array(p[3]) for p in parts], axis=0)
    sub = np.concatenate([np.array(p[4]) for p in parts], axis=0)
    run = np.concatenate([np.array(p[5]) for p in parts], axis=0)

    np.savez_compressed(SUPERPOOL_PATH, roi_waves=rw, roi_masks=rm, y=y, dataset=ds, subject=sub, run=run)
    print(f"\nDONE! Saved {SUPERPOOL_PATH} ({os.path.getsize(SUPERPOOL_PATH)/1e6:.1f} MB) in {time.time()-t0:.1f}s.")
    print(f"Total windows: {len(y)} | stroke_bci={(ds=='stroke_bci').sum()}, mind={(ds=='mind').sum()}, finemi={(ds=='finemi').sum()}, hefmi_ich={(ds=='hefmi_ich').sum()}")


if __name__ == "__main__":
    main()
