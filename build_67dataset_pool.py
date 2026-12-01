"""
Streams representative 10-second fNIRS windows from ALL 67 datasets in Hugging Face
`sposso22/fnirs-datasets` using HTTP Range requests (reading only needed columns and
2 row groups per dataset — downloading ~1-3 MB per dataset instead of ~28 GB!).

Builds BOTH universal channel representations for every window:
  1. Method A (3D ROI-Grid): Projects arbitrary channel counts (15 to 511 ch) onto a
     canonical 24-ROI bilateral 3D cortical grid via Gaussian RBF weighting (sigma=25mm).
  2. Method B (Spatial-Coordinate Tokens): Keeps native per-channel (HbO, HbR) waveforms
     + exact 3D (x, y, z) coordinates (up to MAX_CH=48 spatially stratified channels + mask).

Saves the compact pretraining pool OUTSIDE OneDrive at:
  ~/.cache/neurofeedback_67ds_pool.npz
"""

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import io
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
import pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, resample
from huggingface_hub import hf_hub_download

CACHE_PATH = os.path.join(os.path.expanduser("~"), ".cache", "neurofeedback_67ds_pool.npz")
MAX_CH = 48
TARGET_T = 75   # 10.0 seconds at 7.5 Hz
TARGET_SF = 7.5

# Canonical 24-ROI bilateral 3D cortical scalp grid (meters, matching sposso22/fnirs-datasets head frame)
# 12 symmetric pairs: Left (X < 0) and Right (X > 0) across Prefrontal, Premotor, M1/SM1, Parietal, Temporal, Occipital
_RIGHT_ROIS = np.array([
    [0.025,  0.075, 0.020],  # R-PFC medial
    [0.055,  0.055, 0.015],  # R-PFC lateral
    [0.025,  0.035, 0.068],  # R-SMA / dorsal premotor
    [0.058,  0.025, 0.052],  # R-PMC lateral
    [0.032,  0.000, 0.082],  # R-M1 medial (leg/trunk)
    [0.062, -0.005, 0.060],  # R-M1 lateral (hand knob!)
    [0.075, -0.005, 0.025],  # R-S1 / ventral sensorimotor
    [0.035, -0.040, 0.075],  # R-SPL (superior parietal)
    [0.065, -0.045, 0.045],  # R-IPL (inferior parietal)
    [0.078, -0.025, -0.005], # R-Temporal anterior
    [0.070, -0.060, 0.005],  # R-Temporal posterior
    [0.030, -0.082, 0.025],  # R-Occipital / visual
], dtype=np.float32)

_LEFT_ROIS = _RIGHT_ROIS.copy()
_LEFT_ROIS[:, 0] *= -1.0
CANONICAL_24_ROIS = np.vstack([_LEFT_ROIS, _RIGHT_ROIS])  # (24, 3)


def project_to_roi_grid(hbo: np.ndarray, hbr: np.ndarray, xyz: np.ndarray, sigma: float = 0.028):
    """
    Project (C, T) HbO & HbR with 3D channel coordinates `xyz` (C, 3) onto
    the canonical 24-ROI 3D cortical grid using Gaussian RBF interpolation.
    Returns:
      roi_wave: (48, T) [24 HbO, 24 HbR]
      roi_mask: (24,) float32 in [0, 1] indicating local channel coverage
    """
    # Normalize xyz scale if a dataset stored coordinates in mm instead of m
    xyz = np.nan_to_num(xyz.astype(np.float32), nan=0.0)
    max_norm = float(np.max(np.linalg.norm(xyz, axis=-1)) + 1e-8)
    if max_norm > 1.0:  # likely mm -> convert to meters
        xyz = xyz / 1000.0

    # Pairwise squared distances: (24, C)
    diff = CANONICAL_24_ROIS[:, None, :] - xyz[None, :, :]
    d2 = np.sum(diff ** 2, axis=-1)
    W = np.exp(-d2 / (2.0 * sigma ** 2))  # (24, C)

    # Coverage indicator: max kernel weight per ROI (> 0.15 means a channel is within ~55mm)
    coverage = (W.max(axis=1) > 0.12).astype(np.float32)
    W_sum = W.sum(axis=1, keepdims=True)
    W_norm = np.where(W_sum > 1e-6, W / (W_sum + 1e-8), 0.0)
    W_norm = W_norm * coverage[:, None]

    roi_o = W_norm @ hbo  # (24, T)
    roi_r = W_norm @ hbr  # (24, T)
    return np.vstack([roi_o, roi_r]).astype(np.float32), coverage


def pack_channel_tokens(hbo: np.ndarray, hbr: np.ndarray, xyz: np.ndarray, max_ch: int = MAX_CH):
    """
    Pack variable-channel (C, T) HbO/HbR + (C, 3) xyz into fixed-size token arrays
    of length `max_ch` for the Spatial-Coordinate Transformer.
    If C > max_ch, uses deterministic farthest-point spatial subsampling to preserve coverage.
    """
    C, T = hbo.shape
    xyz = np.nan_to_num(xyz.astype(np.float32), nan=0.0)
    if float(np.max(np.linalg.norm(xyz, axis=-1)) + 1e-8) > 1.0:
        xyz = xyz / 1000.0

    if C > max_ch:
        # Farthest-point sampling in 3D coordinate space
        sel = [0]
        min_d2 = np.sum((xyz - xyz[0]) ** 2, axis=-1)
        for _ in range(max_ch - 1):
            nxt = int(np.argmax(min_d2))
            sel.append(nxt)
            d2 = np.sum((xyz - xyz[nxt]) ** 2, axis=-1)
            min_d2 = np.minimum(min_d2, d2)
        sel = np.array(sel, dtype=np.int64)
        hbo, hbr, xyz = hbo[sel], hbr[sel], xyz[sel]
        C = max_ch

    tok_wave = np.zeros((max_ch, 2, T), dtype=np.float32)
    tok_xyz = np.zeros((max_ch, 3), dtype=np.float32)
    pad_mask = np.ones((max_ch,), dtype=bool)  # True = padded (ignored by attention)

    tok_wave[:C, 0, :] = hbo
    tok_wave[:C, 1, :] = hbr
    tok_xyz[:C, :] = xyz
    pad_mask[:C] = False
    return tok_wave, tok_xyz, pad_mask


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable HTTP Range reader for streaming Parquet row groups."""
    def __init__(self, url: str):
        self.sess = requests.Session()
        r = self.sess.head(url, allow_redirects=True, timeout=20)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.bytes_read = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1):
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if (n is None or n < 0) else min(self.size - 1, self.pos + n - 1)
        r = self.sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=40)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        self.bytes_read += len(data)
        return data


def clean_signal(hbo: np.ndarray, hbr: np.ndarray, sf: float):
    hbo = np.nan_to_num(hbo.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    hbr = np.nan_to_num(hbr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nyq = 0.5 * sf
    hi = min(0.12, nyq * 0.85)
    lo = min(0.01, hi * 0.25)
    if hbo.shape[-1] > 40:
        sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        hbo = sosfiltfilt(sos, hbo, axis=-1).astype(np.float32)
        hbr = sosfiltfilt(sos, hbr, axis=-1).astype(np.float32)
    hbo = (hbo - hbo.mean(axis=-1, keepdims=True)) / (hbo.std(axis=-1, keepdims=True) + 1e-6)
    hbr = (hbr - hbr.mean(axis=-1, keepdims=True)) / (hbr.std(axis=-1, keepdims=True) + 1e-6)
    # CAR median subtraction removes global scalp oscillations
    hbo = hbo - np.median(hbo, axis=0, keepdims=True)
    hbr = hbr - np.median(hbr, axis=0, keepdims=True)
    return hbo, hbr


def fetch_dataset_windows(ds_name: str, n_row_groups: int = 2, windows_per_rec: int = 12):
    """Stream up to `n_row_groups` recordings from `data/<ds_name>/0000.parquet`."""
    url = f"https://huggingface.co/datasets/sposso22/fnirs-datasets/resolve/main/data/{ds_name}/0000.parquet"
    roi_waves, roi_masks, tok_waves, tok_xyzs, pad_masks, ds_labels = [], [], [], [], [], []
    bytes_dl = 0
    try:
        hf = HTTPRangeFile(url)
        pf = pq.ParquetFile(hf)
        n_rg = min(n_row_groups, pf.num_row_groups)
        # Pick evenly spaced row groups (different subjects!)
        rg_indices = sorted(set(np.linspace(0, pf.num_row_groups - 1, n_rg, dtype=int).tolist()))
        cols = ["sfreq", "hbo", "hbr", "channel_xyz"]

        for rg in rg_indices:
            row = pf.read_row_group(rg, columns=cols).slice(0, 1).to_pydict()
            sf = float(row["sfreq"][0])
            hbo = np.array(row["hbo"][0], dtype=np.float32)
            hbr = np.array(row["hbr"][0], dtype=np.float32)
            xyz = np.array(row["channel_xyz"][0], dtype=np.float32)
            if hbo.ndim != 2 or hbo.shape[0] < 4 or hbo.shape[1] < int(12 * sf):
                continue

            hbo, hbr = clean_signal(hbo, hbr, sf)
            win_samp = int(round(10.0 * sf))
            n_samp = hbo.shape[1]
            # Evenly sample non-overlapping 10s windows across the recording
            starts = np.linspace(int(2 * sf), max(int(2 * sf), n_samp - win_samp - 1), windows_per_rec, dtype=int)
            starts = sorted(set(starts.tolist()))

            for s0 in starts:
                s1 = s0 + win_samp
                if s1 > n_samp:
                    continue
                so = hbo[:, s0:s1]
                sr = hbr[:, s0:s1]
                if so.shape[1] != TARGET_T:
                    so = resample(so, TARGET_T, axis=-1).astype(np.float32)
                    sr = resample(sr, TARGET_T, axis=-1).astype(np.float32)
                # Window-level baseline zeroing (first 1.5s)
                so = so - so[:, :11].mean(axis=-1, keepdims=True)
                sr = sr - sr[:, :11].mean(axis=-1, keepdims=True)

                rw, rm = project_to_roi_grid(so, sr, xyz)
                tw, tx, pm = pack_channel_tokens(so, sr, xyz)
                roi_waves.append(rw)
                roi_masks.append(rm)
                tok_waves.append(tw)
                tok_xyzs.append(tx)
                pad_masks.append(pm)
                ds_labels.append(ds_name)

        bytes_dl = hf.bytes_read
        return ds_name, True, len(roi_waves), bytes_dl, (roi_waves, roi_masks, tok_waves, tok_xyzs, pad_masks, ds_labels)
    except Exception as e:
        return ds_name, False, 0, bytes_dl, str(e)


def build_pool():
    t0 = time.time()
    p_meta = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="meta/datasets.parquet", repo_type="dataset")
    df_meta = pd.read_parquet(p_meta)
    all_ds = sorted(df_meta["name"].tolist())
    print(f"Streaming 10s windows from ALL {len(all_ds)} datasets in sposso22/fnirs-datasets...", flush=True)

    all_rw, all_rm, all_tw, all_tx, all_pm, all_ds_lbl = [], [], [], [], [], []
    ok_count = 0
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_dataset_windows, ds, 2, 12): ds for ds in all_ds}
        for i, fut in enumerate(as_completed(futs), 1):
            ds_name, ok, n_win, b_dl, payload = fut.result()
            total_bytes += b_dl
            if ok and n_win > 0:
                ok_count += 1
                rw, rm, tw, tx, pm, dl = payload
                all_rw.extend(rw)
                all_rm.extend(rm)
                all_tw.extend(tw)
                all_tx.extend(tx)
                all_pm.extend(pm)
                all_ds_lbl.extend(dl)
                if i % 10 == 0 or i == len(all_ds):
                    print(f"  [{i:2d}/{len(all_ds)}] ok={ok_count}, total_windows={len(all_rw)}, downloaded={total_bytes/1e6:.1f} MB (latest: {ds_name} +{n_win})", flush=True)
            else:
                print(f"  [{i:2d}/{len(all_ds)}] WARN {ds_name}: {payload}", flush=True)

    np.savez_compressed(
        CACHE_PATH,
        roi_waves=np.stack(all_rw, axis=0).astype(np.float16),
        roi_masks=np.stack(all_rm, axis=0).astype(np.float16),
        tok_waves=np.stack(all_tw, axis=0).astype(np.float16),
        tok_xyzs=np.stack(all_tx, axis=0).astype(np.float16),
        pad_masks=np.stack(all_pm, axis=0),
        ds_names=np.array(all_ds_lbl),
    )
    print(f"\nDONE! Covered {ok_count}/{len(all_ds)} datasets, {len(all_rw)} windows, total downloaded={total_bytes/1e6:.1f} MB in {time.time()-t0:.1f}s.")
    print(f"Saved pool to {CACHE_PATH} ({os.path.getsize(CACHE_PATH)/1e6:.1f} MB)")


if __name__ == "__main__":
    build_pool()
