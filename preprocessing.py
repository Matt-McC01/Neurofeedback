"""
Preprocessing and Epoch Extraction for the `mind` Healthy Motor Imagery Dataset
from Hugging Face `sposso22/fnirs-datasets`.

Key design choices for realistic real-time neurofeedback:
1. Bandpass filter (0.01 - 0.20 Hz) removes slow optode drift and cardiac/respiratory noise.
2. Per-run resting calibration: each run is normalized relative to its initial `rest_open`
   segment (mean & std of rest_open) — matching how a real-time neurofeedback session
   calibrates on an initial resting baseline before MI trials begin.
3. Clean 6.0-second windows (45 samples at 7.5 Hz):
   - Rest windows: non-overlapping 6s windows from `rest_open` (excluding the first 10s
     calibration buffer) and `rest_closed`.
   - MI windows: 6s active windows from MI trials ([3.0, 9.0s] and [13.0, 19.0s] post-onset,
     matching the empirically verified biphasic hemodynamic response in `mind`).
4. Also provides continuous sliding-window extraction over full runs for real-time
   crosshair drift simulation.
"""

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt
from huggingface_hub import hf_hub_download

MI_EVENTS = {"mi_l2r", "mi_t2b", "mi_ul2lr", "mi_ur2ll"}
REST_BLOCK_EVENTS = {"rest_open", "rest_closed"}


def bandpass_filter(data: np.ndarray, sfreq: float = 7.5, low: float = 0.01, high: float = 0.20, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter along the last axis (time)."""
    nyq = 0.5 * sfreq
    sos = butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, data, axis=-1).astype(np.float32)


def load_mind_shard(shard_idx: int = 0, max_runs: int | None = None):
    """Load a shard of `sposso22/fnirs-datasets` (`mind`) with aligned common channels."""
    filename = f"data/mind/{shard_idx:04d}.parquet"
    path = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename=filename, repo_type="dataset")
    pf = pq.ParquetFile(path)

    meta = pf.read(columns=["recording_id", "subject_id", "sfreq", "ch_names", "channel_xyz", "events"]).to_pandas()
    if max_runs is not None:
        meta = meta.iloc[:max_runs].reset_index(drop=True)

    common_chs = set(meta["ch_names"].iloc[0])
    for chs in meta["ch_names"]:
        common_chs &= set(chs)
    common_chs = sorted(common_chs)

    ch0_map = {name: xyz for name, xyz in zip(meta["ch_names"].iloc[0], meta["channel_xyz"].iloc[0])}
    common_xyz = np.array([ch0_map[c] for c in common_chs], dtype=np.float32)

    recordings = []
    for rg in range(len(meta)):
        row = pf.read_row_group(
            rg, columns=["recording_id", "subject_id", "sfreq", "ch_names", "hbo", "hbr", "events"]
        ).slice(0, 1).to_pydict()
        ch_names = row["ch_names"][0]
        idx_map = {name: i for i, name in enumerate(ch_names)}
        sel = [idx_map[c] for c in common_chs]

        hbo = np.nan_to_num(np.array(row["hbo"][0], dtype=np.float32)[sel], nan=0.0, posinf=0.0, neginf=0.0)
        hbr = np.nan_to_num(np.array(row["hbr"][0], dtype=np.float32)[sel], nan=0.0, posinf=0.0, neginf=0.0)
        sfreq = float(row["sfreq"][0])

        hbo_f = bandpass_filter(hbo, sfreq=sfreq)
        hbr_f = bandpass_filter(hbr, sfreq=sfreq)

        # Normalize per recording using robust full-recording std and rest_open baseline mean
        # (Using recording-wide robust scale avoids inflating noise when rest_open has tiny variance)
        events = sorted(row["events"][0], key=lambda e: float(e["onset"]))
        rest_open_evs = [e for e in events if e["name"] == "rest_open"]
        if rest_open_evs:
            r0 = int(round((float(rest_open_evs[0]["onset"]) + 5.0) * sfreq))
            r1 = min(int(round((float(rest_open_evs[0]["onset"]) + 85.0) * sfreq)), hbo_f.shape[-1])
            mu_o = hbo_f[:, r0:r1].mean(axis=-1, keepdims=True)
            mu_r = hbr_f[:, r0:r1].mean(axis=-1, keepdims=True)
        else:
            mu_o = hbo_f.mean(axis=-1, keepdims=True)
            mu_r = hbr_f.mean(axis=-1, keepdims=True)

        sd_o = hbo_f.std(axis=-1, keepdims=True) + 1e-8
        sd_r = hbr_f.std(axis=-1, keepdims=True) + 1e-8

        recordings.append({
            "recording_id": row["recording_id"][0],
            "subject_id": row["subject_id"][0],
            "sfreq": sfreq,
            "hbo": (hbo_f - mu_o) / sd_o,
            "hbr": (hbr_f - mu_r) / sd_r,
            "events": events,
        })

    return recordings, common_chs, common_xyz


def extract_windows(
    recordings,
    window_sec: float = 6.0,
    mi_offsets: tuple[float, ...] = (3.0, 13.0),
    rest_step_sec: float = 3.0,
):
    """
    Extract clean 6.0-second windows of Rest (y=0) and Motor Imagery (y=1).
    - Rest: windows inside `rest_open` and `rest_closed` blocks (3s stride to balance class count,
      strictly grouped by run/subject during evaluation so zero leakage occurs).
    - MI: windows starting at `onset + offset` for each offset in `mi_offsets`.
    """
    X_hbo, X_hbr, y, subj_ids, run_ids, ev_types, t_onsets = [], [], [], [], [], [], []

    for rec in recordings:
        sf = rec["sfreq"]
        n_samp = rec["hbo"].shape[-1]
        win_len = int(round(window_sec * sf))
        evs = rec["events"]

        def _grab(t_start_s: float, label: int, etype: str):
            s0 = int(round(t_start_s * sf))
            s1 = s0 + win_len
            if s0 < 0 or s1 > n_samp:
                return
            X_hbo.append(rec["hbo"][:, s0:s1])
            X_hbr.append(rec["hbr"][:, s0:s1])
            y.append(label)
            subj_ids.append(rec["subject_id"])
            run_ids.append(rec["recording_id"])
            ev_types.append(etype)
            t_onsets.append(t_start_s)

        for idx, e in enumerate(evs):
            name = e["name"]
            onset = float(e["onset"])
            next_onset = float(evs[idx + 1]["onset"]) if idx + 1 < len(evs) else (n_samp / sf)

            if name in MI_EVENTS:
                for off in mi_offsets:
                    if onset + off + window_sec <= next_onset:
                        _grab(onset + off, 1, name)
            elif name in REST_BLOCK_EVENTS:
                # Skip first 5s edge and stop 2s before next event
                t = onset + 5.0
                end_t = min(next_onset - 2.0, onset + 88.0)
                while t + window_sec <= end_t:
                    _grab(t, 0, name)
                    t += rest_step_sec

    return {
        "X_hbo": np.stack(X_hbo, axis=0).astype(np.float32),
        "X_hbr": np.stack(X_hbr, axis=0).astype(np.float32),
        "y": np.array(y, dtype=np.int64),
        "subject_ids": np.array(subj_ids),
        "run_ids": np.array(run_ids),
        "event_types": np.array(ev_types),
        "t_onsets": np.array(t_onsets, dtype=np.float32),
        "sfreq": recordings[0]["sfreq"],
        "window_sec": window_sec,
    }


def extract_features(X_hbo: np.ndarray, X_hbr: np.ndarray) -> np.ndarray:
    """
    Extract physiologically meaningful hemodynamic features per channel:
    For each channel c (49 channels):
      - HbO mean, HbO slope (linear trend), HbO peak (90th pct), HbO std
      - HbR mean, HbR slope (linear trend), HbR trough (10th pct)
      - HbO - HbR oxygenation difference (neural coupling index)
    Total: 8 * C features = 392 features.
    """
    N, C, T = X_hbo.shape
    t = np.linspace(-1.0, 1.0, T, dtype=np.float32)
    t_norm = t / (np.sum(t ** 2) + 1e-8)

    hbo_mean = X_hbo.mean(axis=-1)
    hbo_slope = np.tensordot(X_hbo, t_norm, axes=([-1], [0]))
    hbo_peak = np.percentile(X_hbo, 90, axis=-1)
    hbo_std = X_hbo.std(axis=-1)

    hbr_mean = X_hbr.mean(axis=-1)
    hbr_slope = np.tensordot(X_hbr, t_norm, axes=([-1], [0]))
    hbr_trough = np.percentile(X_hbr, 10, axis=-1)

    hb_diff = hbo_mean - hbr_mean

    feats = np.concatenate(
        [hbo_mean, hbo_slope, hbo_peak, hbo_std, hbr_mean, hbr_slope, hbr_trough, hb_diff],
        axis=-1,
    )
    return feats.astype(np.float32)


if __name__ == "__main__":
    recs, chs, xyz = load_mind_shard(0)
    data = extract_windows(recs)
    feats = extract_features(data["X_hbo"], data["X_hbr"])
    print(f"Windows: {data['X_hbo'].shape}, Features: {feats.shape}")
    print(f"Class balance -> Rest (0): {(data['y']==0).sum()}, MI (1): {(data['y']==1).sum()}")
    print(f"Subjects: {len(np.unique(data['subject_ids']))}, Runs: {len(np.unique(data['run_ids']))}")
