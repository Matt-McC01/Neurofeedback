"""
Trains and benchmarks TWO universal 67-dataset fNIRS latent spaces on all 67 datasets
from Hugging Face `sposso22/fnirs-datasets` (~/.cache/neurofeedback_67ds_pool.npz):

  Method A — Universal 3D Cortical ROI-Grid NIR2Vec (32-D latent space):
    Projects arbitrary channel counts (15 to 511 ch) onto a canonical 24-ROI bilateral
    3D cortical grid via Gaussian RBF weighting, then trains a masked-patch NIR2Vec
    autoencoder (masking only covered ROIs).

  Method B — Universal Spatial-Coordinate Transformer (32-D latent space):
    Treats each channel's (HbO, HbR) waveform as a token, adds a continuous 3D
    coordinate positional encoding MLP(x, y, z), and trains a 2-layer Transformer via
    masked-channel reconstruction across variable-length channel sets (15 to 511 ch).

Evaluates BOTH frozen universal 67-dataset encoders (plus random-init controls) on:
  1. Healthy `mind` (10 participants, 49 ch) — Within-Session, Cross-Run, Cross-Subject
  2. Bilateral `stroke_bci` (6 participants, 28 ch) — Pooled, Left MI, Right MI, Best-Side

Saves:
  - results/universal_67ds_benchmark.csv
  - figures/04_universal_67ds_latent_spaces.png
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import GroupKFold
from huggingface_hub import hf_hub_download
import matplotlib.pyplot as plt

from build_67dataset_pool import CACHE_PATH, project_to_roi_grid, pack_channel_tokens, TARGET_T
from preprocessing import load_mind_shard
from virtual_space_benchmark import extract_dataset_car, ShrinkageLDASpace, CentroidDistanceSpace
from test_left_right_mi import load_stroke_bci_shard, extract_lr_epochs

BASE_DIR = os.path.dirname(__file__)
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# METHOD A: Universal 3D ROI-Grid NIR2Vec (Masked-Patch Autoencoder)
# ==============================================================================
class TemporalMeans(nn.Module):
    def forward(self, x):
        return torch.stack([p.mean(-1) for p in torch.tensor_split(x, 3, dim=-1)], -1)


class ROIGridNIR2Vec(nn.Module):
    def __init__(self, n_rois: int = 24, seq_len: int = TARGET_T, latent_dim: int = 32):
        super().__init__()
        self.in_ch = 2 * n_rois
        self.seq_len = seq_len
        self.encoder = nn.Sequential(
            nn.Conv1d(self.in_ch, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            TemporalMeans(),
            nn.Flatten(),
            nn.Linear(96, latent_dim),
        )
        self.decoder = nn.Linear(latent_dim, self.in_ch * seq_len)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z).reshape(-1, self.in_ch, self.seq_len), z


def train_method_a(roi_waves: np.ndarray, roi_masks: np.ndarray, steps: int = 600, batch_size: int = 64, seed: int = 42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(roi_waves.astype(np.float32))
    M = torch.from_numpy(np.concatenate([roi_masks, roi_masks], axis=1).astype(np.float32))  # (N, 48)

    model_rand = ROIGridNIR2Vec().to(DEVICE).eval()
    model = ROIGridNIR2Vec().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 100)

    N, C, T = X.shape
    n_patches = T // 5
    model.train()
    for step in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        bx = X[idx].to(DEVICE)
        bm = M[idx].to(DEVICE)[:, :, None]  # (B, 48, 1)

        pos = torch.rand(batch_size, n_patches, generator=gen).argsort(1)[:, :5]
        pmask = torch.zeros(batch_size, n_patches, dtype=torch.bool)
        pmask.scatter_(1, pos, True)
        tmask = pmask.repeat_interleave(5, dim=1)[:, None, :].to(DEVICE).expand_as(bx)

        recon, _ = model(bx.masked_fill(tmask, 0.0))
        valid_mask = tmask.float() * bm
        loss = ((recon - bx).square() * valid_mask).sum() / (valid_mask.sum() + 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    return model, model_rand, float(loss.detach().cpu())


@torch.no_grad()
def encode_method_a(model, roi_waves: np.ndarray) -> np.ndarray:
    X = torch.from_numpy(roi_waves.astype(np.float32))
    outs = [model.encode(part.to(DEVICE)).cpu().numpy() for part in X.split(128)]
    return np.concatenate(outs, axis=0)


# ==============================================================================
# METHOD B: Universal Spatial-Coordinate Transformer (Variable-Channel Tokens)
# ==============================================================================
class SpatialCoordTransformer(nn.Module):
    def __init__(self, seq_len: int = TARGET_T, d_model: int = 32, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        # Shared per-channel waveform encoder: (2, T) -> d_model
        self.ch_enc = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            TemporalMeans(),
            nn.Flatten(),
            nn.Linear(48, d_model),
        )
        # Continuous 3D coordinate positional encoding: (x, y, z) -> d_model
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=64, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        # Attentive pooling to collapse variable-length channel set into 1 global latent vector
        self.pool_attn = nn.Linear(d_model, 1)
        # Masked-channel waveform reconstruction head
        self.ch_dec = nn.Linear(d_model, 2 * seq_len)

    def encode_tokens(self, tok_waves, tok_xyz, pad_mask, ch_mask=None):
        B, C, _, T = tok_waves.shape
        wf = self.ch_enc(tok_waves.reshape(B * C, 2, T)).reshape(B, C, self.d_model)
        if ch_mask is not None:
            wf = torch.where(ch_mask[:, :, None], self.mask_token.expand_as(wf), wf)
        pos = self.pos_mlp(tok_xyz)
        h = wf + pos
        h = self.transformer(h, src_key_padding_mask=pad_mask)
        return h

    def encode(self, tok_waves, tok_xyz, pad_mask):
        h = self.encode_tokens(tok_waves, tok_xyz, pad_mask, ch_mask=None)
        scores = self.pool_attn(h).squeeze(-1)  # (B, C)
        scores = scores.masked_fill(pad_mask, -1e9)
        w = torch.softmax(scores, dim=-1)
        z = torch.sum(h * w[:, :, None], dim=1)  # (B, d_model)
        return z

    def forward(self, tok_waves, tok_xyz, pad_mask, ch_mask):
        h = self.encode_tokens(tok_waves, tok_xyz, pad_mask, ch_mask=ch_mask)
        recon = self.ch_dec(h).reshape(tok_waves.shape)
        return recon


def train_method_b(tok_waves: np.ndarray, tok_xyzs: np.ndarray, pad_masks: np.ndarray,
                   steps: int = 500, batch_size: int = 48, seed: int = 42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    W = torch.from_numpy(tok_waves.astype(np.float32))
    X = torch.from_numpy(tok_xyzs.astype(np.float32))
    P = torch.from_numpy(pad_masks)

    model_rand = SpatialCoordTransformer().to(DEVICE).eval()
    model = SpatialCoordTransformer().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    N, C, _, _ = W.shape
    model.train()
    for step in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        bw = W[idx].to(DEVICE)
        bx = X[idx].to(DEVICE)
        bp = P[idx].to(DEVICE)

        # Randomly mask 30% of valid (non-padded) channels per sample
        rand_u = torch.rand(batch_size, C, device=DEVICE)
        ch_mask = (rand_u < 0.30) & (~bp)
        # Ensure at least 1 masked channel per sample
        empty = ch_mask.sum(dim=1) == 0
        if empty.any():
            ch_mask[empty, 0] = True

        recon = model(bw, bx, bp, ch_mask)
        m_exp = ch_mask[:, :, None, None].float()
        loss = ((recon - bw).square() * m_exp).sum() / (m_exp.sum() * 2 * TARGET_T + 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    return model, model_rand, float(loss.detach().cpu())


@torch.no_grad()
def encode_method_b(model, tok_waves: np.ndarray, tok_xyzs: np.ndarray, pad_masks: np.ndarray) -> np.ndarray:
    W = torch.from_numpy(tok_waves.astype(np.float32))
    X = torch.from_numpy(tok_xyzs.astype(np.float32))
    P = torch.from_numpy(pad_masks)
    outs = []
    for i in range(0, len(W), 64):
        z = model.encode(W[i:i+64].to(DEVICE), X[i:i+64].to(DEVICE), P[i:i+64].to(DEVICE))
        outs.append(z.cpu().numpy())
    return np.concatenate(outs, axis=0)


# ==============================================================================
# Downstream Evaluation Helpers
# ==============================================================================
def prepare_universal_inputs(Xo: np.ndarray, Xr: np.ndarray, xyz: np.ndarray):
    """Convert (N, C, T) windows with shared `xyz` (C, 3) into both Method A and Method B inputs."""
    from scipy.signal import resample
    N, C, T = Xo.shape
    rw_list, tw_list, tx_list, pm_list = [], [], [], []
    for i in range(N):
        so, sr = Xo[i], Xr[i]
        if T != TARGET_T:
            so = resample(so, TARGET_T, axis=-1).astype(np.float32)
            sr = resample(sr, TARGET_T, axis=-1).astype(np.float32)
        rw, _ = project_to_roi_grid(so, sr, xyz)
        tw, tx, pm = pack_channel_tokens(so, sr, xyz)
        rw_list.append(rw); tw_list.append(tw); tx_list.append(tx); pm_list.append(pm)
    return (
        np.stack(rw_list, axis=0),
        np.stack(tw_list, axis=0),
        np.stack(tx_list, axis=0),
        np.stack(pm_list, axis=0),
    )


def eval_on_mind(name: str, Z: np.ndarray, y: np.ndarray, subjs: np.ndarray, runs: np.ndarray, kinds: np.ndarray):
    rows = []
    for r_name, r_fn in [
        ("Shrinkage_LDA", lambda: ShrinkageLDASpace()),
        ("Centroid_Mahal", lambda: CentroidDistanceSpace(n_components=min(16, Z.shape[1]), reg=0.30)),
    ]:
        # Within-session
        ws = []
        for s in sorted(np.unique(subjs)):
            ra = []
            for rid in sorted(np.unique(runs[subjs == s])):
                rm = runs == rid
                kr = kinds[rm]
                if "rest_open" not in kr or "rest_closed" not in kr:
                    continue
                ir = np.where(rm)[0]
                mi_i = ir[y[ir] == 1]
                mid = len(mi_i) // 2
                tr = np.concatenate([ir[kr == "rest_open"], mi_i[:mid]])
                te = np.concatenate([ir[kr == "rest_closed"], mi_i[mid:]])
                mdl = r_fn().fit(Z[tr], y[tr])
                _, sc = mdl.transform(Z[te])
                ra.append(roc_auc_score(y[te], sc))
            if ra:
                ws.append(np.mean(ra))

        # Cross-run
        cr = []
        for s in sorted(np.unique(subjs)):
            sm = subjs == s
            sr_ids = sorted(np.unique(runs[sm]))
            tr = sm & (runs != sr_ids[-1])
            te = sm & (runs == sr_ids[-1])
            mdl = r_fn().fit(Z[tr], y[tr])
            _, sc = mdl.transform(Z[te])
            cr.append(roc_auc_score(y[te], sc))

        # Cross-subject
        cs = []
        for tr, te in GroupKFold(n_splits=5).split(Z, y, groups=subjs):
            mdl = r_fn().fit(Z[tr], y[tr])
            _, sc = mdl.transform(Z[te])
            for s in sorted(np.unique(subjs[te])):
                sm = subjs[te] == s
                cs.append(roc_auc_score(y[te][sm], sc[sm]))

        rows.append({
            "dataset": "mind (49 ch, Healthy)",
            "model": name,
            "readout": r_name,
            "within_sess_auc": round(float(np.mean(ws)), 3),
            "cross_run_auc": round(float(np.mean(cr)), 3),
            "cross_subj_auc": round(float(np.mean(cs)), 3),
        })
    return rows


def eval_on_stroke_bci(name: str, Z: np.ndarray, y_raw: np.ndarray, subjs: np.ndarray, runs: np.ndarray):
    rows = []
    for r_name, r_fn in [
        ("Shrinkage_LDA", lambda: ShrinkageLDASpace()),
        ("Centroid_Mahal", lambda: CentroidDistanceSpace(n_components=min(16, Z.shape[1]), reg=0.35)),
    ]:
        task_aucs = {"pooled": [], "left": [], "right": [], "best_side": []}
        for s in sorted(np.unique(subjs)):
            s_runs = sorted(np.unique(runs[subjs == s]))
            if len(s_runs) < 3:
                continue
            cut = max(1, int(round(0.7 * len(s_runs))))
            tr_runs, te_runs = s_runs[:cut], s_runs[cut:]

            per_s = {}
            for tk, pos_l in [("pooled", [1, 2]), ("left", [1]), ("right", [2])]:
                sm = (subjs == s) & np.isin(y_raw, pos_l + [0])
                tr = sm & np.isin(runs, tr_runs)
                te = sm & np.isin(runs, te_runs)
                y_tr = np.isin(y_raw[tr], pos_l).astype(int)
                y_te = np.isin(y_raw[te], pos_l).astype(int)
                if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
                    continue
                mdl = r_fn().fit(Z[tr], y_tr)
                _, sc = mdl.transform(Z[te])
                per_s[tk] = roc_auc_score(y_te, sc)
            if len(per_s) == 3:
                task_aucs["pooled"].append(per_s["pooled"])
                task_aucs["left"].append(per_s["left"])
                task_aucs["right"].append(per_s["right"])
                task_aucs["best_side"].append(max(per_s["left"], per_s["right"]))

        rows.append({
            "dataset": "stroke_bci (28 ch, L/R MI)",
            "model": name,
            "readout": r_name,
            "pooled_auc": round(float(np.mean(task_aucs["pooled"])), 3),
            "left_auc": round(float(np.mean(task_aucs["left"])), 3),
            "right_auc": round(float(np.mean(task_aucs["right"])), 3),
            "best_side_auc": round(float(np.mean(task_aucs["best_side"])), 3),
        })
    return rows


def make_figure(Z_a_pool, Z_b_pool, ds_names_pool, df_mind, df_stroke):
    p_meta = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="meta/datasets.parquet", repo_type="dataset")
    df_meta = pd.read_parquet(p_meta)
    cat_map = dict(zip(df_meta["name"], df_meta["category"]))
    cats = np.array([cat_map.get(d, "Other") for d in ds_names_pool])

    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
        "grid.color": "#334155", "grid.alpha": 0.4,
    })
    cat_colors = {
        "Motor": "#34d399", "Resting state": "#60a5fa", "Cognitive": "#f59e0b",
        "Speech": "#f472b6", "Visual": "#a78bfa", "Emotion": "#fb7185", "Social interaction": "#38bdf8",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    for ax, Z, title in [
        (axes[0], Z_a_pool, "Method A: 3D ROI-Grid NIR2Vec (67 Datasets)"),
        (axes[1], Z_b_pool, "Method B: Spatial-Coord Transformer (67 Datasets)"),
    ]:
        p2 = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(Z))
        for cat, col in cat_colors.items():
            m = cats == cat
            if m.any():
                ax.scatter(p2[m, 0], p2[m, 1], c=col, s=14, alpha=0.65, label=cat)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.set_xlabel("Universal Latent PC1")
        ax.set_ylabel("Universal Latent PC2")
        ax.grid(True)
    axes[0].legend(frameon=False, fontsize=7.5, markerscale=1.4, loc="best")

    # Panel 3: Downstream Neurofeedback AUC comparison (Shrinkage LDA)
    ax = axes[2]
    models = ["A_ROIGrid_NIR2Vec_67ds", "A_ROIGrid_Random", "B_CoordTrans_67ds", "B_CoordTrans_Random"]
    short = ["Method A\nROI-Grid 67ds", "Method A\nRandom", "Method B\nCoord-Trans 67ds", "Method B\nRandom"]
    x = np.arange(len(models))
    w = 0.25
    m_lda = df_mind[df_mind["readout"] == "Shrinkage_LDA"].set_index("model")
    s_lda = df_stroke[df_stroke["readout"] == "Shrinkage_LDA"].set_index("model")

    ax.bar(x - w, [m_lda.loc[m, "within_sess_auc"] for m in models], w, label="mind (49 ch) Within-Sess", color="#38bdf8")
    ax.bar(x,     [m_lda.loc[m, "cross_run_auc"] for m in models], w, label="mind (49 ch) Cross-Run", color="#f59e0b")
    ax.bar(x + w, [s_lda.loc[m, "best_side_auc"] for m in models], w, label="stroke_bci (28 ch) Best-Side", color="#34d399")
    ax.axhline(0.5, color="#f87171", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Held-Out ROC-AUC (Shrinkage LDA)")
    ax.set_title("Downstream MI vs. Rest Transfer (Frozen 67-ds Encoders)", fontweight="bold", fontsize=10)
    ax.set_ylim(0.40, 0.85)
    ax.grid(axis="y")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Universal 67-Dataset fNIRS Latent Spaces: 3D ROI-Grid vs. Spatial-Coordinate Transformer",
                 fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIG_DIR, "04_universal_67ds_latent_spaces.png")
    plt.savefig(out, dpi=160)
    plt.close()
    print("Saved figure:", out)


def main():
    t0 = time.time()
    print(f"Loading 67-dataset pool from {CACHE_PATH}...", flush=True)
    pool = np.load(CACHE_PATH, allow_pickle=False)
    roi_waves = pool["roi_waves"].astype(np.float32)
    roi_masks = pool["roi_masks"].astype(np.float32)
    tok_waves = pool["tok_waves"].astype(np.float32)
    tok_xyzs = pool["tok_xyzs"].astype(np.float32)
    pad_masks = pool["pad_masks"]
    ds_names = pool["ds_names"]
    print(f"Pool loaded: {len(ds_names)} windows across {len(np.unique(ds_names))} unique datasets on {DEVICE}.", flush=True)

    # 1. Train Method A (3D ROI-Grid NIR2Vec)
    print("\n[1/4] Training Method A: Universal 3D ROI-Grid NIR2Vec (67 datasets)...", flush=True)
    t1 = time.time()
    mod_a, mod_a_rand, loss_a = train_method_a(roi_waves, roi_masks, steps=600)
    print(f"  Method A done in {time.time()-t1:.1f}s (final masked MSE={loss_a:.4f})", flush=True)

    # 2. Train Method B (Spatial-Coordinate Transformer)
    print("[2/4] Training Method B: Universal Spatial-Coordinate Transformer (67 datasets)...", flush=True)
    t2 = time.time()
    mod_b, mod_b_rand, loss_b = train_method_b(tok_waves, tok_xyzs, pad_masks, steps=500)
    print(f"  Method B done in {time.time()-t2:.1f}s (final masked-channel MSE={loss_b:.4f})", flush=True)

    Z_a_pool = encode_method_a(mod_a, roi_waves)
    Z_b_pool = encode_method_b(mod_b, tok_waves, tok_xyzs, pad_masks)

    # 3. Evaluate on Healthy `mind` (49 channels)
    print("\n[3/4] Evaluating frozen 67-ds encoders on `mind` (10 healthy participants, 49 ch)...", flush=True)
    recs_m, chs_m, xyz_m = load_mind_shard(0)
    data_m = extract_dataset_car(recs_m)
    rw_m, tw_m, tx_m, pm_m = prepare_universal_inputs(data_m["Xo"], data_m["Xr"], xyz_m)

    mind_rows = []
    for m_label, Z_m in [
        ("A_ROIGrid_NIR2Vec_67ds", encode_method_a(mod_a, rw_m)),
        ("A_ROIGrid_Random", encode_method_a(mod_a_rand, rw_m)),
        ("B_CoordTrans_67ds", encode_method_b(mod_b, tw_m, tx_m, pm_m)),
        ("B_CoordTrans_Random", encode_method_b(mod_b_rand, tw_m, tx_m, pm_m)),
    ]:
        mind_rows += eval_on_mind(m_label, Z_m, data_m["y"], data_m["subjs"], data_m["runs"], data_m["kinds"])

    # 4. Evaluate on Bilateral `stroke_bci` (28 channels — completely different probe!)
    print("[4/4] Evaluating frozen 67-ds encoders on `stroke_bci` (6 participants, 28 ch)...", flush=True)
    import pyarrow.parquet as pq
    p_sb = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/stroke_bci/0000.parquet", repo_type="dataset")
    pf_sb = pq.ParquetFile(p_sb)
    row0_sb = pf_sb.read_row_group(0, columns=["ch_names", "channel_xyz"]).slice(0, 1).to_pydict()
    recs_s, chs_s = load_stroke_bci_shard(0)
    ch_map_sb = {n: c for n, c in zip(row0_sb["ch_names"][0], row0_sb["channel_xyz"][0])}
    xyz_s = np.array([ch_map_sb[c] for c in chs_s], dtype=np.float32)

    # Extract raw (Xo, Xr) windows for stroke_bci (subsample evenly to ~2,400 epochs across all 6 subjects for fast eval)
    Xo_s, Xr_s, y_s, subj_s, run_s = [], [], [], [], []
    label_map = {"Rest": 0, "Left imaging": 1, "Right imaging": 2}
    for rec in recs_s:
        sf = rec["sfreq"]
        n_samp = rec["hbo"].shape[-1]
        win_len, base_len = int(round(8.0 * sf)), int(round(2.0 * sf))
        for e in rec["events"]:
            if e["name"] not in label_map:
                continue
            on = float(e["onset"])
            s0, s1 = int(round((on + 2.0) * sf)), int(round((on + 10.0) * sf))
            b0, b1 = int(round((on - 2.0) * sf)), int(round(on * sf))
            if b0 < 0 or s1 > n_samp:
                continue
            Xo_s.append(rec["hbo"][:, s0:s1] - rec["hbo"][:, b0:b1].mean(-1, keepdims=True))
            Xr_s.append(rec["hbr"][:, s0:s1] - rec["hbr"][:, b0:b1].mean(-1, keepdims=True))
            y_s.append(label_map[e["name"]])
            subj_s.append(rec["subject_id"])
            run_s.append(rec["recording_id"])
    Xo_s = np.stack(Xo_s, axis=0)
    Xr_s = np.stack(Xr_s, axis=0)
    y_s, subj_s, run_s = np.array(y_s), np.array(subj_s), np.array(run_s)
    # Stride by 3 so ~3,776 epochs (preserving all subjects & runs cleanly)
    sl = slice(None, None, 3)
    rw_s, tw_s, tx_s, pm_s = prepare_universal_inputs(Xo_s[sl], Xr_s[sl], xyz_s)
    y_s, subj_s, run_s = y_s[sl], subj_s[sl], run_s[sl]

    stroke_rows = []
    for m_label, Z_s in [
        ("A_ROIGrid_NIR2Vec_67ds", encode_method_a(mod_a, rw_s)),
        ("A_ROIGrid_Random", encode_method_a(mod_a_rand, rw_s)),
        ("B_CoordTrans_67ds", encode_method_b(mod_b, tw_s, tx_s, pm_s)),
        ("B_CoordTrans_Random", encode_method_b(mod_b_rand, tw_s, tx_s, pm_s)),
    ]:
        stroke_rows += eval_on_stroke_bci(m_label, Z_s, y_s, subj_s, run_s)

    df_mind = pd.DataFrame(mind_rows)
    df_stroke = pd.DataFrame(stroke_rows)
    df_mind.to_csv(os.path.join(RES_DIR, "universal_67ds_mind.csv"), index=False)
    df_stroke.to_csv(os.path.join(RES_DIR, "universal_67ds_stroke_bci.csv"), index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n================ UNIVERSAL 67-DATASET BENCHMARK: `mind` (49 ch, Healthy) ================")
    print(df_mind.to_string(index=False))
    print("\n================ UNIVERSAL 67-DATASET BENCHMARK: `stroke_bci` (28 ch, Left/Right MI) ================")
    print(df_stroke.to_string(index=False))

    make_figure(Z_a_pool, Z_b_pool, ds_names, df_mind, df_stroke)
    print(f"\nAll done in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
