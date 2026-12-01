"""
Test how Motor Imagery (MI) and Rest cluster in NIR2Vec latent space (16-D).

Implements the exact NIR2Vec masked-patch autoencoder architecture from
`fNIRS/NIR2Vec/nir2vec/model.py`:
  Conv1d(C_in, 16, k=5, pad=2) -> GELU ->
  Conv1d(16, 16, k=5, pad=4, dilation=2) -> GELU ->
  TemporalMeans(3 segments) -> Flatten(48) -> Linear(48, 16)

Compares:
  1. NIR2Vec-SSL (16-D): Masked-patch self-supervised pretraining on unlabeled `mind` waveforms
  2. NIR2Vec-Rand (16-D): Untrained random-projection control (same architecture)
  3. Raw Handcrafted Features (1568-D): Our CAR + hemodynamic + connectivity baseline

Evaluates both raw unsupervised cluster separation (16-D Silhouette) and calibrated
Within-Session / Cross-Run / Cross-Subject separation (Shrinkage LDA & Centroid Mahalanobis).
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, silhouette_score

from preprocessing import load_mind_shard
from virtual_space_benchmark import extract_dataset_car, CentroidDistanceSpace, ShrinkageLDASpace, eval_virtual_space

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


class TemporalMeans(nn.Module):
    def forward(self, x):
        return torch.stack([part.mean(-1) for part in torch.tensor_split(x, 3, dim=-1)], -1)


class NIR2VecGeneral(nn.Module):
    """Exact NIR2Vec architecture generalized to arbitrary (in_channels, seq_len)."""
    def __init__(self, in_channels: int, seq_len: int, latent_dim: int = 16):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 16, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(16, 16, 5, padding=4, dilation=2),
            nn.GELU(),
            TemporalMeans(),
            nn.Flatten(),
            nn.Linear(48, latent_dim),
        )
        self.decoder = nn.Linear(latent_dim, in_channels * seq_len)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z).reshape(-1, self.in_channels, self.seq_len)


def mask_patches_general(batch_size: int, seq_len: int, patch_size: int = 5, mask_frac: float = 0.30, gen=None):
    n_patches = seq_len // patch_size
    n_mask = max(1, int(round(n_patches * mask_frac)))
    pos = torch.rand(batch_size, n_patches, generator=gen).argsort(1)[:, :n_mask]
    patches = torch.zeros(batch_size, n_patches, dtype=torch.bool)
    patches.scatter_(1, pos, True)
    mask = patches.repeat_interleave(patch_size, dim=1)
    if mask.shape[1] < seq_len:
        pad = torch.zeros(batch_size, seq_len - mask.shape[1], dtype=torch.bool)
        mask = torch.cat([mask, pad], dim=1)
    return mask[:, None, :]


def fit_nir2vec_ssl(X_all: np.ndarray, steps: int = 400, batch_size: int = 64, seed: int = 42):
    """Train NIR2Vec purely self-supervised (masked-patch MSE, zero class labels)."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, C, T = X_all.shape

    mean = X_all.mean(axis=(0, 2), keepdims=True)
    scale = np.maximum(X_all.std(axis=(0, 2), keepdims=True), 1e-4)
    Xn = torch.from_numpy(((X_all - mean) / scale).astype(np.float32))

    # Random-init control embeddings
    model_rand = NIR2VecGeneral(C, T, latent_dim=16).to(device).eval()
    with torch.no_grad():
        Z_rand = np.concatenate([model_rand.encoder(part.to(device)).cpu().numpy() for part in Xn.split(128)])

    # Self-supervised masked-patch pretraining
    model = NIR2VecGeneral(C, T, latent_dim=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 1000)
    rng = np.random.default_rng(seed)

    model.train()
    for step in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        batch = Xn[idx].to(device)
        mask = mask_patches_general(batch_size, T, patch_size=5, mask_frac=0.30, gen=gen).to(device).expand_as(batch)
        recon = model(batch.masked_fill(mask, 0.0))
        loss = (recon - batch).square()[mask].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        Z_ssl = np.concatenate([model.encoder(part.to(device)).cpu().numpy() for part in Xn.split(128)])

    return Z_ssl.astype(np.float32), Z_rand.astype(np.float32), float(loss.detach().cpu())


def eval_representation(name: str, Z: np.ndarray, y: np.ndarray, subjs: np.ndarray, runs: np.ndarray, kinds: np.ndarray):
    rows = []
    # Unsupervised raw cluster separation per subject in latent space
    raw_sils = []
    for s in sorted(np.unique(subjs)):
        sm = subjs == s
        Zs = StandardScaler().fit_transform(Z[sm])
        raw_sils.append(silhouette_score(Zs, y[sm]))

    for readout_name, readout_fn in [
        ("Shrinkage_LDA", lambda: ShrinkageLDASpace()),
        ("Centroid_Mahal", lambda: CentroidDistanceSpace(n_components=min(12, Z.shape[1]), reg=0.30)),
    ]:
        # 1. Within-Session Chronological
        ws_aucs, ws_ds, ws_sils = [], [], []
        for s in sorted(np.unique(subjs)):
            s_runs = sorted(np.unique(runs[subjs == s]))
            r_aucs, r_ds, r_sils = [], [], []
            for r_id in s_runs:
                rm = runs == r_id
                k_r = kinds[rm]
                if "rest_open" not in k_r or "rest_closed" not in k_r:
                    continue
                idx_r = np.where(rm)[0]
                mi_idx = idx_r[y[idx_r] == 1]
                mid = len(mi_idx) // 2
                tr = np.concatenate([idx_r[k_r == "rest_open"], mi_idx[:mid]])
                te = np.concatenate([idx_r[k_r == "rest_closed"], mi_idx[mid:]])
                mdl = readout_fn().fit(Z[tr], y[tr])
                z2d, sc = mdl.transform(Z[te])
                m = eval_virtual_space(z2d, sc, y[te])
                r_aucs.append(m["roc_auc"]); r_ds.append(m["cohens_d"]); r_sils.append(m["silhouette_2d"])
            if r_aucs:
                ws_aucs.append(np.mean(r_aucs)); ws_ds.append(np.mean(r_ds)); ws_sils.append(np.mean(r_sils))

        # 2. Cross-Run
        cr_aucs, cr_ds, cr_sils = [], [], []
        for s in sorted(np.unique(subjs)):
            sm = subjs == s
            s_runs = sorted(np.unique(runs[sm]))
            tr = sm & (runs != s_runs[-1])
            te = sm & (runs == s_runs[-1])
            mdl = readout_fn().fit(Z[tr], y[tr])
            z2d, sc = mdl.transform(Z[te])
            m = eval_virtual_space(z2d, sc, y[te])
            cr_aucs.append(m["roc_auc"]); cr_ds.append(m["cohens_d"]); cr_sils.append(m["silhouette_2d"])

        # 3. Cross-Subject
        cs_aucs = []
        gkf = GroupKFold(n_splits=5)
        for tr, te in gkf.split(Z, y, groups=subjs):
            mdl = readout_fn().fit(Z[tr], y[tr])
            _, sc = mdl.transform(Z[te])
            for s in sorted(np.unique(subjs[te])):
                sm = subjs[te] == s
                cs_aucs.append(roc_auc_score(y[te][sm], sc[sm]))

        rows.append({
            "representation": name,
            "readout": readout_name,
            "raw_16d_sil": round(float(np.mean(raw_sils)), 4),
            "within_sess_auc": round(float(np.mean(ws_aucs)), 3),
            "within_sess_d": round(float(np.mean(ws_ds)), 3),
            "within_sess_sil2d": round(float(np.mean(ws_sils)), 3),
            "cross_run_auc": round(float(np.mean(cr_aucs)), 3),
            "cross_run_d": round(float(np.mean(cr_ds)), 3),
            "cross_subj_auc": round(float(np.mean(cs_aucs)), 3),
        })
    return rows


if __name__ == "__main__":
    t0 = time.time()
    recs, chs, xyz = load_mind_shard(0)
    data = extract_dataset_car(recs)
    Xo, Xr, F, y = data["Xo"], data["Xr"], data["F"], data["y"]
    subjs, runs, kinds = data["subjs"], data["runs"], data["kinds"]

    X_wave = np.concatenate([Xo, Xr], axis=1)  # (N, 98, 75)
    print(f"Training self-supervised NIR2Vec on {X_wave.shape} unlabeled waveforms...", flush=True)
    Z_ssl, Z_rand, final_loss = fit_nir2vec_ssl(X_wave, steps=300)
    print(f"NIR2Vec-SSL finished (final masked MSE={final_loss:.4f}), embeddings shape={Z_ssl.shape}", flush=True)

    from sklearn.decomposition import PCA
    F_pca = PCA(n_components=32, random_state=42).fit_transform(StandardScaler().fit_transform(F))
    Z_hyb = np.concatenate([StandardScaler().fit_transform(Z_ssl), F_pca], axis=1)

    all_rows = []
    all_rows += eval_representation("NIR2Vec-SSL (16-D)", Z_ssl, y, subjs, runs, kinds)
    print("  Evaluated NIR2Vec-SSL", flush=True)
    all_rows += eval_representation("NIR2Vec-Random (16-D)", Z_rand, y, subjs, runs, kinds)
    print("  Evaluated NIR2Vec-Random", flush=True)
    all_rows += eval_representation("CAR+Conn PCA-32", F_pca, y, subjs, runs, kinds)
    print("  Evaluated CAR+Conn PCA-32", flush=True)
    all_rows += eval_representation("Hybrid (NIR2Vec-16 + CAR+Conn-32)", Z_hyb, y, subjs, runs, kinds)
    print("  Evaluated Hybrid", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT_DIR, "nir2vec_clustering_results.csv"), index=False)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n================ NIR2Vec SPACE CLUSTERING BENCHMARK (mind, N=10 Healthy) ================")
    print(df.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s.")
