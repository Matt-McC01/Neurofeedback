import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import numpy as np
from collections import Counter

p = hf_hub_download(repo_id="sposso22/fnirs-datasets", filename="data/mind/0000.parquet", repo_type="dataset")
pf = pq.ParquetFile(p)
print("mind/0000.parquet rows:", pf.metadata.num_rows)

cols = ["recording_id", "subject_id", "sfreq", "ch_names", "events", "channel_xyz"]
df = pf.read(columns=cols).to_pandas()
print("Subjects in shard 0:", df["subject_id"].nunique(), sorted(df["subject_id"].unique()))
print("sfreq values:", df["sfreq"].unique())
print("ch_names len counts:", Counter(len(c) for c in df["ch_names"]))

all_ev_counts = Counter()
for evs in df["events"]:
    for e in evs:
        all_ev_counts[e["name"]] += 1
print("Total event counts in shard 0:", dict(all_ev_counts))

for i in range(min(4, len(df))):
    row = df.iloc[i]
    evs = sorted(row["events"], key=lambda e: e["onset"])
    ev_counts = Counter(e["name"] for e in evs)
    rid = row["recording_id"]
    sid = row["subject_id"]
    nch = len(row["ch_names"])
    print(f"\nRec {i}: {rid} (subj={sid}, ch={nch})")
    print("  Event counts:", dict(ev_counts))
    print("  First 15 events:", [(round(float(e["onset"]), 1), e["name"]) for e in evs[:15]])
    if len(evs) > 1:
        isis = np.diff([float(e["onset"]) for e in evs])
        print("  ISI quantiles (s):", np.round(np.quantile(isis, [0.1, 0.25, 0.5, 0.75, 0.9]), 2))

# Check hbo shape and value range on first row
row0 = pf.read_row_group(0, columns=["recording_id", "hbo", "hbr", "sd_distances"]).slice(0, 1).to_pydict()
hbo = np.array(row0["hbo"][0], dtype=np.float32)
hbr = np.array(row0["hbr"][0], dtype=np.float32)
sdd = np.array(row0["sd_distances"][0], dtype=np.float32)
print(f"\nRow 0 hbo shape: {hbo.shape}, min/max/std: {np.nanmin(hbo):.3e}, {np.nanmax(hbo):.3e}, {np.nanstd(hbo):.3e}, nan%: {np.isnan(hbo).mean()*100:.2f}%")
print(f"Row 0 hbr shape: {hbr.shape}, min/max/std: {np.nanmin(hbr):.3e}, {np.nanmax(hbr):.3e}, {np.nanstd(hbr):.3e}, nan%: {np.isnan(hbr).mean()*100:.2f}%")
print(f"Row 0 sd_distances (m): min={sdd.min():.4f}, max={sdd.max():.4f}, short(<15mm)={(sdd < 0.015).sum()}, long(>=15mm)={(sdd >= 0.015).sum()}")
