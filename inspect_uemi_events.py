import os, sys
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import numpy as np
import pyarrow.parquet as pq
from collections import Counter
from build_67dataset_pool import HTTPRangeFile

for ds in ["finemi", "hefmi_ich", "fresh_motor"]:
    url = f"https://huggingface.co/datasets/sposso22/fnirs-datasets/resolve/main/data/{ds}/0000.parquet"
    hf = HTTPRangeFile(url)
    pf = pq.ParquetFile(hf)
    row = pf.read_row_group(0, columns=["recording_id", "subject_id", "sfreq", "events"]).slice(0, 1).to_pydict()
    evs = sorted(row["events"][0], key=lambda e: float(e["onset"]))
    cnt = Counter(e["name"] for e in evs)
    isis = np.diff([float(e["onset"]) for e in evs]) if len(evs) > 1 else []
    rid = row["recording_id"][0]
    sf = row["sfreq"][0]
    print(f"=== {ds} (rgs={pf.num_row_groups}, rec0={rid}, sf={sf}) ===")
    print("  Counts:", dict(cnt))
    print("  First 14:", [(round(float(e["onset"]), 1), e["name"]) for e in evs[:14]])
    if len(isis):
        print("  ISI quantiles (s):", np.round(np.quantile(isis, [0.1, 0.25, 0.5, 0.75, 0.9]), 2))
