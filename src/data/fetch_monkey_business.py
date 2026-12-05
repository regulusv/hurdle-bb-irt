"""Compact multi-sample outcome table from ScalingIntelligence/monkey_business.

We read ONLY the `is_corrects` and `orig_dset_idx` columns of the MATH split
(128 problems x 10,000 samples per model) through HfFileSystem + pyarrow
column projection (~110 KB per model instead of ~175 MB of sample text).

Outputs
  data/processed/monkey_business_counts.parquet
      (model_id, task_id, K_total, S_pass)   one row per (model, problem)
  data/processed/monkey_business_bits.npz
      packed per-sample correctness bits (for exact K-subsampling checks):
      keys `<model_id>` -> uint8 array [n_tasks, ceil(K/8)], plus `task_ids`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
BASE = "datasets/ScalingIntelligence/monkey_business@refs%2Fconvert%2Fparquet"
SPLIT = "MATH"
MODELS = ["Llama-3-8B-Instruct", "Llama-3-70B-Instruct", "Llama-3-8B", "Gemma-2B", "Gemma-7B",
          "Pythia-70M", "Pythia-160M", "Pythia-410M", "Pythia-1B", "Pythia-1.4B",
          "Pythia-2.8B", "Pythia-6.9B", "Pythia-12B"]


def fetch(models: list[str] = MODELS) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    rows, bits = [], {}
    task_order = None
    for m in models:
        files = sorted(f for f in fs.ls(f"{BASE}/{SPLIT}_{m}/test", detail=False) if f.endswith(".parquet"))
        parts = []
        for f in files:
            with fs.open(f, "rb", block_size=2**20) as fh:
                parts.append(pq.ParquetFile(fh).read(columns=["orig_dset_idx", "is_corrects"]).to_pandas())
        df = pd.concat(parts, ignore_index=True).sort_values("orig_dset_idx")
        mat = np.array([np.asarray(x, dtype=bool) for x in df["is_corrects"]])
        tids = [f"MATH-{int(i)}" for i in df["orig_dset_idx"]]
        if task_order is None:
            task_order = tids
        assert tids == task_order, f"task order differs for {m}"
        mid = m.lower()
        bits[mid] = np.packbits(mat, axis=1)
        for tid, row in zip(tids, mat):
            rows.append(dict(model_id=mid, task_id=tid, K_total=int(row.size), S_pass=int(row.sum())))
        print(f"[monkey] {m}: {mat.shape}, mean pass@1={mat.mean():.4f}", flush=True)
    bits["task_ids"] = np.array(task_order)
    return pd.DataFrame(rows), bits


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    counts, bits = fetch()
    counts.to_parquet(PROCESSED / "monkey_business_counts.parquet", index=False)
    np.savez_compressed(PROCESSED / "monkey_business_bits.npz", **bits)
    print(f"[monkey] {len(counts)} rows, {counts.model_id.nunique()} models, "
          f"{counts.task_id.nunique()} problems")


if __name__ == "__main__":
    main()
