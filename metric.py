import numpy as np
import pandas as pd


def ndcg10(df, score_col="score", k=10):
    d = df[["search_id", "item_id", "target", score_col]].sort_values(
        ["search_id", score_col, "item_id"], ascending=[True, False, True], kind="mergesort")
    pos = d.groupby("search_id", sort=False).cumcount().to_numpy()
    gain = d["target"].to_numpy(dtype=float)
    dcg = pd.Series(np.where(pos < k, gain / np.log2(pos + 2.0), 0.0)).groupby(d["search_id"].to_numpy()).sum()

    ideal = df[["search_id", "target"]].sort_values(["search_id", "target"], ascending=[True, False], kind="mergesort")
    ipos = ideal.groupby("search_id", sort=False).cumcount().to_numpy()
    igain = ideal["target"].to_numpy(dtype=float)
    idcg = pd.Series(np.where(ipos < k, igain / np.log2(ipos + 2.0), 0.0)).groupby(ideal["search_id"].to_numpy()).sum()

    mask = idcg > 0
    return float((dcg[mask] / idcg[mask]).mean())