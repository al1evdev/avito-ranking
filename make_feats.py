import gc
import time
import numpy as np
import pandas as pd
from features import build_base, build_text_flex, build_market, build_translit

DATA = "data"

for name in ["train", "test"]:
    t = time.time()
    df = pd.read_parquet(f"{DATA}/{name}.parquet")
    extra = [build_text_flex(df), build_market(df), build_translit(df)]
    print(name, "доп. признаки", round(time.time() - t), "с", flush=True)

    for c in ["search_id", "item_id", "location_id"]:
        df[c] = df[c].astype("category")
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    base = build_base(df)

    keep = ["search_id", "item_id", "day"] + (["target"] if "target" in df else [])
    ids = df[keep].copy()
    for c in ["search_id", "item_id"]:
        ids[c] = ids[c].astype(str)
    del df; gc.collect()

    out = pd.concat([x.reset_index(drop=True) for x in [ids, base] + extra], axis=1)
    out.to_parquet(f"{DATA}/{name}_feats.parquet", index=False)
    print(name, out.shape, "признаков:", out.shape[1] - len(keep), round(time.time() - t), "с", flush=True)
    del out, base, extra, ids; gc.collect()