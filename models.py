import numpy as np
import pandas as pd
import lightgbm as lgb

NOT_FEATURES = {"search_id", "item_id", "day", "target"}

BASE = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=200, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, n_jobs=2, verbose=-1)
BIN = dict(BASE, n_estimators=500, min_child_samples=500, colsample_bytree=0.4, reg_lambda=20.0)
RANK = dict(BASE, label_gain=[0, 1, 2, 3], lambdarank_truncation_level=20)
WEIGHTS = {"bin": 2, "xendcg": 1, "lambdarank": 1}


def feature_names(df):
    return [c for c in df.columns if c not in NOT_FEATURES]


def sort_rows(df):
    return df.sort_values(["search_id", "item_id"], kind="mergesort").reset_index(drop=True)


def only_with_contact(df):
    return df[df.groupby("search_id").target.transform("max") > 0]


def fit(a, feats):
    group_sizes = a.groupby("search_id", sort=False).size().to_numpy()
    m = {}
    m["bin"] = lgb.LGBMClassifier(objective="binary", **BIN)
    m["bin"].fit(a[feats], (a.target > 0).astype(int), sample_weight=np.where(a.target == 3, 3.0, 1.0),
                 categorical_feature=["category"])
    for obj in ["xendcg", "lambdarank"]:
        m[obj] = lgb.LGBMRanker(objective="rank_xendcg" if obj == "xendcg" else "lambdarank", **RANK)
        m[obj].fit(a[feats], a.target, group=group_sizes, categorical_feature=["category"])
    return m


def predict(models, c, feats):
    sid = c["search_id"].to_numpy()
    s = {"bin": models["bin"].predict_proba(c[feats])[:, 1]}
    for k in ["xendcg", "lambdarank"]:
        s[k] = models[k].predict(c[feats])
    place = {k: pd.Series(v).groupby(sid).rank(pct=True).to_numpy() for k, v in s.items()}
    s["blend"] = sum(WEIGHTS[k] * place[k] for k in WEIGHTS) + 1e-6 * s["bin"]
    return s