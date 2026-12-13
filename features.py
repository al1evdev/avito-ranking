import re
import numpy as np
import pandas as pd

TOKEN = re.compile(r"[0-9a-zа-яё]+")
NUM = re.compile(r"\d+")


def _rank(g, col, ascending=True):
    return g[col].rank(method="average", ascending=ascending, pct=True).astype(np.float32)


def _tokens(s):
    if not isinstance(s, str):
        return frozenset()
    return frozenset(TOKEN.findall(s.lower().replace("ё", "е")))


def _text_simple(df):
    qs = df["query"].to_numpy(dtype=object)
    ts = df["title"].to_numpy(dtype=object)
    n = len(df)
    inter = np.zeros(n, np.float32)
    qlen = np.zeros(n, np.float32)
    tlen = np.zeros(n, np.float32)
    qcache = {}
    for i in range(n):
        a = qcache.get(qs[i])
        if a is None:
            a = _tokens(qs[i]); qcache[qs[i]] = a
        b = _tokens(ts[i])
        qlen[i] = len(a); tlen[i] = len(b)
        if a and b:
            inter[i] = len(a & b)
    out = pd.DataFrame(index=df.index)
    out["q_len"] = qlen
    out["t_len"] = tlen
    out["qt_inter"] = inter
    out["qt_cover"] = np.where(qlen > 0, inter / np.maximum(qlen, 1), np.nan).astype(np.float32)
    union = qlen + tlen - inter
    out["qt_jacc"] = np.where(union > 0, inter / np.maximum(union, 1), np.nan).astype(np.float32)
    title = df["title"].fillna("")
    out["t_hidden"] = title.str.contains("[скрыто]", regex=False).astype(np.int8)
    out["t_missing"] = df["title"].isna().astype(np.int8)
    out["q_missing"] = df["query"].isna().astype(np.int8)
    out["t_chars"] = title.str.len().astype(np.float32)
    return out


def build_base(df):
    f = pd.DataFrame(index=df.index)
    num = ["pctr", "item_age_days", "user_known", "user_history_present", "user_views_7d",
           "user_item_views_7d", "user_logcat_views_7d", "user_item_hours_since_view",
           "user_logcat_view_share_7d", "user_logcat_hours_since_view",
           "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d"]
    for c in num:
        f[c] = df[c].astype(np.float32)
    f["log_price"] = np.log1p(df["price"].clip(lower=0)).astype(np.float32)
    f["category"] = df["category"].astype(np.int16)
    f["item_viewed"] = (df["user_item_views_7d"] > 0).astype(np.int8)

    tmp = pd.DataFrame({"search_id": df["search_id"], "pctr": df["pctr"], "lp": f["log_price"],
                        "age": df["item_age_days"], "ihs": df["user_item_hours_since_view"],
                        "lcv": df["user_logcat_views_7d"], "loc": df["location_id"]})
    g = tmp.groupby("search_id", sort=False)
    f["s_n"] = g["pctr"].transform("size").astype(np.float32)
    f["pctr_rank"] = _rank(g, "pctr", ascending=False)
    f["pctr_minus_mean"] = (tmp["pctr"] - g["pctr"].transform("mean")).astype(np.float32)
    f["pctr_div_max"] = (tmp["pctr"] / g["pctr"].transform("max").clip(lower=1e-6)).astype(np.float32)
    f["pctr_z"] = ((tmp["pctr"] - g["pctr"].transform("mean")) / g["pctr"].transform("std").fillna(0).add(1e-4)).astype(np.float32)
    f["lp_minus_med"] = (tmp["lp"] - g["lp"].transform("median")).astype(np.float32)
    f["price_rank"] = _rank(g, "lp")
    f["age_rank"] = _rank(g, "age")
    f["age_minus_med"] = (tmp["age"] - g["age"].transform("median")).astype(np.float32)
    f["ihs_minus_min"] = (tmp["ihs"] - g["ihs"].transform("min")).astype(np.float32)
    f["lcv_rank"] = _rank(g, "lcv", ascending=False)
    f["s_viewed_cnt"] = g["ihs"].transform("count").astype(np.float32)
    loc_cnt = tmp.groupby(["search_id", "loc"], sort=False)["pctr"].transform("size")
    f["loc_share"] = (loc_cnt / f["s_n"]).astype(np.float32)
    f["loc_day_freq"] = df.groupby(["day", "location_id"])["pctr"].transform("size").astype(np.float32) / \
        df.groupby("day")["pctr"].transform("size").astype(np.float32)
    f["item_day_cnt"] = df.groupby(["day", "item_id"])["pctr"].transform("size").astype(np.float32)

    tf = _text_simple(df)
    for c in tf.columns:
        f[c] = tf[c]
    tmp2 = pd.DataFrame({"search_id": df["search_id"], "cover": f["qt_cover"], "jacc": f["qt_jacc"]})
    g2 = tmp2.groupby("search_id", sort=False)
    f["cover_minus_max"] = (tmp2["cover"] - g2["cover"].transform("max")).astype(np.float32)
    f["jacc_rank"] = _rank(g2, "jacc", ascending=False)
    return f


def _flex_parts(s):
    s = s.lower().replace("ё", "е") if isinstance(s, str) else ""
    w = TOKEN.findall(s)
    stems = frozenset(x[:4] for x in w if not x.isdigit())
    nums = frozenset(NUM.findall(s))
    glued = "".join(w)
    tri = frozenset(glued[i:i + 3] for i in range(len(glued) - 2))
    first = w[0][:4] if w else ""
    return stems, nums, tri, first


def build_text_flex(df):
    qs = df["query"].to_numpy(dtype=object)
    ts = df["title"].to_numpy(dtype=object)
    n = len(df)
    cols = {k: np.full(n, np.nan, np.float32) for k in
            ["st_cover", "st_jacc", "tri_jacc", "tri_cover", "num_q", "num_hit", "num_miss", "first_in_q"]}
    qcache = {}
    for i in range(n):
        q = qcache.get(qs[i])
        if q is None:
            q = _flex_parts(qs[i]); qcache[qs[i]] = q
        qst, qnum, qtri, _ = q
        tst, tnum, ttri, tfirst = _flex_parts(ts[i])
        if qst:
            inter = len(qst & tst)
            cols["st_cover"][i] = inter / len(qst)
            cols["st_jacc"][i] = inter / len(qst | tst)
        if qtri:
            inter = len(qtri & ttri)
            cols["tri_cover"][i] = inter / len(qtri)
            cols["tri_jacc"][i] = inter / len(qtri | ttri)
        cols["num_q"][i] = len(qnum)
        if qnum:
            h = len(qnum & tnum)
            cols["num_hit"][i] = h
            cols["num_miss"][i] = len(qnum) - h
        if tfirst:
            cols["first_in_q"][i] = float(tfirst in qst)
    f = pd.DataFrame(cols, index=df.index)
    t = f.copy()
    t["search_id"] = df["search_id"]
    g = t.groupby("search_id", sort=False)
    for c in ["st_cover", "tri_jacc", "tri_cover"]:
        f[c + "_rank"] = _rank(g, c, ascending=False)
        f[c + "_mmax"] = (t[c] - g[c].transform("max")).astype(np.float32)
    return f


def build_market(df):
    f = pd.DataFrame(index=df.index)
    sid = df["search_id"]
    lp = np.log1p(df["price"].clip(lower=0)).astype(np.float32)
    tmp = pd.DataFrame({"sid": sid, "day": df["day"], "cat": df["category"], "lp": lp,
                        "pv": df["price_vs_user_logcat_median_7d"],
                        "uiv": df["user_item_views_7d"], "pctr": df["pctr"]})
    f["lp_minus_catday"] = (tmp["lp"] - tmp.groupby(["day", "cat"])["lp"].transform("median")).astype(np.float32)
    tmp["pv_abs"] = tmp["pv"].abs()
    g = tmp.groupby("sid", sort=False)
    f["pv_abs"] = tmp["pv_abs"].astype(np.float32)
    f["pv_abs_rank"] = _rank(g, "pv_abs", ascending=True)
    f["uiv_rank"] = _rank(g, "uiv", ascending=False)
    f["uiv_share"] = (tmp["uiv"] / g["uiv"].transform("sum").replace(0, np.nan)).astype(np.float32)
    f["pctr_minus_med"] = (tmp["pctr"] - g["pctr"].transform("median")).astype(np.float32)
    f["pctr_log_ratio_mean"] = np.log((tmp["pctr"] + 1e-4) / (g["pctr"].transform("mean") + 1e-4)).astype(np.float32)
    qn = df["query"].fillna("").str.lower()
    first = ~sid.duplicated()
    qd = pd.DataFrame({"day": df["day"][first], "q": qn[first]})
    qcnt = qd.groupby(["day", "q"]).size().rename("q_day_cnt").reset_index()
    f["q_day_cnt"] = pd.DataFrame({"day": df["day"], "q": qn}).merge(
        qcnt, on=["day", "q"], how="left")["q_day_cnt"].to_numpy(np.float32)
    return f


TR = str.maketrans({"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
                    "и": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
                    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sh",
                    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya"})
SIMP = [("sch", "sh"), ("ch", "sh"), ("ph", "f"), ("w", "v"), ("x", "ks"), ("ck", "k"), ("c", "k"),
        ("q", "k"), ("y", "i"), ("j", "i"), ("bv", "bu"), ("ou", "u"), ("ee", "i"), ("oo", "u")]


def _latin(s):
    s = s.lower().translate(TR)
    for a, b in SIMP:
        s = s.replace(a, b)
    return s


def _lat_parts(s):
    if not isinstance(s, str):
        return None
    s = s.lower().replace("ё", "е")
    w = TOKEN.findall(s)
    lat = [_latin(x) for x in w]
    glued = "".join(lat)
    return dict(
        st3=frozenset(x[:3] for x in w if not x.isdigit()),
        st5=frozenset(x[:5] for x in w if not x.isdigit()),
        lst=frozenset(x[:4] for x in lat if not x.isdigit()),
        ltri=frozenset(glued[i:i + 3] for i in range(len(glued) - 2)),
        lglued=glued, glued="".join(w))


def build_translit(df):
    qs = df["query"].to_numpy(dtype=object)
    ts = df["title"].to_numpy(dtype=object)
    n = len(df)
    names = ["st3_cover", "st5_cover", "lst_cover", "ltri_jacc", "ltri_cover", "q_in_t", "lq_in_t"]
    cols = {k: np.full(n, np.nan, np.float32) for k in names}
    qcache = {}
    for i in range(n):
        q = qcache.get(qs[i], 0)
        if q == 0:
            q = _lat_parts(qs[i]); qcache[qs[i]] = q
        t = _lat_parts(ts[i])
        if q is None or t is None:
            continue
        for k in ["st3", "st5", "lst"]:
            if q[k]:
                cols[k + "_cover"][i] = len(q[k] & t[k]) / len(q[k])
        if q["ltri"]:
            inter = len(q["ltri"] & t["ltri"])
            cols["ltri_cover"][i] = inter / len(q["ltri"])
            cols["ltri_jacc"][i] = inter / len(q["ltri"] | t["ltri"])
        cols["q_in_t"][i] = float(bool(q["glued"]) and q["glued"] in t["glued"])
        cols["lq_in_t"][i] = float(bool(q["lglued"]) and q["lglued"] in t["lglued"])
    f = pd.DataFrame(cols, index=df.index)
    tmp = f[["lst_cover", "ltri_jacc", "st3_cover"]].copy()
    tmp["sid"] = df["search_id"].to_numpy()
    g = tmp.groupby("sid", sort=False)
    for c in ["lst_cover", "ltri_jacc", "st3_cover"]:
        f[c + "_rank"] = _rank(g, c, ascending=False)
        f[c + "_mmax"] = (tmp[c] - g[c].transform("max")).astype(np.float32)
    return f