r"""
The Benter pipeline (benter_core.py) on the JRA data, 1986-2021: ~1.6M starters, ~120k flat races -- a
market and data size like Benter's. The data stops in 2021: it proves the method and shows which factors carry an edge over the public.

Features come only from each horse's PAST races (and what is known before the off: weight carried,
announced body weight, draw, field, conditions) -- built here:
    speed figure     (par time for track x surface x distance x going, from the TRAIN years) - time,
                     in seconds per 1000 m; last / mean of 3 / best of 5 / best at today's surface
    finishing        last-3f (closing split) rank and gap, finish %, time behind the winner
    running style    early position (first corner called) as a share of the field, last 3
    form & class     class level and its change, earnings per start, win / place rates, starts
    market respect   last start's odds and popularity
    condition        days off, distance / surface change, weight carried and its change, body weight
                     and its change, age, sex, draw, field size
    connections      jockey / trainer win rates over the previous 365 days
Splits by year: warm-up 1986-89 (history only), train 1990-2012, validate 2013-16, test 2017-21.

    python benter_jra.py fit
"""
import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import benter_core as B
import kagglehub

warnings.filterwarnings("ignore")

# The JRA dataset on Kaggle (takamotoki/jra-horse-racing-dataset), downloaded by kagglehub on first use.
# Set JRA_DATA to a folder that already holds the CSVs to skip the download.
DATASET = "takamotoki/jra-horse-racing-dataset"


def _dataset():
    if os.environ.get("JRA_DATA"):
        return Path(os.environ["JRA_DATA"])
    try:
        return Path(kagglehub.dataset_download(DATASET))
    except Exception as e:                       # offline: fall back to a copy kagglehub already cached
        cached = [v for v in sorted((Path.home() / ".cache" / "kagglehub" / "datasets" / DATASET / "versions").glob("*"))
                  if (v / "19860105-20210731_laptime.csv").exists()]
        if cached:
            return cached[-1]
        raise SystemExit(f"Could not get the Kaggle dataset {DATASET} ({e}). Download it, or set JRA_DATA.")


JRA = _dataset()
BIG = Path("cache")
BIG.mkdir(exist_ok=True)
OUT = Path("models") / "benter_jra"
CACHE = BIG / "_benter_jra_frame.pkl"
COLS = {"レースID": "race", "レース日付": "date", "競馬場名": "track", "芝・ダート区分": "surface", "距離(m)": "dist",
        "馬場状態1": "going", "競争条件": "cond", "レース記号/(ハンデ)": "handicap", "障害区分": "jump",
        "着順": "fin", "枠番": "frame", "馬番": "num", "馬名": "name", "性別": "sex", "馬齢": "age", "斤量": "wt",
        "騎手": "jockey", "タイム": "time", "1コーナー": "c1", "2コーナー": "c2", "3コーナー": "c3", "4コーナー": "c4",
        "上り": "last3f", "単勝": "odds", "人気": "pop", "馬体重": "bw", "場体重増減": "bw_chg", "調教師": "trainer",
        "賞金(万円)": "prize"}
YEARS = {"train": (1990, 2012), "validate": (2013, 2016), "test": (2017, 2021)}


def _secs(t):
    m = re.match(r"(\d+):(\d+(?:\.\d+)?)", str(t))
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    try:
        return float(t)
    except ValueError:
        return np.nan


def _class(s):
    """Race class from the JRA condition text: 0 newcomer, 1 maiden, 2-4 by win / prize level, 5 open / graded."""
    s = str(s)
    if re.search("新馬|未出走", s):
        return 0
    if "未勝利" in s:
        return 1
    if "オープン" in s or re.search("G[1-3]|重賞", s):
        return 5
    m = re.search(r"(\d)勝", s)
    if m:
        return 1 + int(m.group(1))
    m = re.search(r"(\d+)万", s)
    if m:
        v = int(m.group(1))
        return 2 if v <= 500 else 3 if v <= 1000 else 4
    return np.nan


def _rolling_rate(df, who):
    """Win rate of `who` (jockey / trainer) over the previous 365 days (that day excluded), shrunk."""
    d = df.groupby([who, "date"]).agg(st=("Win", "size"), w=("Win", "sum")).reset_index().sort_values([who, "date"])
    parts = []
    for k, g in d.groupby(who, sort=False):
        g = g.set_index("date")
        r = g[["st", "w"]].rolling("365D", closed="left").sum().fillna(0)
        parts.append(pd.DataFrame({who: k, "date": g.index, "st": r["st"].to_numpy(), "w": r["w"].to_numpy()}))
    t = pd.concat(parts, ignore_index=True)
    m = df[[who, "date"]].merge(t, on=[who, "date"], how="left")
    return ((m["w"] + 0.07 * 20) / (m["st"] + 20)).to_numpy()


def build():
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    print("reading the JRA results ...", flush=True)
    df = pd.read_csv(JRA / "19860105-20210731_race_result.csv", usecols=list(COLS), low_memory=False).rename(columns=COLS)
    df = df[df["jump"].isna()].drop(columns="jump")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("fin", "frame", "num", "age", "wt", "c1", "c2", "c3", "c4", "last3f", "odds", "pop", "bw", "bw_chg", "dist", "prize"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["secs"] = df["time"].map(_secs)
    g = df.groupby("race")
    ok = g["odds"].transform(lambda s: s.notna().all() and (s > 1).all()) & (g["fin"].transform(lambda f: (f == 1).sum()) == 1)
    df = df[ok.astype(bool)].copy()
    df["Win"] = (df["fin"] == 1).astype(float)
    df["year"] = df["date"].dt.year
    df["field"] = df.groupby("race")["race"].transform("size")
    df["cls"] = df["cond"].map(_class)
    df["turf"] = (df["surface"] == "芝").astype(float)
    df["going_n"] = df["going"].map({"良": 0, "稍重": 1, "重": 2, "不良": 3})
    print(f"  {df['race'].nunique():,} flat races, {len(df):,} starters; building the speed figures ...", flush=True)
    # par: median winning time for track x surface x distance x going, TRAIN years only
    key = ["track", "surface", "dist", "going"]
    tr = df[(df["year"] >= 1986) & (df["year"] <= YEARS["train"][1]) & (df["fin"] == 1)]
    par = tr.groupby(key)["secs"].median().rename("par")
    df = df.merge(par, on=key, how="left")
    df["fig"] = (df["par"] - df["secs"]) / df["dist"] * 1000                  # seconds per 1000 m faster than par
    wt_secs = df.groupby("race")["secs"].transform("min")
    df["behind"] = (df["secs"] - wt_secs).clip(upper=5)
    df["l3_rank"] = df.groupby("race")["last3f"].rank(method="min") / df["field"]
    df["l3_gap"] = (df["last3f"] - df.groupby("race")["last3f"].transform("min")).clip(upper=4)
    df["fin_pct"] = (df["fin"] - 1) / (df["field"] - 1).clip(lower=1)
    first = df["c1"].fillna(df["c2"]).fillna(df["c3"]).fillna(df["c4"])
    df["early_pct"] = (first - 1) / (df["field"] - 1).clip(lower=1)
    df["mkt_lp"] = np.log(1 / df["odds"])
    df["placed"] = (df["fin"] <= 3).astype(float)
    # each horse's history (name + birth year; ages changed reckoning in 2001)
    birth = df["year"] - df["age"] + np.where(df["year"] <= 2000, 1, 0)
    df["horse"] = df["name"].astype(str) + "_" + birth.astype("Int64").astype(str)
    df = df.sort_values(["horse", "date"]).reset_index(drop=True)
    h = df.groupby("horse")
    print("  history features ...", flush=True)
    sh = lambda c, k=1: h[c].shift(k)
    roll = lambda c, n, fn: h[c].transform(lambda s: getattr(s.shift().rolling(n, min_periods=1), fn)())
    F = pd.DataFrame(index=df.index)
    F["fig_last"] = sh("fig")
    F["fig_mean3"] = roll("fig", 3, "mean")
    F["fig_best5"] = roll("fig", 5, "max")
    F["fig_best_all"] = h["fig"].transform(lambda s: s.shift().cummax())
    F["behind_last"] = sh("behind")
    F["behind_mean3"] = roll("behind", 3, "mean")
    F["l3_rank_last"] = sh("l3_rank")
    F["l3_rank_mean3"] = roll("l3_rank", 3, "mean")
    F["l3_gap_mean3"] = roll("l3_gap", 3, "mean")
    F["fin_pct_last"] = sh("fin_pct")
    F["fin_pct_mean3"] = roll("fin_pct", 3, "mean")
    F["early_mean3"] = roll("early_pct", 3, "mean")
    F["early_last"] = sh("early_pct")
    F["mkt_lp_last"] = sh("mkt_lp")
    F["pop_last"] = sh("pop")
    F["mkt_lp_mean3"] = roll("mkt_lp", 3, "mean")
    F["starts"] = h.cumcount()
    F["win_rate"] = (h["Win"].cumsum() - df["Win"]) / F["starts"].where(F["starts"] > 0)
    F["place_rate"] = (h["placed"].cumsum() - df["placed"]) / F["starts"].where(F["starts"] > 0)
    F["earn_per_start"] = (h["prize"].transform(lambda s: s.fillna(0).cumsum()) - df["prize"].fillna(0)) / F["starts"].where(F["starts"] > 0)
    F["days_off"] = (df["date"] - sh("date")).dt.days
    F["dist_chg"] = df["dist"] - sh("dist")
    F["surf_switch"] = (df["turf"] != sh("turf")).astype(float).where(sh("turf").notna())
    F["cls_chg"] = df["cls"] - sh("cls")
    F["wt_chg"] = df["wt"] - sh("wt")
    F["first_start"] = (F["starts"] == 0).astype(float)
    # best figure at today's surface (from past starts on it)
    df["fig_t"] = df["fig"].where(df["turf"] == 1)
    df["fig_d"] = df["fig"].where(df["turf"] == 0)
    bt = h["fig_t"].transform(lambda s: s.shift().cummax())
    bd = h["fig_d"].transform(lambda s: s.shift().cummax())
    F["fig_best_surface"] = np.where(df["turf"] == 1, bt, bd)
    # today (known before the off)
    for c in ("age", "wt", "bw", "bw_chg", "field", "cls", "turf", "going_n", "dist"):
        F["today_" + c] = df[c]
    F["filly"] = df["sex"].isin(["牝"]).astype(float)
    F["gelding"] = df["sex"].isin(["セ"]).astype(float)
    F["draw_pct"] = (df["num"] - 1) / (df["field"] - 1).clip(lower=1)
    F["handicap"] = df["handicap"].notna().astype(float)
    df = pd.concat([df, F], axis=1).sort_values(["race", "num"]).reset_index(drop=True)
    print("  jockey / trainer rates ...", flush=True)
    df["jockey_rate"] = _rolling_rate(df, "jockey")
    df["trainer_rate"] = _rolling_rate(df, "trainer")
    df.to_pickle(CACHE)
    return df


FEATS = None
CACHE2 = BIG / "_benter_jra_factors.pkl"


# ------------------------------------------------------------------ factor 1: speed figures (v2)
def speed_factors(df):
    """Professional-style speed figures for every run, then each horse's history of them.
      par        median winning time, track x surface x distance (train years)
      class adj  how much faster each class level runs vs par (train years)
      variant    how fast that track / surface ran THAT DAY: the median over its races of
                 (winner's time - par - class adj) per 1000 m, shrunk on days with few races
      sfig       (par - time) per 1000 m + the variant (positive = faster than an average run that day)
    History (past runs only): last, best / mean of 3, best of 5, trend (last - mean of the 3 before),
    best at today's distance (+-200 m), best at today's track, best on today's going (good vs off),
    and the weight carried in the last run (the model fits the weight effect)."""
    if CACHE2.exists():
        return pd.read_pickle(CACHE2)
    print("  speed figures v2 (par, class, daily variant) ...", flush=True)
    df = df.copy()
    tr = (df["year"] <= YEARS["train"][1])
    w = df[(df["fin"] == 1) & df["secs"].notna()]
    par = w[w["year"] <= YEARS["train"][1]].groupby(["track", "surface", "dist"])["secs"].median().rename("par2")
    df = df.merge(par, on=["track", "surface", "dist"], how="left")
    df["rel"] = (df["secs"] - df["par2"]) / df["dist"] * 1000              # seconds per 1000 m slower than par
    win_rel = df[df["fin"] == 1]
    cls_adj = win_rel[win_rel["year"] <= YEARS["train"][1]].groupby("cls")["rel"].median().rename("cls_adj")
    df = df.merge(cls_adj, on="cls", how="left")
    df["cls_adj"] = df["cls_adj"].fillna(0.0)
    wr = df[df["fin"] == 1].assign(x=lambda d: d["rel"] - d["cls_adj"])
    day = wr.groupby([wr["date"], wr["track"], wr["surface"]])["x"].agg(["median", "size"]).reset_index()
    day["variant"] = day["median"] * day["size"] / (day["size"] + 2)            # shrunk: 2 races of prior at 0
    df = df.merge(day[["date", "track", "surface", "variant"]], on=["date", "track", "surface"], how="left")
    df["sfig"] = -(df["rel"] - df["variant"].fillna(0.0))
    df = df.sort_values(["horse", "date"]).reset_index(drop=True)
    h = df.groupby("horse")
    sh = h["sfig"].shift()
    F = pd.DataFrame(index=df.index)
    F["sfig_last"] = sh
    F["sfig_best3"] = h["sfig"].transform(lambda s: s.shift().rolling(3, min_periods=1).max())
    F["sfig_mean3"] = h["sfig"].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    F["sfig_best5"] = h["sfig"].transform(lambda s: s.shift().rolling(5, min_periods=1).max())
    prev3 = h["sfig"].transform(lambda s: s.shift(2).rolling(3, min_periods=1).mean())
    F["sfig_trend"] = sh - prev3
    F["wt_last"] = h["wt"].shift()
    # best at today's distance / track / going, from past runs only (expanding max over matching runs)
    def best_where(key):
        k = df[key]
        return df.assign(_k=k).groupby(["horse", "_k"])["sfig"].transform(lambda s: s.shift().cummax())
    df["dist_band"] = (df["dist"] / 200).round()
    F["sfig_best_dist"] = best_where("dist_band")
    F["sfig_best_track"] = best_where("track")
    df["going_off"] = (df["going_n"].fillna(0) >= 2).astype(int)
    F["sfig_best_going"] = best_where("going_off")
    out = pd.concat([df[["race", "num"]], F], axis=1)
    out.to_pickle(CACHE2)
    return out


CACHE3 = BIG / "_benter_jra_pace.pkl"
EARLY_K = 1.2           # seconds between the leader and the back of the field at the early call (heuristic)


# ------------------------------------------------------------------ factor 2: pace figures (v3)
def pace_factors(df):
    """Pace figures for every run, each horse's pace history, and TODAY's projected pace from the field.
    Race splits: the laptime file's first / last 3 furlongs (1998+; the 1986-97 laps are broken).
      race_early   (par first-3f - the race's first 3f): positive = a fast early pace
      late_fig     (par last-3f - the horse's own last 3f) + that day's late variant: closing speed on the clock
      early_fig    race_early - EARLY_K x the horse's early position share: how fast IT went early
      late_adj     late_fig with the pace it faced taken out (fast early paces slow everyone's finish)
    History: late_fig last / best 3 / mean 3, late_adj mean 3, early_fig mean 3, pace faced last time.
    Today (from the field's histories, known before the off): front-runners in the field, lone speed,
    projected early pace (the field's top-3 early figures), and style x projected pace."""
    if CACHE3.exists():
        return pd.read_pickle(CACHE3)
    print("  pace figures (laps, own closing splits, positions) ...", flush=True)
    lap = pd.read_csv(JRA / "19860105-20210731_laptime.csv", usecols=["レースID", "前半3ハロン", "上がり3ハロン"])
    lap.columns = ["race", "f3", "l3"]
    lap["f3"], lap["l3"] = pd.to_numeric(lap["f3"], errors="coerce"), pd.to_numeric(lap["l3"], errors="coerce")
    lap.loc[(lap["f3"] == lap["l3"]) | (lap["f3"] < 30) | (lap["f3"] > 45), "f3"] = np.nan    # broken old laps
    d = df[["race", "num", "date", "year", "track", "surface", "dist", "horse", "last3f", "early_pct", "field", "fin",
            "secs"]].merge(lap, on="race", how="left")
    tr = d["year"] <= YEARS["train"][1]
    key = ["track", "surface", "dist"]
    # races without usable laps (none before 2000, ~15% after): estimate the first 3f from the winner's
    # time and own last 3f -- the average pace before the last 600 m, scaled to 600 m -- with a linear
    # fit per surface x distance band on races that have laps (train years)
    w = d[d["fin"] == 1][["race", "secs", "last3f", "dist", "surface", "year", "f3"]].drop_duplicates("race")
    w["x"] = (w["secs"] - w["last3f"]) * 600 / (w["dist"] - 600).clip(lower=200)
    w["band"] = w["surface"].astype(str) + (w["dist"] // 400).astype(str)
    have = w["f3"].notna() & w["x"].notna()
    w["f3_est"] = np.nan
    fit_rows, r2 = [], []
    for b, g in w.groupby("band"):
        t = g[have.loc[g.index] & (g["year"] <= YEARS["train"][1])]
        if len(t) < 200:
            t = g[have.loc[g.index]]
        if len(t) < 50:
            continue
        coef = np.polyfit(t["x"], t["f3"], 1)
        w.loc[g.index, "f3_est"] = np.polyval(coef, g["x"])
        v = g[have.loc[g.index] & (g["year"] > YEARS["train"][1])]
        if len(v) > 30:
            r2.append((len(v), 1 - np.var(v["f3"] - np.polyval(coef, v["x"])) / np.var(v["f3"])))
    if r2:
        print(f"    first-3f estimate: out-of-sample R^2 {sum(n * r for n, r in r2) / sum(n for n, _ in r2):.2f} "
              f"(races with laps, after the train years)", flush=True)
    d = d.merge(w[["race", "f3_est"]], on="race", how="left")
    d["f3_src"] = np.where(d["f3"].notna(), "laps", np.where(d["f3_est"].notna(), "estimated", "none"))
    d["f3"] = d["f3"].fillna(d["f3_est"])
    d["l3"] = d.groupby("race")["last3f"].transform("median")          # the race's typical closing split (every race)
    race = d.drop_duplicates("race")
    par_f3 = race[tr.loc[race.index]].groupby(key)["f3"].median().rename("par_f3")
    par_l3 = d[tr].groupby(key)["last3f"].median().rename("par_l3")
    d = d.merge(par_f3, on=key, how="left").merge(par_l3, on=key, how="left")
    d["race_early"] = d["par_f3"] - d["f3"]
    lv = d.drop_duplicates("race").assign(x=lambda x: x["l3"] - x["par_l3"])
    day = lv.groupby(["date", "track", "surface"])["x"].agg(["median", "size"]).reset_index()
    day["late_var"] = day["median"] * day["size"] / (day["size"] + 2)
    d = d.merge(day[["date", "track", "surface", "late_var"]], on=["date", "track", "surface"], how="left")
    d["late_fig"] = d["par_l3"] - d["last3f"] + d["late_var"].fillna(0.0)
    d["early_fig"] = d["race_early"] - EARLY_K * d["early_pct"]
    t = d[tr & d["late_fig"].notna() & d["race_early"].notna()]
    beta = np.polyfit(t["race_early"], t["late_fig"], 1)[0] if len(t) > 1000 else 0.0
    d["late_adj"] = d["late_fig"] - beta * d["race_early"].fillna(0.0)
    d = d.sort_values(["horse", "date"]).reset_index(drop=True)
    h = d.groupby("horse")
    F = pd.DataFrame(index=d.index)
    F["pf_late_last"] = h["late_fig"].shift()
    F["pf_late_best3"] = h["late_fig"].transform(lambda s: s.shift().rolling(3, min_periods=1).max())
    F["pf_late_mean3"] = h["late_fig"].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    F["pf_late_adj_mean3"] = h["late_adj"].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    F["pf_early_mean3"] = h["early_fig"].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    F["pf_early_best3"] = h["early_fig"].transform(lambda s: s.shift().rolling(3, min_periods=1).max())
    F["pf_pace_faced_last"] = h["race_early"].shift()
    pos3 = h["early_pct"].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    out = pd.concat([d[["race", "num"]], F], axis=1)
    out["_pos3"] = pos3.to_numpy()
    # today's projected pace, from the field's histories
    g = out.groupby("race")
    front = (out["_pos3"] <= 0.2).astype(float)
    n_front = front.groupby(out["race"]).transform("sum")
    out["pf_front_runners"] = n_front
    out["pf_lone_speed"] = ((front > 0) & (n_front == 1)).astype(float)
    out["pf_speed_rivals"] = front * (n_front - 1)
    top3 = g["pf_early_mean3"].transform(lambda s: s.nlargest(3).mean())
    out["pf_proj_pace"] = top3
    closer = (out["_pos3"] >= 0.6).astype(float)
    out["pf_closer_x_pace"] = closer * (top3 - top3.mean())
    out["pf_speed_x_pace"] = front * (top3 - top3.mean())
    out = out.drop(columns="_pos3")
    print(f"    late-split pace slope {beta:.3f}; pace figures for {d['race_early'].notna().mean():.0%} of runs "
          f"(laps {(d['f3_src'] == 'laps').mean():.0%}, estimated {(d['f3_src'] == 'estimated').mean():.0%})", flush=True)
    out.to_pickle(CACHE3)
    return out


CACHE4 = BIG / "_benter_jra_debut.pkl"


def _rate(sub, who, window="1095D", prior=0.08, k=20.0, target="Win"):
    """Rolling (closed-left) shrunk rate of `target` for each `who` over `window`, by date; aligned to sub."""
    d = sub.groupby([who, "date"]).agg(st=(target, "size"), w=(target, "sum")).reset_index().sort_values([who, "date"])
    parts = []
    for key, g in d.groupby(who, sort=False):
        g = g.set_index("date")
        r = g[["st", "w"]].rolling(window, closed="left").sum().fillna(0)
        parts.append(pd.DataFrame({who: key, "date": g.index, "st": r["st"].to_numpy(), "w": r["w"].to_numpy()}))
    t = pd.concat(parts, ignore_index=True)
    m = sub[[who, "date"]].merge(t, on=[who, "date"], how="left")
    return ((m["w"] + prior * k) / (m["st"] + k)).to_numpy()


# ------------------------------------------------------------------ factor 3: first-time / lightly raced (v4)
def debut_factors(df):
    """First-time starters judged on what IS known: the trainer's record with debut runners (3 years),
    the owner's strength (1 year, every runner), east / west stable, debut body weight, age, month,
    newcomer race vs mixed field. Lightly raced horses: the debut figure and second-start improvement.
    Debut-only factors are NaN for raced horses, so a debut horse is compared with the debut horses in
    its own race (the within-race z-score skips NaN)."""
    if CACHE4.exists():
        return pd.read_pickle(CACHE4)
    print("  first-time starter factors ...", flush=True)
    extra = pd.read_csv(JRA / "19860105-20210731_race_result.csv", usecols=["レースID", "馬番", "馬主", "東西・外国・地方区分"],
                        low_memory=False)
    extra.columns = ["race", "num", "owner", "origin"]
    extra["num"] = pd.to_numeric(extra["num"], errors="coerce")
    d = df[["race", "num", "date", "Win", "trainer", "first_start", "starts", "today_bw", "today_age", "field",
            "cond"]].merge(extra.drop_duplicates(["race", "num"]), on=["race", "num"], how="left")
    deb = d[d["first_start"] == 1].copy()
    deb["trainer_debut_rate"] = _rate(deb, "trainer", "1095D", prior=0.07)
    d = d.merge(deb[["race", "num", "trainer_debut_rate"]], on=["race", "num"], how="left")
    d["owner_rate"] = _rate(d.assign(owner=d["owner"].fillna("?")), "owner", "365D", prior=0.07)
    out = pd.DataFrame({"race": d["race"], "num": d["num"]})
    isdeb = d["first_start"] == 1
    out["db_trainer_debut_rate"] = d["trainer_debut_rate"].where(isdeb)
    out["db_bw"] = d["today_bw"].where(isdeb)
    out["db_age"] = d["today_age"].where(isdeb)
    out["db_month"] = d["date"].dt.month.where(isdeb)
    out["db_newcomer_race"] = d["cond"].astype(str).str.contains("新馬").astype(float).where(isdeb)
    out["db_share_debut"] = isdeb.astype(float).groupby(d["race"]).transform("mean")
    out["owner_rate"] = d["owner_rate"]
    out["west_stable"] = (d["origin"] == "西").astype(float)
    out.to_pickle(CACHE4)
    return out


def lightly_raced(df):
    """Debut figure and second-start improvement for horses with 1-3 starts (NaN for the rest)."""
    few = df["starts"].between(1, 3)
    out = pd.DataFrame(index=df.index)
    if "sfig_last" in df:
        out["lr_fig_last"] = df["sfig_last"].where(few)
        out["lr_second_start_x_trend"] = (df["starts"] == 1).astype(float) * df.get("sfig_trend", 0).fillna(0)
    out["lr_second_start"] = (df["starts"] == 1).astype(float)
    return out


CACHE5 = BIG / "_benter_jra_prefs.pkl"


# ------------------------------------------------------------------ factors 4-5: preferences, connections, interactions (v5)
def pref_factors(df):
    """Each horse's form where today's race is run, from its past runs only: at the distance band (+-200 m),
    on the surface, on the going (good vs off), at the course, in today's direction (left / right-handed);
    recency-weighted form; jockey x trainer, jockey at the track, trainer at surface x distance."""
    if CACHE5.exists():
        return pd.read_pickle(CACHE5)
    print("  preference / connection factors ...", flush=True)
    extra = pd.read_csv(JRA / "19860105-20210731_race_result.csv", usecols=["レースID", "馬番", "右左回り・直線区分"], low_memory=False)
    extra.columns = ["race", "num", "turn"]
    extra["num"] = pd.to_numeric(extra["num"], errors="coerce")
    d = df[["race", "num", "date", "horse", "Win", "fin_pct", "fig", "dist", "turf", "going_n", "track", "jockey", "trainer"]]
    d = d.merge(extra.drop_duplicates(["race", "num"]), on=["race", "num"], how="left")
    d["dist_band"] = (d["dist"] / 200).round()
    d["going_off"] = (d["going_n"].fillna(0) >= 2).astype(int)
    d = d.sort_values(["horse", "date"]).reset_index(drop=True)
    out = pd.DataFrame({"race": d["race"], "num": d["num"]})

    def at(key, col):
        g = d.groupby(["horse", key])[col]
        return g.transform(lambda s: s.shift().expanding().mean()), d.groupby(["horse", key]).cumcount()
    for key, name in (("dist_band", "dist"), ("turf", "surface"), ("going_off", "going"), ("track", "course"), ("turn", "direction")):
        m, n = at(key, "fin_pct")
        out[f"pr_fin_{name}"] = m
        out[f"pr_runs_{name}"] = n
        out[f"pr_fig_{name}"] = at(key, "fig")[0]
    h = d.groupby("horse")
    out["pr_fin_ewm"] = h["fin_pct"].transform(lambda s: s.shift().ewm(halflife=2, min_periods=1).mean())
    out["pr_fig_ewm"] = h["fig"].transform(lambda s: s.shift().ewm(halflife=2, min_periods=1).mean())
    d["jt"] = d["jockey"].astype(str) + "|" + d["trainer"].astype(str)
    d["j_trk"] = d["jockey"].astype(str) + "|" + d["track"].astype(str)
    d["t_sd"] = d["trainer"].astype(str) + "|" + d["turf"].astype(str) + "|" + d["dist_band"].astype(str)
    for key, name in (("jt", "pr_jockey_trainer"), ("j_trk", "pr_jockey_track"), ("t_sd", "pr_trainer_surf_dist")):
        out[name] = _rate(d, key, "1095D", prior=0.07)
    out.to_pickle(CACHE5)
    return out


CACHE6 = BIG / "_benter_jra_curves.pkl"


def _run_sfig(df):
    """Each run's speed figure exactly as speed_factors builds it (par, class adjustment, daily variant)."""
    key = ["track", "surface", "dist"]
    w = df[(df["fin"] == 1) & df["secs"].notna() & (df["year"] <= YEARS["train"][1])]
    par = w.groupby(key)["secs"].median().rename("par2")
    d = df[["race", "num", "date", "year", "track", "surface", "dist", "secs", "fin", "cls"]].merge(par, on=key, how="left")
    d["rel"] = (d["secs"] - d["par2"]) / d["dist"] * 1000
    wr = d[(d["fin"] == 1) & (d["year"] <= YEARS["train"][1])]
    cls_adj = wr.groupby("cls")["rel"].median().rename("cls_adj")
    d = d.merge(cls_adj, on="cls", how="left")
    d["cls_adj"] = d["cls_adj"].fillna(0.0)
    x = d[d["fin"] == 1].assign(x=lambda e: e["rel"] - e["cls_adj"])
    day = x.groupby(["date", "track", "surface"])["x"].agg(["median", "size"]).reset_index()
    day["variant"] = day["median"] * day["size"] / (day["size"] + 2)
    d = d.merge(day[["date", "track", "surface", "variant"]], on=["date", "track", "surface"], how="left")
    d["sfig"] = -(d["rel"] - d["variant"].fillna(0.0))
    return d[["race", "num", "sfig"]]


# ------------------------------------------------------------------ factor 6: curves, age-adjusted form, form shape (v6)
def curve_factors(df):
    """v6 factors, from past runs only:
      age-adjusted figure   each run's figure minus the typical figure for its age x month (train years) --
                            young horses improve through the year; last / best of 3 / mean of 3
      distance curve        the horse's figures weighted by closeness to TODAY's distance
                            (weight exp(-|distance gap| / 400 m)), shrunk toward its overall mean
      going curve           the same for today's going (same good/off: weight 1, other: 0.3)
      form shape            slope of the figures over the last 5 runs; their spread (consistency)
      vs today's class par  best of the last 3 figures minus the typical winning figure at today's class"""
    if CACHE6.exists():
        return pd.read_pickle(CACHE6)
    print("  v6: age-adjusted figures, distance / going curves, form shape ...", flush=True)
    d = df[["race", "num", "date", "year", "horse", "age", "dist", "going_n", "cls", "fin"]].merge(_run_sfig(df), on=["race", "num"])
    d["age_m"] = d["age"] - np.where(d["year"] <= 2000, 1, 0)                 # modern age reckoning
    d["month"] = d["date"].dt.month
    tr = d["year"] <= YEARS["train"][1]
    am = d[tr].groupby(["age_m", "month"])["sfig"].mean().rename("par_am")
    d = d.merge(am, on=["age_m", "month"], how="left")
    d["sfig_aa"] = d["sfig"] - d["par_am"].fillna(d.loc[tr, "sfig"].mean())
    cp = d[tr & (d["fin"] == 1)].groupby("cls")["sfig"].median().rename("cls_par")
    d = d.merge(cp, on="cls", how="left")
    d["going_off"] = (d["going_n"].fillna(0) >= 2).astype(int)
    d = d.sort_values(["horse", "date"]).reset_index(drop=True)
    h = d.groupby("horse")
    F = pd.DataFrame({"race": d["race"], "num": d["num"]})
    F["cv_aa_last"] = h["sfig_aa"].shift()
    F["cv_aa_best3"] = h["sfig_aa"].transform(lambda s: s.shift().rolling(3, min_periods=1).max())
    F["cv_aa_mean3"] = h["sfig_aa"].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    best3 = h["sfig"].transform(lambda s: s.shift().rolling(3, min_periods=1).max())
    F["cv_vs_class_par"] = best3 - d["cls_par"]
    n = len(d)
    dist_curve, going_curve, slope5, sd5 = (np.full(n, np.nan) for _ in range(4))
    fig, dist, goff = d["sfig"].to_numpy(), d["dist"].to_numpy(float), d["going_off"].to_numpy()
    for idx in h.indices.values():
        if len(idx) < 2:
            continue
        for k in range(1, len(idx)):
            past = idx[:k]
            f = fig[past]
            ok = ~np.isnan(f)
            if not ok.any():
                continue
            f, pd_, pg = f[ok], dist[past][ok], goff[past][ok]
            i = idx[k]
            mean_all = f.mean()
            wd = np.exp(-np.abs(pd_ - dist[i]) / 400.0)
            dist_curve[i] = (wd @ f + 1.0 * mean_all) / (wd.sum() + 1.0)
            wg = np.where(pg == goff[i], 1.0, 0.3)
            going_curve[i] = (wg @ f + 1.0 * mean_all) / (wg.sum() + 1.0)
            last = f[-5:]
            if len(last) >= 3:
                x = np.arange(len(last))
                slope5[i] = np.polyfit(x, last, 1)[0]
                sd5[i] = last.std()
    F["cv_dist_curve"], F["cv_going_curve"], F["cv_slope5"], F["cv_sd5"] = dist_curve, going_curve, slope5, sd5
    F.to_pickle(CACHE6)
    return F


CACHE7 = BIG / "_benter_jra_v7.pkl"


# ------------------------------------------------------------------ factor 7: market residuals, connections, draw, weight (v7)
def market_factors(df):
    """v7 factors, past runs / known before the off only:
      ran vs market      each past run's (expected finish share from its popularity rank - actual finish share):
                         positive = ran better than the public expected; last and mean of 3
      jockey upgrade     today's jockey's 365-day win rate minus the last run's jockey's
      trainer form       the trainer's win rate over the last 30 days
      draw bias          win-rate edge of the draw third at track x surface x distance (train years, shrunk)
      weight / body      weight carried / body weight; today's body weight minus its weight in its best past run
      second up          the second run after a 90+ day break"""
    if CACHE7.exists():
        return pd.read_pickle(CACHE7)
    print("  v7: market residuals, jockey upgrade, trainer form, draw bias, weight ratio ...", flush=True)
    d = df[["race", "num", "date", "year", "horse", "Win", "fin", "pop", "field", "jockey_rate", "trainer", "track",
            "surface", "dist", "wt", "bw", "fig", "days_off"]].copy()
    d["exp_fin"] = (d["pop"] - 1) / (d["field"] - 1).clip(lower=1)
    d["act_fin"] = (d["fin"] - 1) / (d["field"] - 1).clip(lower=1)
    d["vs_mkt"] = d["exp_fin"] - d["act_fin"]
    d["trainer_30"] = _rate(d, "trainer", "30D", prior=0.07, k=10.0)
    d["draw3"] = np.minimum(((d["num"] - 1) / d["field"].clip(lower=1) * 3).astype(int), 2)
    key = ["track", "surface", "dist", "draw3"]
    tr = d[d["year"] <= YEARS["train"][1]]
    base = tr.groupby(["track", "surface", "dist"])["Win"].mean().rename("base")
    db = tr.groupby(key)["Win"].agg(["sum", "size"]).reset_index().merge(base, on=["track", "surface", "dist"])
    db["draw_edge"] = (db["sum"] + 30 * db["base"]) / (db["size"] + 30) - db["base"]
    d = d.merge(db[key + ["draw_edge"]], on=key, how="left")
    d = d.sort_values(["horse", "date"]).reset_index(drop=True)
    h = d.groupby("horse")
    F = pd.DataFrame({"race": d["race"], "num": d["num"]})
    F["mk_vs_mkt_last"] = h["vs_mkt"].shift()
    F["mk_vs_mkt_mean3"] = h["vs_mkt"].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    F["mk_jockey_upgrade"] = d["jockey_rate"] - h["jockey_rate"].shift()
    F["mk_trainer_30"] = d["trainer_30"]
    F["mk_draw_edge"] = d["draw_edge"]
    F["mk_wt_ratio"] = d["wt"] / d["bw"].where(d["bw"] > 300)
    # body weight in the best past run (by the run figure): expanding argmax via cummax tracking
    bw_best = np.full(len(d), np.nan)
    fig, bw = d["fig"].to_numpy(), d["bw"].to_numpy(float)
    for idx in h.indices.values():
        best_f, best_w = -np.inf, np.nan
        for i in idx:
            bw_best[i] = best_w
            if not np.isnan(fig[i]) and fig[i] > best_f:
                best_f, best_w = fig[i], bw[i]
    F["mk_bw_vs_best"] = d["bw"] - bw_best
    lay = (d["days_off"] >= 90).astype(int)
    runs_since = lay.groupby(d["horse"]).cumsum()
    since_break = d.groupby([d["horse"], runs_since]).cumcount()
    F["mk_second_up"] = ((runs_since > 0) & (since_break == 1)).astype(float)
    F.to_pickle(CACHE7)
    return F


CACHE8 = BIG / "_benter_jra_v8.pkl"
SIGNALS = ("sg_pace_victim", "sg_flattered_closer", "sg_soft_lead", "sg_compromised_closer", "sg_eyecatcher",
           "sg_hidden_run", "sg_stopped", "sg_stopped_fav", "sg_closer_beaten")


# ------------------------------------------------------------------ factor 8: pace and late-run signals (v8)
def signal_factors(df):
    """v8: pace and late-run signals, from the
    horse's PREVIOUS runs only:
      pace (last run; race early pace = par first 3f - its first 3f from the laps, fast / slow = the top / bottom
      quarter for surface x sprint/route on the train years; front = first-call share <= 0.25, back >= 0.5):
        pace victim            front, fast early, beaten (4th+)
        flattered closer       back, fast early, placed
        soft lead              front, slow early, placed
        compromised closer     back, slow early, beaten
      late run (4th corner -> wire):
        eye-catcher            gained 3+ places late, finished 4th-5th
        hidden run             gained 20%+ of the field late, finished in the back half
        stopped                top 3 at the 4th corner, lost 3+ places
        stopped favourite      favourite, lost 2+ places late, beaten
        closer beaten          top-2 closing split in the race, beaten
    plus each signal's count over the last 3 runs and the late gain as a share of the field (last, mean of 3)."""
    if CACHE8.exists():
        return pd.read_pickle(CACHE8)
    print("  v8: pace and late-run signals (pace victim, eye-catcher, hidden run, stopped ...) ...", flush=True)
    lap = pd.read_csv(JRA / "19860105-20210731_laptime.csv", usecols=["レースID", "前半3ハロン"])
    lap.columns = ["race", "f3"]
    lap["f3"] = pd.to_numeric(lap["f3"], errors="coerce")
    lap.loc[(lap["f3"] < 30) | (lap["f3"] > 45), "f3"] = np.nan
    d = df[["race", "num", "date", "year", "horse", "track", "surface", "dist", "field", "fin", "c4", "pop", "last3f",
            "early_pct"]].merge(lap.drop_duplicates("race"), on="race", how="left")
    tr = d["year"] <= YEARS["train"][1]
    key = ["track", "surface", "dist"]
    par = d[tr].drop_duplicates("race").groupby(key)["f3"].median().rename("par_f3")
    d = d.merge(par, on=key, how="left")
    d["race_early"] = d["par_f3"] - d["f3"]
    d["grp"] = d["surface"].astype(str) + (d["dist"] >= 1600).map({True: "R", False: "S"})
    races = d[tr].drop_duplicates("race")
    q = races.groupby("grp")["race_early"].quantile([0.25, 0.75]).unstack()
    d = d.merge(q.rename(columns={0.25: "q25", 0.75: "q75"}), left_on="grp", right_index=True, how="left")
    fast, slow = d["race_early"] >= d["q75"], d["race_early"] <= d["q25"]
    front, back = d["early_pct"] <= 0.25, d["early_pct"] >= 0.5
    placed, beaten = d["fin"] <= 3, d["fin"] >= 4
    gain = d["c4"] - d["fin"]
    span = (d["field"] - 1).clip(lower=1)
    l3r = d.groupby("race")["last3f"].rank(method="min")
    known = d["fin"].notna()
    s = pd.DataFrame(index=d.index)
    s["sg_pace_victim"] = front & fast & beaten
    s["sg_flattered_closer"] = back & fast & placed
    s["sg_soft_lead"] = front & slow & placed
    s["sg_compromised_closer"] = back & slow & beaten
    s["sg_eyecatcher"] = (gain >= 3) & d["fin"].isin([4, 5])
    s["sg_hidden_run"] = (gain / span >= 0.2) & ((d["fin"] - 1) / span >= 0.5)
    s["sg_stopped"] = (d["c4"] <= 3) & (-gain >= 3)
    s["sg_stopped_fav"] = (d["pop"] == 1) & (-gain >= 2) & beaten
    s["sg_closer_beaten"] = (l3r <= 2) & beaten
    s = s.astype(float).where(known)
    s["late_gain"] = (gain / span).where(d["c4"].notna())
    d = pd.concat([d[["race", "num", "horse", "date"]], s], axis=1).sort_values(["horse", "date"])
    h = d.groupby("horse")
    F = pd.DataFrame({"race": d["race"], "num": d["num"]})
    for c in SIGNALS:
        F[c] = h[c].shift()
        F[c + "_n3"] = h[c].transform(lambda x: x.shift().rolling(3, min_periods=1).sum())
    F["sg_late_gain_last"] = h["late_gain"].shift()
    F["sg_late_gain_mean3"] = h["late_gain"].transform(lambda x: x.shift().rolling(3, min_periods=1).mean())
    F = F.reset_index(drop=True)
    print("    last-run signal rates: " + ", ".join(f"{c[3:]} {F[c].mean():.1%}" for c in SIGNALS), flush=True)
    F.to_pickle(CACHE8)
    return F


RAW_FOR_TREES = ("today_dist", "today_cls", "today_field", "today_going_n", "today_age", "today_turf", "days_off", "starts")
# v9 (benter_jra.py residuals on v7_pl3_ens: a correction on these absolute values gained +0.0032 a race, 6 of 6
# years): raw body weight / change, weight carried / change, distance change, draw, month, jockey / trainer rates
RAW_V9 = ("today_bw", "today_bw_chg", "today_wt", "wt_chg", "dist_chg", "draw_pct", "month", "jockey_rate", "trainer_rate")


def features(df, version="v2"):
    """v1: the first-pass factors + missing flags. v2: + speed figures v2, missing flags only for
    first starts / few starts (the rest are field-average)."""
    cols = [c for c in df if c.startswith(("fig_", "behind_", "l3_", "fin_pct_", "early_", "mkt_lp_", "pop_last", "today_"))
            or c in ("starts", "win_rate", "place_rate", "earn_per_start", "days_off", "dist_chg", "surf_switch", "cls_chg",
                     "wt_chg", "first_start", "filly", "gelding", "draw_pct", "handicap", "jockey_rate", "trainer_rate")]
    if version != "v1":
        cols += [c for c in df if c.startswith("sfig_") or c == "wt_last"]
    if version in ("v3", "v4", "v5", "v6", "v7", "v8", "v9"):
        cols += [c for c in df if c.startswith("pf_")]
    if version in ("v6", "v7", "v8", "v9"):
        cols += [c for c in df if c.startswith("cv_")]
    if version in ("v7", "v8", "v9"):
        cols += [c for c in df if c.startswith("mk_")]
        if version == "v8":
            cols += [c for c in df if c.startswith("sg_")]
        gaps = {}
        for c in ("sfig_best3", "cv_dist_curve", "pf_late_best3"):
            if c in df:
                v = df[c]
                top = v.groupby(df["race"]).transform("max")
                second = v.groupby(df["race"]).transform(lambda s: s.nlargest(2).iloc[-1] if s.notna().sum() >= 2 else np.nan)
                gaps["gap_" + c] = np.where(v >= top, v - second, v - top)       # vs the best RIVAL
        df = df.assign(**gaps)
        cols += list(gaps)
    if version in ("v5", "v6", "v7", "v8", "v9"):
        cols += [c for c in df if c.startswith("pr_")]
        df = df.assign(ix_cls_x_fig=df["today_cls"] * df["sfig_mean3"], ix_age_x_dist=df["today_age"] * df["today_dist"],
                       ix_wt_x_dist=df["today_wt"] * df["today_dist"])
        cols += ["ix_cls_x_fig", "ix_age_x_dist", "ix_wt_x_dist"]
    if version in ("v4", "v5", "v6", "v7", "v8", "v9"):
        cols += [c for c in df if c.startswith(("db_", "lr_")) or c in ("owner_rate", "west_stable")]
    # never this race's own result: its closing split / early position / time / finish (post-race)
    cols = [c for c in cols if c not in ("fig_t", "fig_d", "l3_rank", "l3_gap", "early_pct", "fin_pct", "behind", "fig",
                                         "mkt_lp", "secs", "fin", "placed")]
    X = df[cols].astype(np.float64)
    miss = X.isna()
    g = X.groupby(df["race"])
    Z = ((X - g.transform("mean")) / g.transform("std")).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-4, 4)
    Z = Z.loc[:, X.std() > 0]
    miss_cols = [c for c in cols if miss[c].mean() >= 0.02] if version == "v1" else []
    M = miss[miss_cols].astype(np.float64)
    M = M - M.groupby(df["race"]).transform("mean")
    M.columns = [c + "__missing" for c in M.columns]
    if version != "v1":                                     # experience instead of missing flags
        for c, v in (("first_start", df["first_start"]), ("few_starts", (df["starts"] < 3).astype(float))):
            M[c + "_x"] = v - v.groupby(df["race"]).transform("mean")
    # a few non-linear terms Benter-style (squares of the main form factors)
    sq = Z[[c for c in ("fig_best5", "fig_mean3", "sfig_best3", "sfig_mean3", "fin_pct_mean3", "mkt_lp_last", "days_off")
            if c in Z]] ** 2
    sq = sq - sq.groupby(df["race"]).transform("mean")
    sq.columns = [c + "^2" for c in sq.columns]
    parts = [Z, M, sq]
    if version in ("v5", "v6", "v7", "v8", "v9"):                        # raw race conditions: trees build their own interactions
        raw = list(RAW_FOR_TREES) + (list(RAW_V9) if version == "v9" else [])
        if version == "v9":                         # residuals_v7: absolute levels the within-race z-scores lose
            df = df.assign(month=df["date"].dt.month)
        R = df[[c for c in raw if c in df]].astype(np.float64).fillna(-1)
        R.columns = ["raw_" + c for c in R.columns]
        parts.append(R)
    return pd.concat(parts, axis=1).astype(np.float32)


def prepare(factors):
    """The modelling frame (year >= 1990, sorted by race / num) with the factor set's columns, and X."""
    df = build()
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    if factors != "v1":
        df = df.merge(speed_factors(df), on=["race", "num"], how="left")
    if factors in ("v3", "v4", "v5", "v6", "v7", "v8", "v9"):
        df = df.merge(pace_factors(df), on=["race", "num"], how="left")
    if factors in ("v4", "v5", "v6", "v7", "v8", "v9"):
        df = df.merge(debut_factors(df), on=["race", "num"], how="left")
        df = pd.concat([df, lightly_raced(df)], axis=1)
    if factors in ("v5", "v6", "v7", "v8", "v9"):
        df = df.merge(pref_factors(df), on=["race", "num"], how="left")
    if factors in ("v6", "v7", "v8", "v9"):
        df = df.merge(curve_factors(df), on=["race", "num"], how="left")
    if factors in ("v7", "v8", "v9"):
        df = df.merge(market_factors(df), on=["race", "num"], how="left")
    if factors == "v8":
        df = df.merge(signal_factors(df), on=["race", "num"], how="left")
    df = df[df["year"] >= YEARS["train"][0]].sort_values(["race", "num"]).reset_index(drop=True)
    return df, features(df, factors)


def _lgb_weighted(X, win, w, start, gid, Xv, winv, startv, gidv, hp=None):
    """benter.fit_lgb with per-row (race) weights: recent years count more."""
    import lightgbm as lgb

    def obj(preds, data):
        p = B.softmax(preds, start, gid)
        return (p - data.get_label()) * w, np.maximum(p * (1 - p), 1e-6) * w

    def val(preds, data):
        p = B.softmax(preds, startv, gidv)
        return "race_ll", float(np.log(np.maximum(p[winv > 0], 1e-12)).mean()), True
    ds = lgb.Dataset(X, win, free_raw_data=False)
    dv = lgb.Dataset(Xv, winv, reference=ds)
    params = dict(objective=obj, learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0)
    params.update(hp or {})
    return lgb.train(params, ds, 3000, valid_sets=[dv], feval=val, callbacks=[lgb.early_stopping(150, verbose=False)])


def _lgb_pl3(X, fin, w, start, gid, Xv, winv, startv, gidv, k=3, hp=None, dist=None, lam=0.0):
    """LightGBM with a Plackett-Luce top-k objective: the winner chosen from the field, 2nd from the rest, 3rd
    from what's left -- three ordered choices per race instead of one (more signal per race). Validation is
    still the winner's log-likelihood.
    dist / lam (objective 'pl3d', Colle 2022's learning-to-rank point): also fit the BEATEN DISTANCES -- a within-race
    squared-error term pulling the race-centred score toward dist (minus the time behind the winner per km,
    standardised and race-centred; NaN = no time), weighted lam."""
    import lightgbm as lgb
    fin = np.where(np.isfinite(fin), fin, 99.0)
    if dist is not None and lam > 0:
        has = np.isfinite(dist)
        cnt = np.maximum(np.add.reduceat(has.astype(float), start), 1)[gid]

    def obj(preds, data):
        g = np.zeros_like(preds)
        hss = np.zeros_like(preds)
        for j in range(1, k + 1):
            alive = fin >= j
            s = np.where(alive, preds, -50.0)
            p = B.softmax(s, start, gid) * alive
            chosen = (fin == j).astype(float)
            g += p - chosen
            hss += p * (1 - p)
        if dist is not None and lam > 0:                      # the beaten-distance term
            sm = np.add.reduceat(np.where(has, preds, 0.0), start)[gid] / cnt
            r = np.where(has, (preds - sm) - dist, 0.0)
            g += lam * r
            hss += lam * has
        return g * w, np.maximum(hss, 1e-6) * w

    def val(preds, data):
        p = B.softmax(preds, startv, gidv)
        return "race_ll", float(np.log(np.maximum(p[winv > 0], 1e-12)).mean()), True
    ds = lgb.Dataset(X, (fin == 1).astype(float), free_raw_data=False)
    dv = lgb.Dataset(Xv, winv, reference=ds)
    params = dict(objective=obj, learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0)
    params.update(hp or {})
    return lgb.train(params, ds, 3000, valid_sets=[dv], feval=val, callbacks=[lgb.early_stopping(150, verbose=False)])


def _lgb_plfull(X, fin, w, start, gid, Xv, winv, startv, gidv, hp=None, kmax=0, dist=None, lam=0.0):
    """LightGBM on the FULL finishing order (Plackett-Luce over every placing: 1st from the field, 2nd from the
    rest, ... down to the last finisher; kmax > 0 stops after that many places). Closed form per race, no loop over
    places: with the rows in finishing order, D_j = sum of e^s over the horses not yet placed at stage j (a reverse
    cumulative sum), and for horse i ranked r_i:  grad_i = e^s_i * sum_{j<=r_i} 1/D_j - [i is chosen],
    hess_i = e^s_i * sum 1/D_j - e^2s_i * sum 1/D_j^2. Horses without a finish stay in every stage's field but are
    never chosen. Validation is still the winner's log-likelihood.
    dist / lam: also fit the BEATEN DISTANCES (a within-race squared-error term on the race-centred score, as in
    _lgb_pl3; dist = minus the distance behind the winner, standardised and race-centred; NaN = none), weight lam."""
    import lightgbm as lgb
    f = np.where(np.isfinite(fin) & (fin > 0), fin, 999.0)
    if dist is not None and lam > 0:
        has_d = np.isfinite(dist)
        cnt_d = np.maximum(np.add.reduceat(has_d.astype(float), start), 1)[gid]
    order = np.lexsort((f, gid))                              # by race, then finishing position
    g_s, f_s = gid[order], f[order]
    first_row = np.r_[True, g_s[1:] != g_s[:-1]]
    st = np.flatnonzero(first_row)
    pos_in_race = np.arange(len(order)) - np.repeat(st, np.diff(np.r_[st, len(order)]))
    ranked = f_s < 999
    if kmax:
        ranked &= pos_in_race < kmax
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))

    def obj(preds, data):
        s = preds[order]
        m = np.maximum.reduceat(s, st)
        e = np.exp(s - np.repeat(m, np.diff(np.r_[st, len(s)])))
        # D_j for each row as a stage: sum of e over this row and every row after it in the same race
        rev = e[::-1]
        g_rev = g_s[::-1]
        cs = np.cumsum(rev)
        base = np.r_[0.0, cs][np.r_[True, g_rev[1:] != g_rev[:-1]].nonzero()[0]]
        reset = np.repeat(base, np.diff(np.r_[np.flatnonzero(np.r_[True, g_rev[1:] != g_rev[:-1]]), len(rev)]))
        D = (cs - reset)[::-1]
        inv_d = np.where(ranked, 1.0 / D, 0.0)                # only ranked rows are stages where someone is chosen
        inv_d2 = np.where(ranked, 1.0 / D ** 2, 0.0)
        c1, c2 = np.cumsum(inv_d), np.cumsum(inv_d2)
        b1 = np.r_[0.0, c1][st]
        b2 = np.r_[0.0, c2][st]
        lens = np.diff(np.r_[st, len(s)])
        a1 = c1 - np.repeat(b1, lens)                          # sum of 1/D over stages up to this row
        a2 = c2 - np.repeat(b2, lens)
        # unranked rows sit in every ranked stage of their race: use the race's whole ranked-stage total
        tot1 = np.repeat(np.add.reduceat(inv_d, st), lens)
        tot2 = np.repeat(np.add.reduceat(inv_d2, st), lens)
        s1 = np.where(ranked, a1, tot1)
        s2 = np.where(ranked, a2, tot2)
        grad = (e * s1 - ranked)[inv]
        hess = np.maximum(e * s1 - e ** 2 * s2, 1e-6)[inv]
        if dist is not None and lam > 0:                      # the beaten-distance term (rows in the caller's order)
            sm = np.add.reduceat(np.where(has_d, preds, 0.0), start)[gid] / cnt_d
            grad = grad + lam * np.where(has_d, (preds - sm) - dist, 0.0)
            hess = hess + lam * has_d
        return grad * w, hess * w

    def val(preds, data):
        p = B.softmax(preds, startv, gidv)
        return "race_ll", float(np.log(np.maximum(p[winv > 0], 1e-12)).mean()), True
    ds = lgb.Dataset(X, (fin == 1).astype(float), free_raw_data=False)
    dv = lgb.Dataset(Xv, winv, reference=ds)
    params = dict(objective=obj, learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0)
    params.update(hp or {})
    return lgb.train(params, ds, 3000, valid_sets=[dv], feval=val, callbacks=[lgb.early_stopping(150, verbose=False)])


def _fit_stage2(F, win, start, gid):
    """Weights w maximising the likelihood of softmax(F @ w) (F: columns = log p_model, log p_public, ...)."""
    from scipy.optimize import minimize

    def f(wt):
        p = B.softmax(F @ wt, start, gid)
        return -np.log(np.maximum(p[win > 0], 1e-12)).sum(), -(F.T @ (win - p))
    x0 = np.zeros(F.shape[1])
    x0[1] = 1.0
    return minimize(f, x0, jac=True, method="L-BFGS-B").x


def main_walk(args):
    """Walk-forward (rolling) retraining, Benter-style: for each test year Y, the fundamental model is fitted on
    every year up to Y-2 (recent years weighted more: halving every --halflife years), stage 2 on year Y-1, and
    year Y is scored once. Simple stage 2 (model + public) and a richer one (+ public squared)."""
    df, X = prepare(args.factors)
    win = df["Win"].to_numpy(float)
    odds = df["odds"].to_numpy(float)
    q = 1 / odds
    races = df["race"].to_numpy()
    year = df["year"].to_numpy()
    fz = ((df["field"].to_numpy(float) - 12) / 4)
    cl = df["cls"].to_numpy(float)
    cz = np.nan_to_num((cl - np.nanmean(cl)) / np.nanstd(cl))
    hp = {k: v for k, v in (("num_leaves", args.leaves), ("learning_rate", args.lr), ("min_data_in_leaf", args.min_leaf)) if v}
    SG = None
    if all(c in df for c in SIGNALS):     # v8: last-run signal flags, relative to the race
        S0 = df[list(SIGNALS)].fillna(0.0)
        SG = (S0 - S0.groupby(df["race"]).transform("mean")).to_numpy(float)
    rows, wrows, probs, sig_rows = [], [], [], []
    for Y in range(args.first, YEARS["test"][1] + 1):
        tr, va, te = year <= Y - 2, year == Y - 1, year == Y
        if not (te.any() and va.any()):
            continue
        S = {}
        for k, m in (("tr", tr), ("va", va), ("te", te)):
            st, gd = B.bounds(races[m])
            qq = q[m] / np.add.reduceat(q[m], st)[gd]
            S[k] = (st, gd, np.log(qq))
        wt = 0.5 ** ((Y - 2 - year[tr]) / args.halflife) if args.halflife else np.ones(tr.sum())
        print(f"  {Y}: training on {int(tr.sum()):,} starters (to {Y - 2}), stage 2 on {Y - 1} ...", flush=True)
        if args.objective == "plfull":                       # the FULL finishing order (Plackett-Luce, every place)
            fin = df["fin"].to_numpy(float)
            gbm = _lgb_plfull(X.values[tr], fin[tr], wt, S["tr"][0], S["tr"][1], X.values[va], win[va], S["va"][0],
                              S["va"][1], hp=hp, kmax=args.pl_k)
        elif args.objective in ("pl3", "pl3d"):
            fin = df["fin"].to_numpy(float)
            dist = None
            if args.objective == "pl3d":                      # the finishing order AND the beaten distances
                beh = -(df["behind"] / df["dist"] * 1000).to_numpy(float)       # minus seconds behind per km
                beh = beh - pd.Series(beh).groupby(races).transform("mean").to_numpy()
                beh = beh / np.nanstd(beh[tr])
                dist = beh[tr]
            gbm = _lgb_pl3(X.values[tr], fin[tr], wt, S["tr"][0], S["tr"][1], X.values[va], win[va], S["va"][0], S["va"][1],
                           hp=hp, dist=dist, lam=args.lam)
        else:
            gbm = _lgb_weighted(X.values[tr], win[tr], wt, S["tr"][0], S["tr"][1], X.values[va], win[va], S["va"][0], S["va"][1], hp=hp)
        out = {"year": Y, "races": len(S["te"][0])}
        lpm = {k: np.log(B.softmax(gbm.predict(X.values[m], num_threads=6), S[k][0], S[k][1])) for k, m in (("va", va), ("te", te))}
        if args.ensemble:
            # a conditional logit on the same years, as a second fundamental opinion: stage 2 weighs the two
            # (rows are already z-scored within race; trees' raw_* columns are not, so the logit drops them)
            lin = [i for i, c in enumerate(X.columns) if not c.startswith("raw_")]
            Xl = X.values[:, lin].astype(np.float64)
            bcl = B.fit_clogit(Xl[tr], win[tr], S["tr"][0], S["tr"][1], l2=1e-3)
            lpc = {k: np.log(B.softmax(Xl[m] @ bcl, S[k][0], S[k][1])) for k, m in (("va", va), ("te", te))}
        st, gd, lpub = S["te"]
        # public alone (fitted power) -- fitted on Y-1
        bp = B.fit_public(S["va"][2], win[va], S["va"][0], S["va"][1])
        ll_pub = np.log(B.softmax(bp * lpub, st, gd)[win[te] > 0]).mean()
        out["public LL/race"] = ll_pub
        # rich2: the weights may vary with field size and class, plus a model x public term
        ctx = {k: (fz[m], cz[m]) for k, m in (("va", va), ("te", te))}
        stages = [("simple", lambda k, lm, lp: np.c_[lm, lp]), ("rich", lambda k, lm, lp: np.c_[lm, lp, lp ** 2]),
                  ("rich2", lambda k, lm, lp: np.c_[lm, lp, lp ** 2, lm * ctx[k][0], lp * ctx[k][0], lm * ctx[k][1],
                                                    lp * ctx[k][1], lm * lp])]
        if args.ensemble:
            stages.append(("ens", lambda k, lm, lp: np.c_[lm, lp, lp ** 2, lpc[k]]))
        if SG is not None:                 # the v8 signals straight into stage 2, next to the public
            sgk = {k: SG[m] for k, m in (("va", va), ("te", te))}
            base = stages[-1][1] if args.ensemble else stages[1][1]
            stages.append(("sig", lambda k, lm, lp, base=base: np.c_[base(k, lm, lp), sgk[k]]))
        P = {}
        for label, cols in stages:
            w2 = _fit_stage2(cols("va", lpm["va"], S["va"][2]), win[va], S["va"][0], S["va"][1])
            P[label] = p = B.softmax(cols("te", lpm["te"], lpub) @ w2, st, gd)
            out[f"gain {label}"] = np.log(p[win[te] > 0]).mean() - ll_pub
            if label == "ens":
                out["clogit weight"] = w2[3]
            if label == "sig":
                sig_rows.append(dict(zip(SIGNALS, w2[-len(SIGNALS):]), year=Y))
            if label == "rich":
                out["model weight"] = w2[0]
        # the bets (and the saved chances, p_comb) use the ensemble's stage 2 when there is one
        p = P["ens" if "ens" in P else "rich"]
        probs.append(pd.DataFrame({"race": races[te], "num": df.loc[te, "num"].to_numpy(), "year": Y, "odds": odds[te],
                                   "Win": win[te], "fin": df.loc[te, "fin"].to_numpy(float), "field": df.loc[te, "field"].to_numpy(),
                                   "cls": df.loc[te, "cls"].to_numpy(), "p_comb": p, "p_pub": B.softmax(bp * lpub, st, gd),
                                   "p_fund": np.exp(lpm["te"]), **{f"p_{k}": v for k, v in P.items()}}))
        ev = p * odds[te] - 1
        for thr in (0.0, 0.05, 0.10):
            m = ev > thr
            n = int(m.sum())
            ret = float((odds[te] * win[te])[m].sum())
            wrows.append({"year": Y, "edge >": f"{thr:+.0%}", "bets": n, "wins": int(win[te][m].sum()),
                          "expected": float(p[m].sum()), "staked": n, "returned": ret})
        out["fundamental R2"] = B.r2(np.log(np.exp(lpm["te"])[win[te] > 0]).sum(), float(np.log(np.diff(np.r_[st, te.sum()])).sum()))
        rows.append(out)
        print("    " + ", ".join(f"{k} {v:.5f}" if isinstance(v, float) else f"{k} {v}" for k, v in out.items()), flush=True)
    t = pd.DataFrame(rows)
    w = pd.DataFrame(wrows)
    pd.set_option("display.width", 200)
    print(f"\nWALK-FORWARD ({args.factors}, objective {args.objective}, half-life {args.halflife or 'none'} years): each year scored by a model "
          "fitted only on earlier years")
    print(t.round(5).to_string(index=False))
    print("\nmean gain per race: " + ", ".join(f"{c[5:]} {t[c].mean():+.5f}" for c in t if c.startswith("gain "))
          + f"; years positive (rich): {(t['gain rich'] > 0).sum()} of {len(t)}" + (f", settings {hp}" if hp else ""))
    if sig_rows:
        sr = pd.DataFrame(sig_rows).set_index("year")
        print("\nSTAGE-2 SIGNAL WEIGHTS (sig): log-chance change for a horse with the signal last time, on top of the "
              "public + model;\n> 0 = the public underrates it. mean, and years > 0:")
        print(pd.DataFrame({"mean": sr.mean(), "years > 0": (sr > 0).sum(), "of": len(sr)}).round(3).to_string())
    if len(w):
        g = w.groupby("edge >")[["bets", "wins", "expected", "staked", "returned"]].sum()
        g["roi"] = g["returned"] / g["staked"] - 1
        print(f"\nWIN BETS on the {'ens' if args.ensemble else 'rich'} combined chances (flat 1 unit, final odds), all walk-forward years:")
        print(g.round(3).to_string())
        print(w.assign(roi=lambda d: d["returned"] / d["staked"] - 1).round(3).to_string(index=False))
    tag = args.factors + ("" if args.objective == "win" else "_" + args.objective) \
        + "".join(f"_{k}{v:g}" for k, v in (("nl", args.leaves), ("lr", args.lr), ("ml", args.min_leaf)) if v) \
        + ("_ens" if args.ensemble else "")
    t.to_csv(OUT / f"walk_{tag}_hl{args.halflife}.csv", index=False)
    if probs:
        pd.concat(probs, ignore_index=True).to_pickle(OUT / f"walk_probs_{tag}{'' if args.halflife == 6 else f'_hl{args.halflife:g}'}.pkl")


def main_fit(args):
    df, X = prepare(args.factors)
    df["split"] = np.select([df["year"] <= YEARS["train"][1], df["year"] <= YEARS["validate"][1]], ["train", "validate"], "test")
    win = df["Win"].to_numpy(float)
    q = 1 / df["odds"].to_numpy(float)
    races = df["race"].to_numpy()
    S = {}
    for k in YEARS:
        m = (df["split"] == k).to_numpy()
        st, gd = B.bounds(races[m])
        qq = q[m] / np.add.reduceat(q[m], st)[gd]
        S[k] = {"X": X.values[m], "win": win[m], "start": st, "gid": gd, "lpub": np.log(qq), "races": len(st),
                "logn": float(np.log(np.diff(np.r_[st, m.sum()])).sum()), "m": m}
    print(f"{X.shape[1]} features; races: " + ", ".join(f"{k} {S[k]['races']:,}" for k in S), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va, te = S["train"], S["validate"], S["test"]
    best = None
    for l2 in (0.1, 1.0, 10.0):
        b = B.fit_clogit(tr["X"], tr["win"], tr["start"], tr["gid"], l2=l2 * 1e-3)
        llv = B.loglik(B.softmax(va["X"] @ b, va["start"], va["gid"]), va["win"], va["start"])
        print(f"  clogit l2={l2:<5} validate LL/race {llv / va['races']:.4f}", flush=True)
        if best is None or llv > best[0]:
            best = (llv, l2, b)
    _, l2, b = best
    print("  LightGBM (grouped softmax) ...", flush=True)
    gbm = B.fit_lgb(tr["X"], tr["win"], tr["start"], tr["gid"], va["X"], va["win"], va["start"], va["gid"])
    rows = []
    for name, score in (("clogit", lambda Xm: Xm @ b), ("lightgbm", lambda Xm: gbm.predict(Xm, num_threads=6))):
        lpm_v = np.log(B.softmax(score(va["X"]), va["start"], va["gid"]))
        lpm_t = np.log(B.softmax(score(te["X"]), te["start"], te["gid"]))
        a, bb = B.fit_combine(lpm_v, va["lpub"], va["win"], va["start"], va["gid"])
        bp = B.fit_public(va["lpub"], va["win"], va["start"], va["gid"])
        for label, p in (("fundamental only", np.exp(lpm_t)), ("public only (fitted power)", B.softmax(bp * te["lpub"], te["start"], te["gid"])),
                         ("combined", B.softmax(a * lpm_t + bb * te["lpub"], te["start"], te["gid"]))):
            ll = B.loglik(p, te["win"], te["start"])
            rows.append({"model": name, "on test (2017-21)": label, "LL/race": ll / te["races"], "R2": B.r2(ll, te["logn"])})
        rows[-1]["a (model)"], rows[-1]["b (public)"] = a, bb
        if name == "lightgbm":
            yr = df.loc[te["m"], "year"].to_numpy()
            pw, cw = B.softmax(bp * te["lpub"], te["start"], te["gid"]), B.softmax(a * lpm_t + bb * te["lpub"], te["start"], te["gid"])
            win_t = te["win"] > 0
            per_year = pd.DataFrame({"year": yr[win_t], "pub": np.log(pw[win_t]), "comb": np.log(cw[win_t])}).groupby("year").agg(
                races=("pub", "size"), public=("pub", "mean"), combined=("comb", "mean"))
            per_year["gain / race"] = per_year["combined"] - per_year["public"]
        json.dump({"a": a, "b": bb, "public_power": bp}, open(OUT / f"combine_{name}.json", "w"), indent=1)
        np.save(OUT / f"test_lp_{name}.npy", lpm_t)
    t = pd.DataFrame(rows)
    pub = t[t["on test (2017-21)"].str.startswith("public")].groupby("model")["LL/race"].first()
    t["gain over public / race"] = t["LL/race"] - t["model"].map(pub)
    json.dump({"features": list(X.columns), "coef": b.tolist(), "l2": l2}, open(OUT / "clogit.json", "w"))
    gbm.save_model(str(OUT / "lightgbm.txt"))
    pd.set_option("display.width", 200)
    print("\nOUT OF SAMPLE (test = 2017-2021, never used for fitting):")
    print(t.round(5).to_string(index=False))
    print("\nBY TEST YEAR (LightGBM combined vs public, LL per race):")
    print(per_year.round(5).to_string())
    print("\nlargest conditional-logit weights (per within-race SD):")
    print(pd.Series(b, index=X.columns).sort_values(key=np.abs, ascending=False).head(25).round(3).to_string())
    t.to_csv(OUT / f"report_{args.factors}.csv", index=False)


# ------------------------------------------------------------------ phase 3: wagering simulation
def _test_frame():
    """The test-split rows in the order main_fit scored them (year >= 1990, sorted by race, num)."""
    df = build()
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    df = df[df["year"] >= YEARS["train"][0]].sort_values(["race", "num"]).reset_index(drop=True)
    return df[df["year"] >= YEARS["test"][0]][["race", "num", "date", "year", "odds", "Win"]].reset_index(drop=True)


def _kelly_run(t, p, fraction, max_race=0.20, min_edge=0.0):
    """Sequential fractional Kelly over races in date order: each horse with p*odds - 1 > min_edge gets
    fraction * (p*odds - 1) / (odds - 1) of the bankroll (scaled down if a race's total passes max_race)."""
    bank, peak, max_dd, bets, staked = 1.0, 1.0, 0.0, 0, 0.0
    curve = []
    d = t.assign(p=p)
    for (date, race), g in d.sort_values(["date", "race"]).groupby(["date", "race"], sort=False):
        o = g["odds"].to_numpy()
        e = g["p"].to_numpy() * o - 1
        f = np.where(e > min_edge, fraction * e / (o - 1), 0.0)
        if f.sum() > max_race:
            f *= max_race / f.sum()
        if f.sum() <= 0:
            continue
        stake = f * bank
        ret = (stake * o * g["Win"].to_numpy()).sum()
        bank += ret - stake.sum()
        bets += int((f > 0).sum())
        staked += stake.sum()
        peak = max(peak, bank)
        max_dd = max(max_dd, 1 - bank / peak)
        curve.append((date, bank))
    return {"final bankroll (x start)": bank, "max drawdown": max_dd, "bets": bets, "turnover (x start)": staked}, curve


def main_wager(args):
    name = args.model
    lpm = np.load(OUT / f"test_lp_{name}.npy")
    c = json.load(open(OUT / f"combine_{name}.json"))
    t = _test_frame()
    if len(t) != len(lpm):
        raise SystemExit(f"test rows {len(t)} != saved scores {len(lpm)} -- re-run 'fit' first")
    st, gd = B.bounds(t["race"].to_numpy())
    q = 1 / t["odds"].to_numpy(float)
    lpub = np.log(q / np.add.reduceat(q, st)[gd])
    P = {"combined": B.softmax(c["a"] * lpm + c["b"] * lpub, st, gd),
         "public only (control)": B.softmax(c["public_power"] * lpub, st, gd),
         "fundamental only": np.exp(lpm)}
    pd.set_option("display.width", 200)
    print(f"JRA {YEARS['test'][0]}-{YEARS['test'][1]}: {t['race'].nunique():,} races, {len(t):,} starters; model '{name}' "
          f"(combined a={c['a']:.3f}, b={c['b']:.3f}). Final odds; JRA takeout on win ~20%.")
    rows = []
    for label, p in P.items():
        ev = p * t["odds"].to_numpy() - 1
        for thr in (0.0, 0.05, 0.10, 0.20, 0.30, 0.50):
            m = ev > thr
            n = int(m.sum())
            if not n:
                continue
            ret = (t["odds"].to_numpy() * t["Win"].to_numpy())[m].sum()
            rows.append({"chances": label, "bet if edge >": f"{thr:+.0%}", "bets": n, "per race": n / t["race"].nunique(),
                         "wins": int(t["Win"].to_numpy()[m].sum()), "expected wins": float(p[m].sum()),
                         "roi (flat)": ret / n - 1})
    flat = pd.DataFrame(rows)
    print("\nFLAT 1-UNIT BETS on every horse whose expected return passes the edge:")
    print(flat.round(3).to_string(index=False))
    # where does it come from: the combined model's +5% bets by odds band and by year
    p = P["combined"]
    ev = p * t["odds"].to_numpy() - 1
    sel = t[ev > 0.05].assign(ret=lambda d: d["odds"] * d["Win"])
    sel["odds band"] = pd.cut(sel["odds"] - 1, [0, 3, 8, 20, 1e9], labels=["<3-1", "3-8", "8-20", "20+"], right=False).astype(str)
    for by in ("odds band", "year"):
        g = sel.groupby(by).agg(bets=("ret", "size"), wins=("Win", "sum"), roi=("ret", "mean"))
        g["roi"] -= 1
        print(f"\ncombined, edge > +5%, by {by}:")
        print(g.round(3).to_string())
    print("\nFRACTIONAL KELLY (bankroll 1.0, races in date order, at most 20% of the bankroll per race):")
    krows, curves = [], {}
    for label in ("combined", "public only (control)"):
        for frac in (0.25, 0.5):
            r, curve = _kelly_run(t, P[label], frac)
            krows.append({"chances": label, "kelly fraction": frac, **r})
            curves[f"{label} {frac}"] = curve
    print(pd.DataFrame(krows).round(4).to_string(index=False))
    flat.to_csv(OUT / f"wager_{name}.csv", index=False)
    json.dump({k: [(str(d.date()), b) for d, b in v] for k, v in curves.items()}, open(OUT / f"wager_curves_{name}.json", "w"))
    print("\nCaveats: final odds (a real bet goes in before they settle); JRA pools are huge, so a small bettor's own "
          "price impact is ignored; no rebates.")


# ------------------------------------------------------------------ exotics from the combined chances
def _orders(n, k):
    import itertools
    return np.array(list(itertools.permutations(range(n), k)))


def _harv(p, o, l2=1.0, l3=1.0):
    q2, q3 = p ** l2, p ** l3
    a = o[:, 0]
    pr = p[a] * q2[o[:, 1]] / (q2.sum() - q2[a])
    if o.shape[1] == 3:
        pr = pr * q3[o[:, 2]] / (q3.sum() - q3[a] - q3[o[:, 1]])
    return pr


def _exotic_races(probs):
    """Per race: numbers, combined / public chances, public money shares, and the winning exacta / trifecta
    (horse numbers) with their payouts per 1 yen (JRA odds file, 2002+; dead heats left out)."""
    o = pd.read_csv(JRA / "19860105-20210731_odds.csv", low_memory=False,
                    usecols=["レースID", "馬単1_組合せ1", "馬単1_組合せ2", "馬単1_オッズ", "馬単2_オッズ",
                             "三連単1_組合せ1", "三連単1_組合せ2", "三連単1_組合せ3", "三連単1_オッズ", "三連単2_オッズ"])
    o.columns = ["race", "e1", "e2", "epay", "epay2", "t1", "t2", "t3", "tpay", "tpay2"]
    o = o.set_index("race")
    out = []
    for race, g in probs.groupby("race", sort=False):
        if race not in o.index:
            continue
        r = o.loc[race]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        nums = g["num"].to_numpy(int)
        pos = {n: i for i, n in enumerate(nums)}
        item = {"race": race, "year": int(g["year"].iat[0]), "p_comb": g["p_comb"].to_numpy(), "p_pub": g["p_pub"].to_numpy(),
                "share": (1 / g["odds"]).to_numpy() / (1 / g["odds"]).sum()}
        try:
            if pd.notna(r["epay"]) and pd.isna(r["epay2"]):
                item["ex"] = ((pos[int(r["e1"])], pos[int(r["e2"])]), r["epay"] / 100.0)
            if pd.notna(r["tpay"]) and pd.isna(r["tpay2"]):
                item["tri"] = ((pos[int(r["t1"])], pos[int(r["t2"])], pos[int(r["t3"])]), r["tpay"] / 100.0)
        except (KeyError, ValueError):
            pass
        out.append(item)
    return out


def main_exotics(args):
    """Exactas / trifectas priced from the walk-forward combined chances (discounted Harville; exponents fitted on
    the first two walk years), payouts estimated by a model of JRA's winning payouts (public Harville + leg chances,
    fitted on the same two years), bets on later years settled at the real payouts. The public's chances through the
    same pipeline are the control."""
    from scipy.optimize import minimize
    probs = pd.read_pickle(OUT / f"walk_probs_{args.factors}.pkl")
    races = _exotic_races(probs)
    years = sorted({r["year"] for r in races})
    fit_years, test_years = set(years[:2]), set(years[2:])
    print(f"{len(races):,} walk-forward races with exotic payoffs; fit {sorted(fit_years)}, test {sorted(test_years)}", flush=True)
    cache = {}

    def orders(n, k):
        if (n, k) not in cache:
            cache[(n, k)] = _orders(n, k)
        return cache[(n, k)]
    fit = [r for r in races if r["year"] in fit_years]
    # discount exponents on the fit years (likelihood of the real 1-2-3 under the combined chances)
    def nll(x):
        s = 0.0
        for r in fit:
            if "tri" not in r:
                continue
            p = r["p_comb"] / r["p_comb"].sum()
            o = np.array([r["tri"][0]])
            s -= np.log(max(_harv(p, o, x[0], x[1])[0], 1e-12))
        return s
    l2, l3 = minimize(nll, [0.8, 0.65], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 0.5}).x
    print(f"discount exponents (JRA, combined chances): 2nd {l2:.3f}, 3rd {l3:.3f}", flush=True)
    pd.set_option("display.width", 200)
    for kind, k in (("ex", 2), ("tri", 3)):
        # payout model: log payout of the winning combination ~ public Harville + leg public chances + field size
        rows = []
        for r in fit:
            if kind not in r:
                continue
            o = np.array([r[kind][0]])
            f = [np.log(_harv(r["share"], o)[0])] + [np.log(r["p_pub"][o[0, j]]) for j in range(k)] + [len(r["share"])]
            rows.append(f + [np.log(r[kind][1])])
        A = np.array(rows)
        Xf = np.c_[np.ones(len(A)), A[:, :-1]]
        beta, *_ = np.linalg.lstsq(Xf, A[:, -1], rcond=None)
        resid = A[:, -1] - Xf @ beta
        smear = float(np.mean(np.exp(resid)))
        print(f"\n{'EXACTA' if kind == 'ex' else 'TRIFECTA'}: payout model R^2 on the fit years {1 - resid.var() / A[:, -1].var():.3f}", flush=True)
        res = []
        for src in ("p_comb", "p_pub"):
            stats = {t: [0, 0.0, 0, 0.0] for t in ("ev>=1.0", "ev>=1.1", "ev>=1.2", "ev>=1.5", "best/race ev>=1.1")}
            by_year = {}
            for r in races:
                if r["year"] not in test_years or kind not in r:
                    continue
                n = len(r["share"])
                o = orders(n, k)
                p = r[src] / r[src].sum()
                prob = _harv(p, o, l2, l3 if k == 3 else 1.0)
                feats = np.column_stack([np.ones(len(o)), np.log(_harv(r["share"], o))]
                                        + [np.log(r["p_pub"][o[:, j]]) for j in range(k)] + [np.full(len(o), n)])
                pay = np.exp(feats @ beta) * smear
                ev = prob * pay
                hit = np.all(o == np.array(r[kind][0]), axis=1)
                for t, thr in (("ev>=1.0", 1.0), ("ev>=1.1", 1.1), ("ev>=1.2", 1.2), ("ev>=1.5", 1.5)):
                    m = ev >= thr
                    stats[t][0] += int(m.sum())
                    stats[t][1] += float(r[kind][1] if (m & hit).any() else 0.0)
                    stats[t][2] += int((m & hit).any())
                    stats[t][3] += float(prob[m].sum())
                    if t == "ev>=1.1":
                        y = by_year.setdefault(r["year"], [0, 0.0])
                        y[0] += int(m.sum())
                        y[1] += float(r[kind][1] if (m & hit).any() else 0.0)
                j = int(np.argmax(ev))
                if ev[j] >= 1.1:
                    stats["best/race ev>=1.1"][0] += 1
                    stats["best/race ev>=1.1"][1] += float(r[kind][1] if hit[j] else 0.0)
                    stats["best/race ev>=1.1"][2] += int(hit[j])
                    stats["best/race ev>=1.1"][3] += float(prob[j])
            for t, (nb, ret, hits, exp) in stats.items():
                res.append({"chances": "combined (ours)" if src == "p_comb" else "public (control)", "rule": t, "bets": nb,
                            "hits": hits, "expected hits": round(exp, 1), "roi": ret / nb - 1 if nb else np.nan})
            if src == "p_comb":
                yr = pd.DataFrame([{"year": y, "bets": v[0], "roi": v[1] / v[0] - 1 if v[0] else np.nan} for y, v in sorted(by_year.items())])
        print(pd.DataFrame(res).round(3).to_string(index=False))
        print("  combined, ev >= 1.1, by year:\n" + yr.round(3).to_string(index=False))


RES_VARS = {   # residual table variables: name -> (column, bins or None for categories)
    "track": ("track", None), "surface": ("surface", None), "distance (m)": ("dist", [0, 1300, 1700, 2100, 2500, 9999]),
    "going (0 firm .. 3 heavy)": ("going_n", None), "class": ("cls", None), "field size": ("field", [0, 10, 13, 16, 99]),
    "age": ("age", [0, 2, 3, 4, 5, 99]), "sex": ("sex", None), "weight carried (kg)": ("wt", [0, 52, 54, 56, 58, 99]),
    "weight change": ("wt_chg", [-99, -1.5, -0.5, 0.5, 1.5, 99]), "body weight (kg)": ("bw", [0, 440, 470, 500, 530, 999]),
    "body weight change": ("bw_chg", [-99, -10, -3, 3, 10, 99]), "draw (share of field)": ("draw_pct", [-1, 0.2, 0.4, 0.6, 0.8, 1.1]),
    "days off": ("days_off", [0, 14, 28, 56, 120, 9999]), "starts": ("starts", [-1, 0, 2, 5, 10, 20, 999]),
    "jockey 365-day win rate": ("jockey_rate", [0, 0.05, 0.08, 0.12, 0.16, 1]),
    "trainer 365-day win rate": ("trainer_rate", [0, 0.05, 0.08, 0.12, 1]), "handicap race": ("handicap", None),
    "popularity rank": ("pop", [0, 1, 2, 3, 5, 8, 99]), "month": ("month", None),
    "class change": ("cls_chg", [-99, -0.5, 0.5, 99]), "distance change (m)": ("dist_chg", [-9999, -300, -100, 100, 300, 9999]),
    "model vs public (log ratio)": ("gap", [-9, -0.3, -0.1, 0.1, 0.3, 9]),
    "jockey (top 15 by rides)": ("jockey_top", None), "trainer (top 15 by runners)": ("trainer_top", None),
}


def _res_frame(tag):
    probs = pd.read_pickle(OUT / f"walk_probs_{tag}.pkl")
    df = build()
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    keep = ["race", "num", "track", "surface", "dist", "going_n", "age", "sex", "wt", "wt_chg", "bw", "bw_chg", "draw_pct",
            "days_off", "starts", "jockey_rate", "trainer_rate", "handicap", "pop", "date", "cls_chg", "dist_chg", "jockey",
            "trainer"]
    d = probs.merge(df[[c for c in keep if c in df]], on=["race", "num"], how="left")
    d["month"] = d["date"].dt.month
    d["gap"] = np.log(d["p_comb"] / d["p_pub"])
    for who in ("jockey", "trainer"):
        top = d[who].value_counts().head(15).index
        d[who + "_top"] = d[who].where(d[who].isin(top), "(others)")
    d["half"] = np.where(d["year"] <= 2017, "2014-17", "2018-21")
    return d


def probs_cols(d):
    return [c for c in ("race", "num", "year", "odds", "Win", "fin", "field", "cls", "p_comb", "p_pub", "p_fund") if c in d]


def main_residuals(args):
    """Where the walk-forward combined chances are still wrong: actual vs expected wins by race / horse variable
    (consistent = the same direction in 2014-17 and 2018-21, |z| >= 2.5), then a learnable-correction test: a
    small LightGBM trained on EARLIER years' out-of-sample residuals (offset = log combined chance, grouped
    softmax) scored on the next year -- a gain over the combined chances = structure left to model."""
    d = _res_frame(args.tag)
    print(f"walk-forward chances {args.tag}: {d['race'].nunique():,} races, {len(d):,} starters, {d['year'].min()}-{d['year'].max()}")
    d["v"] = d["p_comb"] * (1 - d["p_comb"])
    rows = []
    for name, (col, bins) in RES_VARS.items():
        if col not in d:
            continue
        key = pd.cut(d[col], bins, right=False).astype(str) if bins else d[col].astype(str)
        g = d.groupby([key, d["half"]]).agg(n=("Win", "size"), w=("Win", "sum"), e=("p_comb", "sum"), pub=("p_pub", "sum"),
                                             v=("v", "sum")).unstack("half")
        for seg, r in g.iterrows():
            n = r[("n", "2014-17")] + r[("n", "2018-21")]
            if not n or n < 2000 or seg in ("nan", "None"):
                continue
            W, E, P, V = (r[(x, "2014-17")] + r[(x, "2018-21")] for x in ("w", "e", "pub", "v"))
            a1 = r[("w", "2014-17")] / r[("e", "2014-17")] if r[("e", "2014-17")] else np.nan
            a2 = r[("w", "2018-21")] / r[("e", "2018-21")] if r[("e", "2018-21")] else np.nan
            rows.append({"variable": name, "segment": seg, "n": int(n), "wins": int(W), "A/E model": W / E, "A/E public": W / P,
                         "2014-17": a1, "2018-21": a2, "z": (W - E) / np.sqrt(V)})
    t = pd.DataFrame(rows)
    t["consistent"] = (np.sign(t["2014-17"] - 1) == np.sign(t["2018-21"] - 1)) & (t["z"].abs() >= 2.5)
    t.to_csv(OUT / f"residuals_{args.tag}.csv", index=False)
    pd.set_option("display.width", 220)
    c = t[t["consistent"]].sort_values("z")
    print(f"\nCONSISTENT RESIDUALS (same direction in both halves, |z| >= 2.5): {len(c)} of {len(t)} segments")
    print(c.round(3).to_string(index=False) if len(c) else "  none")
    print(f"\nlargest |z| overall:")
    print(t.reindex(t["z"].abs().sort_values(ascending=False).index).head(15).round(3).to_string(index=False))

    # learnable correction, walk-forward over the walk years
    import lightgbm as lgb
    feats = [c for c, _ in RES_VARS.values() if c in d and c not in ("jockey_top", "trainer_top")]
    Xc = d[feats].copy()
    for c in Xc:
        if not pd.api.types.is_numeric_dtype(Xc[c]):
            Xc[c] = Xc[c].astype("category").cat.codes.astype(float)
    Xc = Xc.astype(np.float32)
    off = np.log(d["p_comb"].to_numpy())
    win = d["Win"].to_numpy(float)
    races, year = d["race"].to_numpy(), d["year"].to_numpy()
    out = []
    p3 = np.full(len(d), np.nan)                     # stage 3: the corrected chances (saved, see below)
    for Y in sorted(set(year))[2:]:
        tr, te = year < Y, year == Y
        st, gd = B.bounds(races[tr])
        st2, gd2 = B.bounds(races[te])

        def obj(preds, data):
            pp = B.softmax(preds, st, gd)
            return pp - win[tr], np.maximum(pp * (1 - pp), 1e-6)
        ds = lgb.Dataset(Xc.values[tr], win[tr], init_score=off[tr], free_raw_data=False)
        m = lgb.train(dict(objective=obj, learning_rate=0.02, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
                           lambda_l2=50.0, verbose=-1, seed=0), ds, args.rounds)
        pc = B.softmax(off[te] + m.predict(Xc.values[te], num_threads=6), st2, gd2)
        p3[te] = pc
        base = np.log(d.loc[te, "p_comb"].to_numpy()[win[te] > 0]).mean()
        out.append({"year": Y, "races": len(st2), "LL combined": base, "LL corrected": np.log(pc[win[te] > 0]).mean(),
                    "gain": np.log(pc[win[te] > 0]).mean() - base})
    o = pd.DataFrame(out)
    print(f"\nLEARNABLE CORRECTION (LightGBM on earlier years' residuals, {args.rounds} rounds; > 0 = structure left):")
    print(o.round(5).to_string(index=False))
    print(f"mean gain per race {o['gain'].mean():+.5f}, years positive {(o['gain'] > 0).sum()} of {len(o)}")
    # stage 3 as a walk-forward model: the corrected chances (test years only) -> walk_probs_<tag>_s3.pkl, so
    # calibrate / exotics can run on them like any walk ("calibrate --tag <tag>_s3")
    s3 = d.loc[~np.isnan(p3), list(probs_cols(d))].copy()
    s3["p_comb"] = p3[~np.isnan(p3)]
    s3name = f"walk_probs_{args.tag}_s3" + ("" if args.rounds == 300 else f"_r{args.rounds}") + ".pkl"
    s3.to_pickle(OUT / s3name)
    print(f"stage-3 chances saved: {s3name} ({len(s3):,} starters)")
    imp = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("\nwhat the last correction used most (gain):\n" + (imp / imp.sum()).head(10).round(3).to_string())


ODDS_BANDS = [1, 3, 6, 11, 21, 51, np.inf]          # decimal odds bands for the calibration


def _band(odds):
    return np.clip(np.searchsorted(ODDS_BANDS, odds, side="right") - 1, 0, len(ODDS_BANDS) - 2)


def _calib_cols(d, kind):
    """Stage-3 columns: the public (fitted power) plus the model's disagreement with it, d = log p_comb - log p_pub,
    either with one weight (shrink) or one per odds band (band) -- a weight under 1 shrinks the edge."""
    lpub, dd = np.log(d["p_pub"].to_numpy()), np.log(d["p_comb"].to_numpy()) - np.log(d["p_pub"].to_numpy())
    if kind == "shrink":
        return np.c_[dd, lpub]
    b = _band(d["odds"].to_numpy())
    return np.c_[dd * (b == 0), lpub, *[dd * (b == j) for j in range(1, len(ODDS_BANDS) - 1)]]


def _residuals(d, p, by):
    g = d.assign(p=p).groupby(by, observed=True).agg(starters=("Win", "size"), wins=("Win", "sum"), expected=("p", "sum"),
                                                      public=("p_pub", "sum"))
    g["A/E model"] = g["wins"] / g["expected"]
    g["A/E public"] = g["wins"] / g["public"]
    return g


def main_calibrate(args):
    """Why the walk-forward's positive-edge bets lose, and a fix: residuals (actual vs expected wins) by odds,
    edge, field size and class; then a stage 3 fitted, for each test year, only on the EARLIER walk years
    (all out of sample): shrink the model's disagreement with the public (one weight, or one per odds band).
    Win bets and fractional Kelly on the raw and calibrated chances."""
    d = pd.read_pickle(OUT / f"walk_probs_{args.tag}.pkl").sort_values(["year", "race", "num"]).reset_index(drop=True)
    print(f"walk-forward chances: {args.tag}, {d['race'].nunique():,} races, {d['year'].min()}-{d['year'].max()}")
    if "field" not in d:                                  # walk files saved before these columns existed
        d["field"] = d.groupby("race")["race"].transform("size")
    d["edge"] = d["p_comb"] * d["odds"] - 1
    d["odds band"] = pd.cut(d["odds"], ODDS_BANDS, right=False)
    d["edge band"] = pd.cut(d["edge"], [-np.inf, -0.2, 0, 0.05, 0.1, 0.2, 0.5, np.inf], right=False)
    pd.set_option("display.width", 200)
    # (field size / class are race-level: within a race the chances add to its one winner, so A/E is always 1 there)
    for by in ("odds band", "edge band"):
        print(f"\nRESIDUALS by {by} (raw combined chances, all walk years):")
        print(_residuals(d, d["p_comb"], by).round(3).to_string())

    # stage 3, rolling: test year Y fitted on walk years < Y
    years = sorted(d["year"].unique())
    cal = {k: np.full(len(d), np.nan) for k in ("shrink", "band")}
    wts = []
    for Y in years[1:]:
        tr, te = (d["year"] < Y).to_numpy(), (d["year"] == Y).to_numpy()
        st_tr, gd_tr = B.bounds(d.loc[tr, "race"].to_numpy())
        st_te, gd_te = B.bounds(d.loc[te, "race"].to_numpy())
        for k in cal:
            w = _fit_stage2(_calib_cols(d[tr], k), d.loc[tr, "Win"].to_numpy(float), st_tr, gd_tr)
            cal[k][te] = B.softmax(_calib_cols(d[te], k) @ w, st_te, gd_te)
            if k == "shrink":
                wts.append({"year": Y, "edge kept (shrink)": w[0], "public power": w[1]})
            else:
                wts[-1].update({f"kept {ODDS_BANDS[j]:g}-{ODDS_BANDS[j + 1]:g}": w[0 if j == 0 else j + 1]
                                for j in range(len(ODDS_BANDS) - 1)})
    print("\nSTAGE 3 WEIGHTS (fitted on earlier walk years; 1 = keep the model's whole edge, 0 = the public's chance):")
    print(pd.DataFrame(wts).round(3).to_string(index=False))

    s = d[d["year"] > years[0]].copy()
    for k in cal:
        s[f"p_{k}"] = cal[k][d["year"] > years[0]]
    ll = {k: np.log(s.loc[s["Win"] > 0, c]).mean() for k, c in (("public", "p_pub"), ("raw", "p_comb"),
                                                                  ("shrink", "p_shrink"), ("band", "p_band"))}
    print(f"\nLOG-LIKELIHOOD per race, {years[1]}-{years[-1]}: " + ", ".join(f"{k} {v:.5f}" for k, v in ll.items())
          + "   gain over public: " + ", ".join(f"{k} {ll[k] - ll['public']:+.5f}" for k in ("raw", "shrink", "band")))
    print("\nRESIDUALS by odds band after calibration (band):")
    print(_residuals(s, s["p_band"], "odds band").round(3).to_string())

    rows = []
    for k, c in (("raw", "p_comb"), ("shrink", "p_shrink"), ("band", "p_band")):
        e = s[c] * s["odds"] - 1
        for thr in (0.0, 0.05, 0.10, 0.20):
            for cap in (np.inf, 21):
                m = (e > thr) & (s["odds"] < cap)
                n = int(m.sum())
                if not n:
                    continue
                rows.append({"chances": k, "edge >": f"{thr:+.0%}", "odds <": "any" if cap == np.inf else f"{cap:g}",
                             "bets": n, "wins": int(s.loc[m, "Win"].sum()), "expected": float(s.loc[m, c].sum()),
                             "roi": float((s.loc[m, "odds"] * s.loc[m, "Win"]).sum() / n - 1)})
    print(f"\nWIN BETS, flat 1 unit at final odds, {years[1]}-{years[-1]} (JRA win takeout ~20%: betting at random loses ~20-25%):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    kr = []
    for k, c in (("raw", "p_comb"), ("shrink", "p_shrink"), ("band", "p_band")):
        for frac in (0.1, 0.25):
            r, _ = _kelly_run(s.assign(date=s["year"]), s[c].to_numpy(), frac, min_edge=0.05)
            kr.append({"chances": k, "kelly fraction": frac, **r})
    print("\nFRACTIONAL KELLY (edge > 5%, race total capped at 20% of the bankroll):")
    print(pd.DataFrame(kr).round(4).to_string(index=False))
    s.to_pickle(OUT / f"calib_probs_{args.tag}.pkl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--factors", default="v2", choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9"], help="factor set (ablation)")
    wk = sub.add_parser("walk", help="walk-forward retraining: each year scored by a model fitted on earlier years")
    wk.add_argument("--factors", default="v5", choices=["v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9"])
    wk.add_argument("--halflife", type=float, default=6.0, help="years for a race's training weight to halve (0 = none)")
    wk.add_argument("--first", type=int, default=2014, help="first test year")
    wk.add_argument("--objective", default="win", choices=["win", "pl3", "pl3d", "plfull"],
                    help="train on the winner, the top-3 order, the order AND the beaten distances (pl3d), or the FULL order")
    wk.add_argument("--pl-k", type=int, default=0, help="plfull: stop after this many places (0 = every finisher)")
    wk.add_argument("--lam", type=float, default=0.5, help="pl3d: weight of the beaten-distance term")
    wk.add_argument("--leaves", type=int, default=0, help="LightGBM num_leaves (0 = default 31)")
    wk.add_argument("--lr", type=float, default=0.0, help="LightGBM learning rate (0 = default 0.03)")
    wk.add_argument("--min-leaf", type=int, default=0, help="LightGBM min_data_in_leaf (0 = default 200)")
    wk.add_argument("--ensemble", action="store_true", help="also fit a conditional logit each year; stage 2 weighs both")
    ex = sub.add_parser("exotics", help="exactas / trifectas from the walk-forward combined chances at real JRA payouts")
    ex.add_argument("--factors", default="v6")
    rs = sub.add_parser("residuals", help="where the walk-forward combined chances are still wrong, and whether it's learnable")
    rs.add_argument("--tag", default="v7_pl3_ens")
    rs.add_argument("--rounds", type=int, default=300)
    cb = sub.add_parser("calibrate", help="residuals of the walk-forward chances and a rolling stage 3 that shrinks the edge")
    cb.add_argument("--tag", default="v7_ens", help="walk_probs_<tag>.pkl, e.g. v7, v7_pl3, v7_ens, v7_pl3_ens")
    w = sub.add_parser("wager", help="betting simulation on the test years with the last fit's scores")
    w.add_argument("--model", default="lightgbm", choices=["lightgbm", "clogit"])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"fit": main_fit, "wager": main_wager, "walk": main_walk, "exotics": main_exotics, "calibrate": main_calibrate, "residuals": main_residuals}[a.cmd](a)


if __name__ == "__main__":
    main()
