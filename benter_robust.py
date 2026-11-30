r"""
Robustness of the JRA Benter win bets (stage-3 chances, benter_jra.py residuals -> walk_probs_<tag>_s3.pkl):
ROI by year, bootstrap intervals (whole race days resampled), without the biggest winners, with price slippage
(we get h% worse odds than the final price -- both when deciding and when paid), by odds band and surface.

    python benter_robust.py [--tag v9_pl3_ens_s3] [--from 2017]
"""
import argparse

import numpy as np
import pandas as pd

OUT = "models/benter_jra"


def bets(d, thr, slip=0.0, max_odds=None):
    o = d["odds"].to_numpy() * (1 - slip)                       # decimal odds after slippage
    m = d["p_comb"].to_numpy() * o - 1 > thr
    if max_odds:
        m &= d["odds"].to_numpy() < max_odds
    x = d[m].assign(ret=(o * d["Win"].to_numpy())[m])
    return x


def summary(x):
    n = len(x)
    return {"bets": n, "wins": int(x["Win"].sum()), "expected": float(x["p_comb"].sum()),
            "roi": float(x["ret"].sum() / n - 1) if n else np.nan}


def boot(x, days, reps=2000, seed=0):
    """90% interval of ROI, resampling whole race days (races on a day share conditions)."""
    if x.empty:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    g = x.groupby("day").agg(ret=("ret", "sum"), n=("ret", "size"))
    g = g.reindex(days).fillna(0.0)
    r, n = g["ret"].to_numpy(), g["n"].to_numpy()
    k = len(g)
    idx = rng.integers(0, k, size=(reps, k))
    roi = r[idx].sum(1) / np.maximum(n[idx].sum(1), 1) - 1
    return float(np.percentile(roi, 5)), float(np.percentile(roi, 50)), float(np.percentile(roi, 95))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="v9_pl3_ens_s3")
    ap.add_argument("--from", dest="first", type=int, default=2017)
    a = ap.parse_args()
    import benter_jra as J
    d = pd.read_pickle(f"{OUT}/walk_probs_{a.tag}.pkl")
    d = d[d["year"] >= a.first].copy()
    f = J.build()[["race", "num", "date", "surface"]]
    f = f.loc[:, ~f.columns.duplicated(keep="last")]
    d = d.merge(f, on=["race", "num"], how="left")
    d["day"] = d["date"].dt.strftime("%Y-%m-%d")
    days = sorted(d["day"].dropna().unique())
    pd.set_option("display.width", 220)
    print(f"{a.tag}: {d['race'].nunique():,} races {d['year'].min()}-{d['year'].max()}, {len(days):,} race days\n")

    rows = []
    for thr in (0.05, 0.10, 0.20):
        for cap in (None, 21):
            x = bets(d, thr, max_odds=cap)
            lo, med, hi = boot(x, days)
            rows.append({"edge >": f"{thr:.0%}", "odds <": cap or "any", **summary(x), "90% low": lo, "90% high": hi,
                         "P(roi > 0)": float((lambda r: np.mean(r > 0))(_boot_draws(x, days)))})
    print("WIN BETS, flat stakes, final odds -- with a bootstrap 90% interval (race days resampled):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\nBY YEAR:")
    yr = []
    for thr in (0.05, 0.10):
        x = bets(d, thr)
        for y, g in x.groupby("year"):
            yr.append({"edge >": f"{thr:.0%}", "year": y, **summary(g)})
    print(pd.DataFrame(yr).pivot(index="year", columns="edge >", values="roi").round(3).to_string())
    print(pd.DataFrame(yr).pivot(index="year", columns="edge >", values="bets").to_string())

    print("\nWITHOUT THE BIGGEST WINNERS (edge > 5% / 10%):")
    for thr in (0.05, 0.10):
        x = bets(d, thr)
        top = x["ret"].sort_values(ascending=False)
        line = ", ".join(f"top {k} removed {(x['ret'].sum() - top.head(k).sum()) / len(x) - 1:+.3f}" for k in (0, 1, 3, 5, 10))
        print(f"  edge > {thr:.0%} ({len(x)} bets; biggest returns {top.head(3).round(1).tolist()}): {line}")

    print("\nPRICE SLIPPAGE (we get h worse odds than final -- deciding AND paid at the worse price):")
    sl = []
    for h in (0.0, 0.05, 0.10, 0.15):
        for thr in (0.05, 0.10):
            x = bets(d, thr, slip=h)
            sl.append({"slippage": f"{h:.0%}", "edge >": f"{thr:.0%}", **summary(x)})
    print(pd.DataFrame(sl).round(3).to_string(index=False))

    print("\nBY ODDS BAND and SURFACE (edge > 5%):")
    x = bets(d, 0.05)
    x["odds band"] = pd.cut(x["odds"], [1, 3, 6, 11, 21, 51, np.inf], right=False)
    for by in ("odds band", "surface"):
        g = x.groupby(by, observed=True).agg(bets=("ret", "size"), wins=("Win", "sum"), expected=("p_comb", "sum"),
                                             returned=("ret", "sum"))
        g["roi"] = g["returned"] / g["bets"] - 1
        print(g.round(3).to_string(), "\n")


def _boot_draws(x, days, reps=2000, seed=1):
    if x.empty:
        return np.array([np.nan])
    rng = np.random.default_rng(seed)
    g = x.groupby("day").agg(ret=("ret", "sum"), n=("ret", "size")).reindex(days).fillna(0.0)
    r, n = g["ret"].to_numpy(), g["n"].to_numpy()
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    return r[idx].sum(1) / np.maximum(n[idx].sum(1), 1) - 1


if __name__ == "__main__":
    main()
