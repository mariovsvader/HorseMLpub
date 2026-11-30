"""Average the stage-3 chances from several runs (e.g. 150 / 300 / 600 rounds) into one file, so the betting
rule doesn't depend on picking the luckiest setting. Geometric mean per horse, renormalised within each race.

    python average_s3.py v9_pl3_ens_s3_r150 v9_pl3_ens_s3 v9_pl3_ens_s3_r600 --out v9_pl3_ens_s3_avg
"""
import argparse

import numpy as np
import pandas as pd

OUT = "models/benter_jra"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("tags", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
runs = [pd.read_pickle(f"{OUT}/walk_probs_{t}.pkl").sort_values(["race", "num"]).reset_index(drop=True) for t in a.tags]
base = runs[0].copy()
logp = np.mean([np.log(r["p_comb"].to_numpy()) for r in runs], axis=0)
p = np.exp(logp)
base["p_comb"] = p / pd.Series(p).groupby(base["race"]).transform("sum").to_numpy()
base.to_pickle(f"{OUT}/walk_probs_{a.out}.pkl")
print(f"walk_probs_{a.out}.pkl: {base['race'].nunique():,} races")
