# Can a model beat the betting crowd? (JRA, 1986-2021)

A Benter-style handicapping model for Japanese horse racing, built on the public
[JRA horse racing dataset on Kaggle](https://www.kaggle.com/datasets/takamotoki/jra-horse-racing-dataset)
(about 1.5 million starters, 1986-2021).

The betting odds are already a very good forecast: they're how thousands of bettors split their money.
The question here is whether a model can add anything on top of them, and how to test that honestly.

## How it works

1. **Stage 1: fundamental model.** LightGBM (and a conditional logit) on each horse's past races only:
   speed and pace figures, form, class, draw, weight, body weight, jockey and trainer rates. It never sees
   today's odds.
2. **Stage 2: blend with the crowd.** A softmax over the field weighs the stage 1 chances against the
   odds, fitted on races stage 1 never saw.
3. **Stage 3: correct repeat mistakes.** A small LightGBM trained on earlier years' residuals (for example
   horses up 10 kg+ in body weight, or cut back 300 m+ in distance).

Everything is scored walk-forward: each test year uses a model trained only on earlier years.
The main score is the log-likelihood gain over the crowd per race.

## Results (test years 2017-2021)

| Version | Gain over the crowd per race |
|---|---|
| v5 (one fixed model) | +0.0005 |
| Rolling retraining | +0.0013 |
| v7 factors | +0.0018 |
| + ensemble, top-3 objective | +0.0024 |
| v9 raw values | +0.0028 |
| **v9 + stage 3** | **+0.0053** |

Win bets where the model's chance x the odds is 10%+ above break-even: **+33% on 752 bets**, but the 90%
bootstrap range is -7% to +78%, only 3 of 5 years were positive, it falls to about +4% without the three
biggest winners, and it stops being profitable if the odds you get are 10% worse than the final odds.
The dataset only has final odds, so treat every profit number as a best case. **Not confirmed.**

## Setup

```
pip install -r requirements.txt
```

The dataset is downloaded by `kagglehub` the first time you run anything. If you already have the CSVs,
point `JRA_DATA` at that folder instead. The data is not included in this repo.

## Reproducing the results

```
python benter_jra.py walk --factors v9 --objective pl3 --ensemble        # -> models/benter_jra/walk_probs_v9_pl3_ens.pkl
python benter_jra.py residuals --tag v9_pl3_ens --rounds 150             # stage 3, three settings
python benter_jra.py residuals --tag v9_pl3_ens --rounds 300
python benter_jra.py residuals --tag v9_pl3_ens --rounds 600
python average_s3.py v9_pl3_ens_s3_r150 v9_pl3_ens_s3 v9_pl3_ens_s3_r600 --out v9_pl3_ens_s3_avg
python benter_robust.py --tag v9_pl3_ens_s3_avg                          # ROI, bootstrap, slippage
```

Other commands: `python benter_jra.py fit --factors v9` (a single train/validate/test fit),
`calibrate`, `exotics` and `wager`. Run `python benter_jra.py -h` for all options.
The first run builds feature caches in `cache/` and takes a while.

## Files

| File | What it does |
|---|---|
| `benter_jra.py` | Features, the three stages, walk-forward testing, residuals, wagering simulations |
| `benter_core.py` | Shared helpers: per-race softmax, log-likelihood, conditional logit, LightGBM, stage 2 blend |
| `benter_robust.py` | Robustness of the win-bet rule: by year, bootstrap, without the biggest winners, worse odds |
| `average_s3.py` | Averages several stage 3 runs into one set of chances |

## Notes

- Based on Bill Benter's 1994 paper, "Computer Based Horse Race Handicapping and Wagering Systems: A Report".
- This is a research project, not betting advice.
