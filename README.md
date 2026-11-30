# Can a model beat the betting crowd? (JRA, 1986-2021)

A Benter-style handicapping model for Japanese horse racing, built on the public
[JRA horse racing dataset on Kaggle](https://www.kaggle.com/datasets/takamotoki/jra-horse-racing-dataset)
(about 1.5 million starters, 1986-2021).

Is it possible to beat the market?
## How it works

1. **Stage 1: fundamental model.** LightGBM (and a conditional logit) on each horse's past races only:
   speed and pace figures, form, class, draw, weight, body weight, jockey and trainer rates. It never sees
   today's odds. **NEVER TEST ON YOUR TRAINING DATA**
2. **Stage 2: blend with the crowd.** Use to correct the crowd on the items it missed ( also over and underbetting patterns)
3. **Stage 3: correct repeat mistakes.** A small LightGBM trained on earlier years' residuals (for example
   to adjust the weights to calibrate based on what it missed).

Everything is scored walk-forward: each test year uses a model trained only on earlier years.
The main score is the log-likelihood gain over the crowd per race.

