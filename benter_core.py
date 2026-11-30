"""Shared pieces of a Benter-style model (Benter 1994): race bounds, a softmax within each race,
log-likelihood, a conditional logit, a grouped-softmax LightGBM, and the stage-2 blend with the public."""
import numpy as np
from scipy.optimize import minimize


def bounds(race_ids):
    r = np.asarray(race_ids)
    start = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
    gid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(r)]))
    return start, gid


def softmax(score, start, gid):
    m = np.maximum.reduceat(score, start)
    e = np.exp(score - m[gid])
    return e / np.add.reduceat(e, start)[gid]


def loglik(p, win, start):
    """Sum of log chances of the winners (rows grouped by race, one winner each)."""
    return float(np.log(np.maximum(p[win > 0], 1e-12)).sum())


# ------------------------------------------------------------------ stage 1: conditional logit
def fit_clogit(X, win, start, gid, l2=1.0, offset=None):
    X = np.asarray(X, np.float64)
    off = np.zeros(len(X)) if offset is None else offset
    n_races = len(start)

    def f(b):
        p = softmax(off + X @ b, start, gid)
        ll = np.log(np.maximum(p[win > 0], 1e-12)).sum()
        grad = X.T @ (win - p)
        return -(ll - l2 * b @ b) / n_races, -(grad - 2 * l2 * b) / n_races
    r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return r.x


def fit_lgb(X, win, start, gid, Xv, winv, startv, gidv):
    """LightGBM with a grouped-softmax (conditional logit) objective."""
    import lightgbm as lgb

    def obj(preds, data):
        p = softmax(preds, start, gid)
        y = data.get_label()
        return p - y, np.maximum(p * (1 - p), 1e-6)

    def val(preds, data):
        p = softmax(preds, startv, gidv)
        return "race_ll", float(np.log(np.maximum(p[winv > 0], 1e-12)).mean()), True

    ds = lgb.Dataset(X, win, free_raw_data=False)
    dv = lgb.Dataset(Xv, winv, reference=ds)
    params = dict(objective=obj, learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0)
    return lgb.train(params, ds, 3000, valid_sets=[dv], feval=val, callbacks=[lgb.early_stopping(150, verbose=False)])


# ------------------------------------------------------------------ stage 2: combine with the public
def fit_combine(lp_model, lp_public, win, start, gid):
    """(a, b) maximising the likelihood of softmax(a * log p_model + b * log p_public)."""
    def f(ab):
        s = ab[0] * lp_model + ab[1] * lp_public
        p = softmax(s, start, gid)
        g = win - p
        return -np.log(np.maximum(p[win > 0], 1e-12)).sum(), -np.array([g @ lp_model, g @ lp_public])
    return minimize(f, np.array([0.5, 1.0]), jac=True, method="L-BFGS-B").x


def fit_public(lp_public, win, start, gid):
    """The public alone, with its own fitted power (the favourite-longshot correction)."""
    def f(b):
        p = softmax(b[0] * lp_public, start, gid)
        return -np.log(np.maximum(p[win > 0], 1e-12)).sum(), -np.array([(win - p) @ lp_public])
    return minimize(f, np.array([1.0]), jac=True, method="L-BFGS-B").x[0]


def r2(ll, n_starters_per_race_log):
    """Benter's R^2: 1 - LL / LL(uniform), LL(uniform) = -sum log(field size)."""
    return 1 - ll / (-n_starters_per_race_log)


# ------------------------------------------------------------------ the run
