"""Portable state heads. Only fitting functions receive training outcomes."""
from math import log

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .phase3_monet import MONET as M
from .runtime import SECOND as D

TOOLS = (D, M)
MASKS = {"": (), "D": (D,), "M": (M,), "DM": TOOLS}


def logit(p):
    p = min(max(p, 1e-6), 1-1e-6)
    return log(p/(1-p))


def features(kind, row, state):
    if kind in ("old", "ref"):
        return [row["logit"], *state.get(D, ()), *state.get(M, ())]
    if kind == "avg":
        return state[M]
    return [logit(row["p"]), *([logit(state[D][0])] if D in state else []), *state.get(M, ())]


def linear(x, y, strength):
    scaler = StandardScaler()
    model = LogisticRegression(C=strength, max_iter=2000).fit(scaler.fit_transform(x), y)
    beta = model.coef_[0] / scaler.scale_
    return dict(beta=beta.tolist(), bias=float(model.intercept_[0]-beta @ scaler.mean_),
                mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), C=strength)


def offset_head(train, bank, labels, kind):
    d = np.array([logit(bank[c][D][0]) for c in train])
    m = np.array([bank[c][M] for c in train if bank[c][M] is not None])
    mean = np.r_[d.mean(), m.mean(axis=0)]
    scale = np.r_[d.std(), m.std(axis=0)]
    scale[scale == 0] = 1
    if kind == "residual":
        mean[0], scale[0] = 0, 1
    design, offsets, weights, target = [], [], [], []
    for c, row in train.items():
        anchor = logit(row["p"])
        valid = [mask for mask in MASKS.values() if all(bank[c][t] is not None for t in mask)]
        for mask in valid:
            values = np.zeros(13)
            if D in mask:
                raw = logit(bank[c][D][0]) - (anchor if kind == "residual" else 0)
                values[0] = (raw-mean[0])/scale[0]
            if M in mask:
                values[1:] = (bank[c][M]-mean[1:])/scale[1:]
            design.append(values)
            offsets.append(anchor)
            weights.append(1/len(valid))
            target.append(labels[c])
    x, offset, w, y = map(np.asarray, (design, offsets, weights, target))

    def objective(beta):
        z = offset + x @ beta
        loss = w @ (np.logaddexp(0, z)-y*z) + 5*(beta @ beta)
        return loss, x.T @ (w*(expit(z)-y)) + 10*beta

    fit = minimize(objective, np.zeros(13), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return dict(beta=fit.x.tolist(), mean=mean.tolist(), scale=scale.tolist(), C=.1)


def fit_heads(train, bank, labels):
    if train.keys() != bank.keys() or train.keys() != labels.keys():
        raise ValueError("Training role mismatch")
    heads = {"base": {}, "old": {}, "ref": {}, "avg": {}}
    for key, mask in MASKS.items():
        ids = [c for c in train if all(bank[c][t] is not None for t in mask)]
        y = [labels[c] for c in ids]
        if min(np.bincount(y, minlength=2)) < 5:
            raise ValueError("Insufficient training events for state " + key)
        states = [{t: bank[c][t] for t in mask} for c in ids]
        def matrix(kind):
            return [features(kind, train[c], s) for c, s in zip(ids, states)]
        heads["old"][key] = linear(matrix("old"), y, 1.)
        if key:
            heads["ref"][key] = heads["old"][key]
            for strength in (.01, .1, 1.):
                heads.setdefault(f"ridge{strength:g}", {})[key] = linear(matrix("ridge"), y, strength)
        if key == "M":
            heads["avg"][key] = linear(matrix("avg"), y, .1)
    for kind in ("shared", "residual"):
        heads[kind] = {"offset": offset_head(train, bank, labels, kind)}
    return heads


class Head:
    tools = TOOLS

    def __init__(self, name, params):
        self.name = name
        self.params = params
        self.size = sum(len(v["beta"]) + int("bias" in v) for v in params.values())
        if "offset" in params:
            p = params["offset"]
            self.coef = np.asarray(p["beta"]) / p["scale"]
            self.center = self.coef * p["mean"]

    def score(self, row, observed):
        state = {t: observed[t] for t in TOOLS if observed.get(t) is not None}
        p = row["p"]
        if self.name == "base" or (not state and self.name != "old"):
            return p
        if self.name in ("direct", "mean"):
            d = state[D][0] if D in state else p
            return d if self.name == "direct" else (d+p)/2
        if "offset" in self.params:
            anchor = logit(p)
            z = anchor
            if D in state:
                delta = logit(state[D][0]) - (anchor if self.name == "residual" else 0)
                z += self.coef[0]*delta-self.center[0]
            if M in state:
                z += np.dot(self.coef[1:], state[M])-self.center[1:].sum()
            return float(expit(z))
        key = ("D" if D in state else "") + ("M" if M in state else "")
        if self.name == "avg":
            values = [p]
            if D in state:
                values.append(state[D][0])
            if M not in state:
                return sum(values)/len(values)
            key = "M"
        model = self.params[key]
        prob = float(expit(np.dot(features(self.name, row, state), model["beta"])+model["bias"]))
        if self.name == "avg":
            return (sum(values)+prob)/(len(values)+1)
        return prob

    def predict(self, row, states):
        return np.array([self.score(row, s) for s in states])
