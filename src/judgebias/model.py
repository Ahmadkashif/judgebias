"""Bradley-Terry strengths, with and without terms for order, length and formatting.

The chance that the first answer wins depends on how much stronger its model is, plus a push from each
surface feature. A tie counts as half a win for each side. Ranges allow for votes that belong together,
by question or by judge, whichever gives the wider range.
"""

from dataclasses import dataclass

import numpy as np

from .votes import SURFACE, Votes

RIDGE = 0.01  # a light pull to zero, so a model that never lost still gets a finite strength
Z = 1.959964
# What each effect is reported for: (label, size of the difference in doublings)
STEPS = {"order": ("Shown first", 1.0), "length": ("Twice as long", 1.0), "lists": ("Seven list items against none", 3.0),
         "headers": ("Three headers against none", 2.0), "bold": ("Seven bold phrases against none", 3.0)}


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


@dataclass
class Fit:
    votes: Votes
    names: list[str]            # surface terms in the model
    beta: np.ndarray            # strengths, then terms
    pull: dict[str, np.ndarray]  # per grouping, how far each group of votes pulls beta

    @property
    def strengths(self):
        return self.beta[: len(self.votes.models)]

    def spread(self, k: int) -> float:
        return max(float(np.sqrt((p[:, k] ** 2).sum())) for p in self.pull.values())


def table(v: Votes, names: list[str]) -> np.ndarray:
    n, m = len(v), len(v.models)
    x = np.zeros((n, m + len(names)))
    x[np.arange(n), v.a] = 1
    x[np.arange(n), v.b] = -1
    for k, name in enumerate(names):
        x[:, m + k] = 1.0 if name == "order" else v.surface[:, SURFACE.index(name)]
    return x


def fit(v: Votes, names: list[str]) -> Fit:
    x = table(v, names)
    beta, ridge = np.zeros(x.shape[1]), np.full(x.shape[1], RIDGE)
    loss = lambda b: float(np.logaddexp(0, x @ b).sum() - v.win @ (x @ b) + 0.5 * ridge @ b**2)
    now = loss(beta)
    for _ in range(100):
        p = sigmoid(x @ beta)
        slope = x.T @ (v.win - p) - ridge * beta
        bend = (x * (p * (1 - p))[:, None]).T @ x + np.diag(ridge)
        step = np.linalg.solve(bend, slope)
        size = 1.0
        while (new := loss(beta + size * step)) > now + 1e-12 and size > 1e-6:
            size /= 2
        beta, now = beta + size * step, min(now, new)
        if np.abs(size * step).max() < 1e-9:
            break
    p = sigmoid(x @ beta)
    bend = (x * (p * (1 - p))[:, None]).T @ x + np.diag(ridge)
    each = np.linalg.solve(bend, (x * (v.win - p)[:, None]).T).T
    pull = {}
    for name, g in v.groups.items():
        order = np.argsort(g, kind="stable")
        starts = np.flatnonzero(np.diff(g[order], prepend=-1))
        total, count = np.add.reduceat(each[order], starts, axis=0), len(starts)
        pull[name] = total * np.sqrt(count / max(1, count - 1))
    return Fit(v, names, beta, pull)


def usable(v: Votes) -> tuple[list[str], dict[str, str]]:
    """Which effects this data can speak to, and why the others were left out."""
    names, why = [], {}
    pairs: dict[tuple, list[int]] = {}
    for a, b in zip(v.a.tolist(), v.b.tolist()):
        pairs.setdefault((min(a, b), max(a, b)), [0, 0])[a > b] += 1
    rarer = sum(min(p) for p in pairs.values()) / len(v)
    if rarer < 0.1:
        why["order"] = "each pair is nearly always shown in the same order"
    else:
        names.append("order")
    for k, name in enumerate(SURFACE):
        differs = int((v.surface[:, k] != 0).sum())
        if differs < 50:
            why[name] = f"{f'only {differs}' if differs else 'no'} votes compare answers that differ in this"
        else:
            names.append(name)
    return names, why


def effects(f: Fit) -> list[dict]:
    """Each push as a chance of winning between two answers that are otherwise equal, where 50% is fair."""
    out = []
    for k, name in enumerate(f.names):
        label, step = STEPS[name]
        i = len(f.votes.models) + k
        b, s = f.beta[i], f.spread(i)
        out.append({"name": name, "label": label, "win": float(sigmoid(step * b)), "low": float(sigmoid(step * (b - Z * s))), "high": float(sigmoid(step * (b + Z * s))),
                    "clear": bool(abs(b) > Z * s)})
    return out


def field_score(strengths: np.ndarray) -> np.ndarray:
    """Chance of beating a model picked at random from the others."""
    m = strengths.shape[-1]
    wins = sigmoid(strengths[..., :, None] - strengths[..., None, :])
    return (wins.sum(-1) - 0.5) / (m - 1)


def ranking(raw: Fit, fair: Fit, draws: int = 2000) -> list[dict]:
    """Scores before and after the correction. Both are drawn together, so the range on the change is the right one."""
    m = len(raw.votes.models)
    base = np.concatenate([raw.strengths, fair.strengths])
    best = max(raw.pull, key=lambda g: (np.concatenate([raw.pull[g][:, :m], fair.pull[g][:, :m]], 1) ** 2).sum())
    pull = np.concatenate([raw.pull[best][:, :m], fair.pull[best][:, :m]], 1)
    cov = pull.T @ pull
    values, vectors = np.linalg.eigh(cov)
    noise = np.random.default_rng(0).standard_normal((draws, 2 * m)) * np.sqrt(np.clip(values, 0, None)) @ vectors.T
    s0, s1 = field_score(raw.strengths), field_score(fair.strengths)
    d0, d1 = field_score((base + noise)[:, :m]), field_score((base + noise)[:, m:])
    place = lambda s: (-s).argsort(-1).argsort(-1) + 1
    span = lambda d: np.quantile(d, [0.025, 0.975], axis=0)
    r0, r1 = place(s0), place(s1)
    (l0, h0), (l1, h1), (lc, hc) = span(d0), span(d1), span(d1 - d0)
    (rl0, rh0), (rl1, rh1) = span(place(d0)), span(place(d1))
    rows = [{"model": raw.votes.models[i], "raw": float(s0[i]), "raw_range": [float(l0[i]), float(h0[i])], "raw_place": int(r0[i]), "raw_places": [int(rl0[i]), int(np.ceil(rh0[i]))],
             "fair": float(s1[i]), "fair_range": [float(l1[i]), float(h1[i])], "fair_place": int(r1[i]), "fair_places": [int(rl1[i]), int(np.ceil(rh1[i]))],
             "change_range": [float(lc[i]), float(hc[i])], "moved": bool(lc[i] > 0 or hc[i] < 0)} for i in range(m)]
    return sorted(rows, key=lambda r: r["fair_place"])
