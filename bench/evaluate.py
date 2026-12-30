"""Does the correction do what it says? Writes bench/results/results.json.

1. Held-out votes: do the surface terms help to predict votes on questions the model has not seen?
2. Planted bias: real pairs and real answer lengths, but simulated votes, so the true strengths are known.
   Compared: no correction, keeping only pairs of similar length, and judgebias.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import arena, mt_bench

from judgebias.model import effects, field_score, fit, ranking, sigmoid, table, usable
from judgebias.votes import SURFACE

LENGTH = SURFACE.index("length")


def loss(f, v):
    p = np.clip(sigmoid(table(v, f.names) @ f.beta), 1e-9, 1 - 1e-9)
    return -(v.win * np.log(p) + (1 - v.win) * np.log(1 - p))


def held_out(v, names, folds=5):
    g = next(iter(v.groups.values()))
    fold = np.random.default_rng(1).integers(0, folds, g.max() + 1)[g]
    gain, right = np.zeros(len(v)), np.zeros((2, len(v)))
    clear = v.win != 0.5
    for k in range(folds):
        test, train = v.pick(fold == k), v.pick(fold != k)
        raw, fair = fit(train, []), fit(train, names)
        gain[fold == k] = loss(raw, test) - loss(fair, test)
        for i, f in enumerate((raw, fair)):
            right[i, fold == k] = (sigmoid(table(test, f.names) @ f.beta) > 0.5) == (test.win > 0.5)
    sums = np.bincount(g, gain)
    return {"votes": len(v), "loss_saved_per_1000_votes": round(1000 * gain.mean(), 2), "range": [round(1000 * (gain.mean() + z * np.sqrt((sums**2).sum()) / len(v)), 2) for z in (-1.96, 1.96)],
            "right_strengths_only": round(right[0, clear].mean(), 4), "right_with_surface": round(right[1, clear].mean(), 4)}


def planted(job):
    v, truth, kind, push, seed = job
    rng = np.random.default_rng(seed)
    longer = v.surface[:, LENGTH]
    tilt = push * (np.sign(longer) if kind == "any longer answer" else longer)
    p = sigmoid(truth[v.a] - truth[v.b] + tilt)
    w = v.pick(slice(None))
    w.win = (rng.random(len(v)) < p).astype(float)
    goal = field_score(truth)
    miss = lambda f: 100 * np.abs(field_score(f.strengths) - goal).mean()
    fair = fit(w, ["order", "length"])
    near = np.abs(longer) < np.log2(1.25)
    e = effects(fair)[1]
    return miss(fit(w, [])), miss(fit(w.pick(near), [])), miss(fair), e["low"] <= sigmoid(push) <= e["high"], bool(e["clear"]), int(near.sum())


def main():
    sets = {"mt_bench_people": mt_bench("human"), "mt_bench_gpt4": mt_bench("gpt4"), "arena": arena()}
    out = {}
    for name, v in sets.items():
        names, why = usable(v)
        raw, fair = fit(v, []), fit(v, names)
        decided = (v.win != 0.5) & (v.surface[:, LENGTH] != 0)
        rows = ranking(raw, fair)
        out[name] = {"votes": len(v), "models": len(v.models), "left_out": why, "effects": effects(fair),
                     "longer_answer_wins": round(float(((v.win > 0.5) == (v.surface[:, LENGTH] > 0))[decided].mean()), 4),
                     "biggest_moves": [[r["model"], r["raw_place"], r["fair_place"]] for r in sorted(rows, key=lambda r: -abs(r["raw_place"] - r["fair_place"]))[:8]],
                     "changed_place": sum(r["raw_place"] != r["fair_place"] for r in rows), "held_out": held_out(v, names)}
        print(name, out[name]["held_out"], out[name]["longer_answer_wins"], out[name]["changed_place"], flush=True)
    base = {"mt_bench": sets["mt_bench_people"], "arena_20000": sets["arena"].pick(np.random.default_rng(2).choice(len(sets["arena"]), 20000, replace=False))}
    out["planted"] = []
    with ProcessPoolExecutor(3) as pool:
        for name, v in base.items():
            truth = fit(v, ["order", "length"]).strengths
            for kind, push in (("none", 0.0), ("per doubling", 0.2), ("per doubling", 0.4), ("any longer answer", 0.4)):
                n = 100 if name == "mt_bench" else 12
                r = np.array(list(pool.map(planted, [(v, truth, kind, push, s) for s in range(n)])))
                row = {"pairs": name, "bias": kind, "win_chance": round(float(sigmoid(push)), 3), "runs": n, "error_no_correction": round(r[:, 0].mean(), 2),
                       "error_similar_length_only": round(r[:, 1].mean(), 2), "error_judgebias": round(r[:, 2].mean(), 2), "range_holds_truth": round(r[:, 3].mean(), 2) if kind != "any longer answer" else None,
                       "bias_reported": round(r[:, 4].mean(), 2), "votes_of_similar_length": int(r[0, 5])}
                out["planted"].append(row)
                print(row, flush=True)
    target = Path(__file__).resolve().parent / "results" / "results.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
