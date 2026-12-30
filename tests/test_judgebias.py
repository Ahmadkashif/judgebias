import json
import re

import numpy as np
import pytest

from judgebias.cli import analyse, headline, main, show
from judgebias.model import effects, field_score, fit, ranking, sigmoid, usable
from judgebias.votes import BadInput, build, load, measure


def simulate(n=4000, strengths=(1.0, 0.3, 0.0, -0.5, -0.8), order=0.0, length=0.0, wordy=0.0, seed=0, lists=0.0):
    """Votes with known strengths and known pushes. `wordy` makes stronger models write more."""
    rng = np.random.default_rng(seed)
    s = np.array(strengths)
    a = rng.integers(0, len(s), n)
    b = (a + rng.integers(1, len(s), n)) % len(s)
    words = lambda m: np.exp(rng.normal(5 + wordy * s[m], 0.6)).astype(int)
    items = lambda: rng.poisson(3, n)
    first, second = ([(w, i, 0, 0) for w, i in zip(words(m), items())] for m in (a, b))
    f, g = np.array(first, float), np.array(second, float)
    push = order + length * (np.log2(f[:, 0] + 1) - np.log2(g[:, 0] + 1)) + lists * (np.log2(f[:, 1] + 1) - np.log2(g[:, 1] + 1))
    win = rng.random(n) < sigmoid(s[a] - s[b] + push)
    name = lambda m: [f"m{i}" for i in m]
    return build(name(a), name(b), win, first, second, {"question": np.arange(n) // 4})


def effect(v, name):
    return next(e for e in effects(fit(v, usable(v)[0])) if e["name"] == name)


def test_planted_order_and_length_pushes_are_measured():
    v = simulate(n=12000, order=0.3, length=0.4)
    for name, push in (("order", 0.3), ("length", 0.4)):
        e = effect(v, name)
        assert e["clear"] and e["low"] < sigmoid(push) < e["high"]
        assert e["high"] - e["low"] < 0.05


def test_strong_models_that_write_more_are_not_called_length_bias():
    """No length push is planted, so about 1 run in 20 may still raise an alarm. The average must sit at a fair 50%."""
    runs = [simulate(n=3000, wordy=1.0, seed=s) for s in range(60)]
    assert min(analyse(v)["longer_wins"] for v in runs[:5]) > 0.56  # looks like a length bias
    found = [effect(v, "length") for v in runs]
    assert sum(e["clear"] for e in found) / 60 < 0.15
    assert abs(np.mean([e["win"] for e in found]) - 0.5) < 0.005


def test_false_alarms_are_rare():
    sets = [simulate(n=600, seed=s) for s in range(60)]
    alarms = sum(e["clear"] for v in sets for e in effects(fit(v, usable(v)[0])))
    assert alarms / 180 < 0.10


def test_correction_brings_scores_back_to_the_truth():
    truth = np.array([1.0, 0.3, 0.0, -0.5, -0.8])
    v = simulate(n=20000, length=0.6, wordy=-1.0)
    miss = lambda f: np.abs(field_score(f.strengths) - field_score(truth)).mean()
    raw, fair = fit(v, []), fit(v, usable(v)[0])
    assert miss(raw) > 0.05 and miss(fair) < 0.015
    assert any(r["moved"] for r in ranking(raw, fair))


def test_swapping_the_two_sides_changes_nothing_but_order():
    v = simulate(n=3000, order=0.4, length=0.3, lists=0.2)
    w = v.pick(slice(None))
    w.a, w.b, w.win, w.surface = v.b, v.a, 1 - v.win, -v.surface
    one, two = ({e["name"]: e["win"] for e in effects(fit(x, usable(x)[0]))} for x in (v, w))
    assert one["order"] == pytest.approx(1 - two["order"], abs=1e-6)
    assert one["length"] == pytest.approx(two["length"], abs=1e-6)


def test_votes_that_repeat_a_question_widen_the_range():
    v = simulate(n=800)
    many = v.pick(np.repeat(np.arange(800), 10))
    a, b = effect(v, "length"), effect(many, "length")
    assert (b["high"] - b["low"]) > 0.8 * (a["high"] - a["low"])  # ten copies are not ten times the evidence


def test_order_is_not_judged_or_cleared_when_it_never_varies():
    v = simulate(n=2000)
    keep = v.pick(v.a < v.b)
    names, why = usable(keep)
    assert "order" not in names and "same order" in why["order"]
    r = analyse(keep)
    assert "order" not in r["headline"] and "order: not measured" in show(r)
    assert headline([]) == "Too few votes to measure any effect"


def test_a_model_that_never_loses_gets_a_finite_score():
    v = build(["best"] * 60 + ["mid"] * 60, ["mid"] * 60 + ["low"] * 60, [1] * 120, [(100, 0, 0, 0)] * 120, [(90, 0, 0, 0)] * 120, {"q": range(120)})
    rows = ranking(fit(v, []), fit(v, usable(v)[0]))
    assert [r["model"] for r in rows] == ["best", "mid", "low"] and all(0 < r["fair"] < 1 for r in rows)


def test_counting_marks():
    text = "# Title\n\nSome **bold words** and 2 * 3 * 4.\n- one\n- two\n1. three\n10) four\n-not a list\n#hashtag\n"
    assert measure(text)[1:] == (4, 1, 1)
    assert measure("```\n# comment\n- x\n**y**\n```\nplain")[1:] == (0, 0, 0)
    assert measure("") == (0, 0, 0, 0)
    assert measure("**" * 20000)[0] == 1  # must not hang


def test_files_can_be_json_lines_or_csv(tmp_path):
    rows = [{"model_a": "x", "model_b": "y", "winner": "model_a", "answer_a": "one two", "answer_b": "one", "question": 1, "judge": "j"},
            {"model_a": "y", "model_b": "x", "winner": "tie (inconsistent)", "answer_a": "- a", "answer_b": "a", "question": 2, "judge": "j"}]
    j = tmp_path / "v.jsonl"
    j.write_text("\n".join(map(json.dumps, rows)))
    v = load(j)
    assert v.win.tolist() == [1.0, 0.5] and v.surface[1, 1] == 1.0
    c = tmp_path / "v.csv"
    c.write_text("model_a,model_b,winner,length_a,length_b\nx,y,model_b,10,20\nx,y,both_bad,10,20\n")
    assert load(c).win.tolist() == [0.0, 0.5]


@pytest.mark.parametrize("row, says", [
    ("{", "line 1: not valid JSON"), ("[]", "needs model_a"), ('{"model_a":"x","model_b":"x","winner":"tie"}', "with itself"),
    ('{"model_a":"x","model_b":"y","winner":"z"}', "winner must be"), ('{"model_a":"x","model_b":"y","winner":"a"}', "needs answer_a"),
    ('{"model_a":"x","model_b":"y","winner":"a","length_a":-3,"length_b":1}', "not negative"), ('{"model_a":"x","model_b":"y","winner":"a","length_a":"q","length_b":1}', "whole numbers"), ("", "no votes"),
])
def test_bad_files_are_explained(tmp_path, row, says, capsys):
    f = tmp_path / "v.jsonl"
    f.write_text(row)
    with pytest.raises(BadInput, match=re.escape(says)):
        load(f)
    assert main(["check", str(f)]) == 2


def test_names_cannot_break_the_page(tmp_path):
    nasty = "</script><script>alert(1)</script>"
    f = tmp_path / "v.jsonl"
    f.write_text("\n".join(json.dumps({"model_a": nasty, "model_b": "y", "winner": "ab"[i % 2], "answer_a": "a " * (i % 7), "answer_b": "b"}) for i in range(100)))
    assert main(["check", str(f), "--html", str(tmp_path / "p.html"), "--json", str(tmp_path / "p.json")]) == 0
    page = (tmp_path / "p.html").read_text()
    assert page.count("</script>") == 1 and "innerHTML" not in page
    assert json.loads((tmp_path / "p.json").read_text())["votes"] == 100


def test_demo_is_offline_and_self_contained(tmp_path, capsys, monkeypatch):
    import socket
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("the demo must not use the network"))
    out = tmp_path / "index.html"
    assert main(["demo", "--out", str(out)]) == 0
    assert not re.search(r"""(src|href)=["']|@import|fetch\(""", out.read_text())
    assert "MT-Bench, judged by people" in capsys.readouterr().out
