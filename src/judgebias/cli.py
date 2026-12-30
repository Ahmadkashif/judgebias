"""judgebias: are votes between AI answers swayed by order, length or formatting?"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .model import effects, fit, ranking, usable
from .votes import SURFACE, BadInput, Votes, load

PAGE = Path(__file__).with_name("page.html")


def analyse(v: Votes, name: str = "", about: str = "") -> dict:
    names, why = usable(v)
    raw, fair = fit(v, []), fit(v, names)
    longer = v.surface[:, SURFACE.index("length")]
    decided = (v.win != 0.5) & (longer != 0)
    found = effects(fair)
    return {
        "name": name, "about": about, "votes": len(v), "models": len(v.models),
        "longer_wins": float(((v.win > 0.5) == (longer > 0))[decided].mean()) if decided.any() else None,
        "first_wins": float((v.win > 0.5)[v.win != 0.5].mean()) if (v.win != 0.5).any() else None,
        "effects": found, "left_out": why, "ranking": ranking(raw, fair),
        "headline": headline(found),
    }


WORDS = {"order": "order", "length": "length", "lists": "lists", "headers": "headers", "bold": "bold text"}


def listed(names: list[str], last: str) -> str:
    words = [WORDS[n] for n in names]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} {last} {words[-1]}"


def headline(found: list[dict]) -> str:
    """Names only what was measured, so an effect that could not be checked is never cleared."""
    clear = [e["name"] for e in found if e["clear"]]
    if clear:
        text = listed(clear, "and")
        return f"{text[0].upper() + text[1:]} swayed these votes"
    return f"No clear sign that {listed([e['name'] for e in found], 'or')} swayed these votes" if found else "Too few votes to measure any effect"


def show(r: dict, top: int = 15) -> str:
    out = [f"{r['headline'].upper()}.", f"{r['votes']:,} votes on {r['models']} models", "", "Between two answers from equally strong models (50% is fair):"]
    for e in r["effects"]:
        out.append(f"  {e['label']:<32} wins {100 * e['win']:.1f}%  [{100 * e['low']:.1f}, {100 * e['high']:.1f}]{'' if e['clear'] else '  no clear effect'}")
    for name, why in r["left_out"].items():
        out.append(f"  {name}: not measured, {why}")
    if r["longer_wins"] is not None:
        out += ["", f"The longer answer won {100 * r['longer_wins']:.0f}% of decided votes. Part of that is stronger models writing more, which the numbers above take out."]
    out += ["", "Ranking with those effects taken out (score is the chance of beating another model in the list):"]
    for m in r["ranking"][:top]:
        moved = f"was {m['raw_place']}" if m["raw_place"] != m["fair_place"] else ""
        lo, hi = m["fair_places"]
        out.append(f"  {m['fair_place']:>3}  {m['model'][:44]:<44} {100 * m['fair']:5.1f}  place {f'{lo} to {hi}' if lo != hi else lo}{', ' + moved if moved else ''}")
    if len(r["ranking"]) > top:
        out.append(f"  and {len(r['ranking']) - top} more")
    return "\n".join(out)


def write_page(path: Path, reports: list[dict], source: str = "") -> None:
    data = json.dumps({"reports": reports, "source": source}, ensure_ascii=False).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", data), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="judgebias", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="check a file of votes")
    c.add_argument("votes", type=Path)
    c.add_argument("--html", type=Path)
    c.add_argument("--json", type=Path)
    d = sub.add_parser("demo", help="real public votes, offline")
    d.add_argument("--out", type=Path, default=Path("demo/index.html"))
    args = parser.parse_args(argv)
    if args.command == "demo":
        from .demo import run
        return run(args.out)
    try:
        result = analyse(load(args.votes), args.votes.name)
    except (BadInput, np.linalg.LinAlgError) as e:
        print(f"judgebias: {e}", file=sys.stderr)
        return 2
    print(show(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.html:
        write_page(args.html, [result])
    return 0
