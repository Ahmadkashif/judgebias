"""Real votes: MT-Bench, judged by people and by GPT-4, and Arena."""

import gzip
import json
from pathlib import Path

import numpy as np

from .cli import analyse, show, write_page
from .votes import Votes, doublings

DATA = Path(__file__).with_name("demo_data.json.gz")
SOURCE = ("Votes: MT-Bench human judgments (Zheng and others, 2023) and Arena human preference 140k (LMArena), both CC BY 4.0. "
          "We counted words, list items, headers and bold phrases, and kept only the counts.")


def run(out: Path) -> int:
    reports = []
    for d in json.loads(gzip.decompress(DATA.read_bytes())):
        first, second = np.array(d["first"]).T, np.array(d["second"]).T
        v = Votes(d["models"], np.array(d["a"]), np.array(d["b"]), np.array(d["win"]) / 2, doublings(first, second), {k: np.array(g) for k, g in d["groups"].items()})
        reports.append(analyse(v, d["name"], d["about"]))
        print(f"== {d['name']}\n{show(reports[-1], 6)}\n")
    write_page(out, reports, SOURCE)
    print(f"Wrote {out}")
    return 0
