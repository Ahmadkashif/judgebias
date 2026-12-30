"""Turn the downloaded files into votes."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from judgebias.votes import WINNERS, build, measure

DATA = Path(__file__).resolve().parent.parent / "data"


def mt_bench(name):
    rows = pq.read_table(DATA / f"{name}.parquet").to_pylist()
    said = lambda r, s: measure(r[f"conversation_{s}"][2 * r["turn"] - 1]["content"])  # the answer in the round being judged
    return build([r["model_a"] for r in rows], [r["model_b"] for r in rows], [WINNERS.get(r["winner"], 0.5) for r in rows],
                 [said(r, "a") for r in rows], [said(r, "b") for r in rows],
                 {"question": [r["question_id"] for r in rows], "judge": [r["judge"] if name == "human" else i for i, r in enumerate(rows)]})


def arena():
    t = pq.read_table(DATA / "arena.parquet").to_pydict()
    def counts(s):
        return [(m[f"sum_assistant_{s}_tokens"], sum(m[f"list_count_{s}"].values()), sum(m[f"header_count_{s}"].values()), sum(m[f"bold_count_{s}"].values())) for m in t["conv_metadata"]]
    return build(t["model_a"], t["model_b"], [WINNERS[w] for w in t["winner"]], counts("a"), counts("b"), {"session": t["evaluation_session_id"]})
