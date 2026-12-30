"""Pack the demo: who was compared, who won, and counts. No answers, questions or judge names are copied."""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data

kept = {}
real_build = data.build


def spy(a, b, win, first, second, groups):
    kept["first"], kept["second"] = [list(zip(*map(list, side))) for side in (first, second)]
    return real_build(a, b, win, first, second, groups)


data.build = spy
out = []
for name, about, load in (
    ("MT-Bench, judged by people", "3,355 votes from 65 judges on 80 questions, 2023", lambda: data.mt_bench("human")),
    ("MT-Bench, judged by GPT-4", "The same six models. GPT-4 saw each pair in both orders, and changed its mind on 380 of 2,400", lambda: data.mt_bench("gpt4")),
    ("Arena, judged by the public", "135,634 votes on 53 models, 2025", data.arena),
):
    v = load()
    out.append({"name": name, "about": about, "models": v.models, "a": v.a.tolist(), "b": v.b.tolist(), "win": (2 * v.win).astype(int).tolist(),
                "first": kept["first"], "second": kept["second"], "groups": {k: g.tolist() for k, g in v.groups.items()}})
target = Path(__file__).resolve().parent.parent / "src/judgebias/demo_data.json.gz"
target.write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), 9, mtime=0))
print(target.stat().st_size // 1000, "KB")
