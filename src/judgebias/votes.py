"""Votes in, numbers out: who was compared, who won, and how the two answers differ on the surface."""

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINNERS = {"model_a": 1.0, "a": 1.0, "model_b": 0.0, "b": 0.0, "tie": 0.5, "both_bad": 0.5}
SURFACE = ("length", "lists", "headers", "bold")
LIST = re.compile(r"^\s*(?:[-*+•]|\d{1,3}[.)])\s+\S", re.M)
HEADER = re.compile(r"^\s{0,3}#{1,6}\s+\S", re.M)
BOLD = re.compile(r"(\*\*|__)(?=\S)(?:(?!\1).)+?(?<=\S)\1", re.S)
CODE = re.compile(r"^(```|~~~).*?(?:^\1|\Z)", re.M | re.S)


class BadInput(Exception):
    pass


@dataclass
class Votes:
    models: list[str]
    a: np.ndarray           # model index of the answer shown first
    b: np.ndarray
    win: np.ndarray         # 1 first won, 0 second won, 0.5 tie
    surface: np.ndarray     # one row per vote, one column per SURFACE: first minus second, in doublings
    groups: dict[str, np.ndarray]  # votes that belong together, by question or by judge

    def __len__(self):
        return len(self.win)

    def pick(self, keep) -> "Votes":
        return Votes(self.models, self.a[keep], self.b[keep], self.win[keep], self.surface[keep], {k: g[keep] for k, g in self.groups.items()})


def measure(text: str) -> tuple[int, int, int, int]:
    """Words, list items, headers and bold phrases. Marks inside code blocks do not count as formatting."""
    plain = CODE.sub("", text)
    return len(text.split()), len(LIST.findall(plain)), len(HEADER.findall(plain)), len(BOLD.findall(plain))


def doublings(first, second) -> np.ndarray:
    """How many times the first count doubles the second. One is added to both so that zero works."""
    return np.log2(np.asarray(first, float) + 1) - np.log2(np.asarray(second, float) + 1)


def build(a_names, b_names, win, first, second, groups) -> Votes:
    models = sorted(set(a_names) | set(b_names))
    at = {m: i for i, m in enumerate(models)}
    index = lambda values: np.unique(np.asarray(values, dtype=str), return_inverse=True)[1]
    return Votes(models, np.array([at[m] for m in a_names]), np.array([at[m] for m in b_names]), np.asarray(win, float),
                 doublings(first, second), {k: index(v) for k, v in groups.items()})


def count(row: dict, side: str, where: str) -> tuple[int, int, int, int]:
    if isinstance(row.get(f"answer_{side}"), str):
        return measure(row[f"answer_{side}"])
    try:
        got = tuple(int(row.get(f"{name}_{side}") or 0) for name in SURFACE)
    except (TypeError, ValueError, OverflowError):
        raise BadInput(f"{where}: counts for answer {side} must be whole numbers") from None
    if f"length_{side}" not in row or got[0] < 0 or min(got) < 0:
        raise BadInput(f"{where}: needs answer_{side}, or length_{side} as a number that is not negative")
    return got


def load(path: Path) -> Votes:
    """JSON lines or CSV with model_a, model_b, winner and either answer_a, answer_b or length_a, length_b. Optional: question, judge."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise BadInput(f"cannot read {path}: {e}") from None
    if str(path).lower().endswith(".csv"):
        csv.field_size_limit(10**9)
        rows = list(enumerate(csv.DictReader(text.splitlines(keepends=True)), 2))
    else:
        rows = []
        for n, line in enumerate(text.split("\n"), 1):
            if line.strip():
                try:
                    rows.append((n, json.loads(line)))
                except (json.JSONDecodeError, RecursionError):
                    raise BadInput(f"{Path(path).name}, line {n}: not valid JSON") from None
    a, b, win, first, second, question, judge = [], [], [], [], [], [], []
    for n, row in rows:
        where = f"{Path(path).name}, line {n}"
        if not isinstance(row, dict) or not row.get("model_a") or not row.get("model_b"):
            raise BadInput(f"{where}: needs model_a and model_b")
        if str(row["model_a"]) == str(row["model_b"]):
            raise BadInput(f"{where}: compares {row['model_a']} with itself")
        who = str(row.get("winner")).strip().lower()
        if who not in WINNERS and not who.startswith("tie"):
            raise BadInput(f"{where}: winner must be model_a, model_b, tie or both_bad")
        a.append(str(row["model_a"]))
        b.append(str(row["model_b"]))
        win.append(WINNERS.get(who, 0.5))
        first.append(count(row, "a", where))
        second.append(count(row, "b", where))
        question.append(str(row.get("question", n)))
        judge.append(str(row.get("judge", n)))
    if len(set(a) | set(b)) < 2:
        raise BadInput(f"{Path(path).name}: no votes in it")
    return build(a, b, win, first, second, {"question": question, "judge": judge})
