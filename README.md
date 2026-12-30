# judgebias

When people pick the better of two AI answers, they may favour the longer one, the first one or the one with more bold text, and rankings built on those votes quietly inherit that. judgebias measures each of these pushes and shows the ranking with them taken out.

![MT-Bench: the longer answer won 69% of votes, but length itself explains little of it](demo/screenshot.png)

## Quick start

```sh
uv run judgebias demo                              # offline, writes demo/index.html
uv run judgebias check votes.jsonl --html report.html
```

One vote per line, in JSON lines or CSV:

```json
{"model_a": "x", "model_b": "y", "winner": "model_a", "answer_a": "...", "answer_b": "...", "question": "q1", "judge": "j7"}
```

`model_a` is the answer shown first. `winner` is `model_a`, `model_b`, `tie` or `both_bad`. If you can't share the answers, give `length_a` and `length_b` instead, and `lists_`, `headers_` and `bold_` counts if you have them. `question` and `judge` are optional but make the ranges honest.

## What it finds in real votes

**MT-Bench, 3,355 votes by people.** The longer answer won 69% of decided votes. That looks like a strong length bias, but it is mostly not one: the stronger models also wrote more. Between equally strong models, an answer twice as long wins 51.7% of the time (range 49.3 to 54.1). There is no clear order effect either (50.2%, range 47.9 to 52.4). The ranking of the six models stays the same.

**MT-Bench, 2,400 votes by GPT-4.** Again no clear push from length or lists. Order can't be measured from this file. But GPT-4 was shown each pair in both orders, and on 380 of 2,400 it changed its mind.

**Arena, 135,634 votes by the public.** Here every push is clear:

| Between two equally strong models | Wins | 95% range |
|---|---|---|
| Shown first | 49.5% | 49.3 to 49.7 |
| Twice as long | 55.3% | 55.0 to 55.6 |
| Seven list items against none | 51.2% | 50.6 to 51.7 |
| Three headers against none | 51.6% | 51.2 to 52.0 |
| Seven bold phrases against none | 52.2% | 51.7 to 52.8 |

They look small, but models differ a lot in how much they write, so they add up. Taking them out changes the place of all 53 models. Some models move by 19 places. The top score moves from gemini-2.5-pro to o3, but their ranges overlap (places 1 to 3 and 1 to 2), so the votes don't settle which is first.

**This does not prove the corrected ranking is the right one.** A longer answer can win because it says more. The correction treats length and formatting as style only, so it can take away earned credit. Read the two rankings together.

## How it works

1. **Count.** Words, list items, headers and bold phrases in each answer. Marks inside code do not count.
2. **Fit.** A Bradley-Terry model gives each AI model a strength. Extra terms measure the push from order, length and formatting at the same time, so strength and style are pulled apart.
3. **Be honest about the evidence.** Votes on one question, or by one judge, are treated as related. That widens the ranges.
4. **Rank twice.** Once from the votes as they are, once with the pushes taken out.

No language model is used. It is a small statistical fit that runs in seconds.

## Does the correction work?

**With a known truth.** We took the real pairs and real answer lengths from MT-Bench and simulated the votes, so the true strengths are known. The number is the average error in a model's score, in points, over 100 runs. **The votes here are simulated.**

| Planted length bias | No correction | Only pairs of similar length | judgebias |
|---|---|---|---|
| None | 1.07 | 2.46 | 1.09 |
| Twice as long wins 55% | 2.31 | 2.47 | 1.12 |
| Twice as long wins 60% | 3.43 | 2.47 | 1.17 |
| Any longer answer gets the same push | 2.23 | 2.59 | 1.24 |

- With no bias, it raised a false alarm in 4 of 100 runs. A 55% push was reported in all 100. So the quiet MT-Bench result is not for lack of votes.
- The last row breaks the model's own assumption, and the correction still helps.
- The same test on 20,000 Arena pairs gives the same picture, with smaller gains (`bench/results/results.json`).

**On votes it has not seen.** Do these terms help to predict real votes?

| Votes | Right with strengths only | Right with order, length and formatting |
|---|---|---|
| MT-Bench, people | 80.0% | 80.7% |
| MT-Bench, GPT-4 | 92.2% | 92.1% |
| Arena | 63.0% | 64.8% |

Only the Arena gain is clear. For both MT-Bench sets, the difference in log loss is within noise.

## Limits

- The 95% ranges can be slightly too narrow. In a separate simulation with no length bias, length raised a false alarm in 15 of 200 runs, where 10 are expected.
- It shows that votes lean towards longer answers. It cannot show why.
- Confident tone, rater skill and factual errors are not measured.
- The length effect is modelled per doubling. Real people may stop caring past some length.
- A tie, and "both are bad", count as half a win for each side.
- MT-Bench has almost no headers or bold text, so those can't be measured there.

## Run the measurements again

```sh
uv run pytest
uv run python bench/fetch.py       # about 10 MB, counts only for Arena
uv run python bench/evaluate.py    # about a minute
uv run python bench/build_demo.py
```

## Data

MT-Bench human judgments and Arena human preference 140k, both CC BY 4.0. The repo holds who was compared, who won, and counts. No questions, answers or judge names. See [DATA_LICENSES.md](DATA_LICENSES.md). The code is MIT.
