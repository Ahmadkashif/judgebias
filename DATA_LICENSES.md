# Data sources and licences

All fetched on 2026-12-31.

## MT-Bench human judgments

- Source: https://huggingface.co/datasets/lmsys/mt_bench_human_judgments, revision `f7d2896d2cc5d80f8b55c2bbc722613555233c25`.
- Licence: CC BY 4.0 (`license: cc-by-4.0` on the dataset page).
- Credit: Zheng and others, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", 2023, https://arxiv.org/abs/2306.05685.
- How: the two data files, downloaded once.

## Arena human preference 140k

- Source: https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k, by LMArena.
- Licence: CC BY 4.0. The dataset page adds: "User prompts are licensed under CC-BY-4.0, and model outputs are governed by the terms of use set by the respective model providers."
- How: range requests for six columns only: session id, the two models, the winner, and the page's own length and formatting counts. The prompts and answers were never downloaded.

## What is in this repo

`src/judgebias/demo_data.json.gz` (1.8 MB) is a changed version of both sets. It holds model names, the winner, and counts of words or tokens, list items, headers and bold phrases. Question, judge and session ids are replaced by plain numbers. There are no prompts, answers or judge names.

The licence text is at https://creativecommons.org/licenses/by/4.0/.
