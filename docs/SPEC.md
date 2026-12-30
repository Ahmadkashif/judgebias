# judgebias: spec

**User.** Someone who ranks AI models from votes between pairs of answers, by people or by an AI judge.

**Job.** Say how much the votes were swayed by which answer came first, by length and by formatting, and give a ranking with those effects taken out.

## Acceptance criteria

1. Votes come from a JSON lines or CSV file, with the answers or with counts. Bad rows are named.
2. Order, length, list, header and bold effects are each given as a chance of winning between two equally strong models, with a 95% range.
3. When stronger models simply write more, that is not reported as a length bias.
4. Votes on the same question or by the same judge do not count as independent evidence.
5. An effect the data cannot show is listed as not measured, with the reason. It is never cleared.
6. The ranking is shown before and after the correction, with a range on every place.
7. `judgebias demo` runs offline on real votes and writes one self-contained page that works at phone width.

## Out of scope

- Deciding whether a longer answer deserves to win. The tool measures the push, not its merit.
- Confident tone, rater skill and fact checking.
- Collecting votes.
