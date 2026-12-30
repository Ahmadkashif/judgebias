# Status

State: done

- Tests, from a clean copy: `20 passed in 16.68s`
- Demo: `uv run judgebias demo` (about 14 s, offline, writes `demo/index.html`)

| # | Acceptance criterion | Evidence |
|---|---|---|
| 1 | JSON lines or CSV, bad rows named | `test_files_can_be_json_lines_or_csv`, `test_bad_files_are_explained`, `test_counting_marks` |
| 2 | Effects with 95% ranges | `test_planted_order_and_length_pushes_are_measured`, `test_swapping_the_two_sides_changes_nothing_but_order` |
| 3 | Strong models that write more are not a length bias | `test_strong_models_that_write_more_are_not_called_length_bias`, `test_false_alarms_are_rare` |
| 4 | Related votes are not independent evidence | `test_votes_that_repeat_a_question_widen_the_range` |
| 5 | Unmeasurable effects are listed, never cleared | `test_order_is_not_judged_or_cleared_when_it_never_varies` |
| 6 | Ranking before and after, with ranges | `test_correction_brings_scores_back_to_the_truth`, `test_a_model_that_never_loses_gets_a_finite_score` |
| 7 | Offline demo, one page, phone width | `test_demo_is_offline_and_self_contained`, `test_names_cannot_break_the_page`, viewed at 1280 and 375 px |

## Known gaps

- The length effect is an association. A longer answer may deserve to win, so the corrected ranking is not proven to be the better one.
- MT-Bench, the main data, shows no clear bias and no change in ranking. The clear effects come from the second set, Arena.
- The proof that the correction works uses simulated votes on real pairs.
- Ranges can be slightly too narrow: 7.5% false alarms for length against 5% expected, in 200 simulated runs.
