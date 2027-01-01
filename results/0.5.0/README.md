- `moved_strips_PHerc0139.json`: what `pieces` says about a cut at `first`, and again with the strips moved. The keys of `when_moved` are pixels along the cut and back from it. For w024 to w035 only the 86 cuts first called `join` or `likely` were repeated; for the trace in 54 pieces, all 53 that could be tested. `turns`: see `../0.4.0/`.

Also in 0.5.0: in the hidden-gap files `../fit_*.json` and `../fresh_*.json` the `both_` fields and their summary were computed again from the stored scores with the released rule. Several files still held the answers of an earlier fit. The README tables were right and do not change.

- `right_and_wrong_cuts_PHerc0139.json`: the last test on w036 to w039, w050 and w053 to w059. `cut` is right or wrong; for a wrong one, `other_wrap` is where the trace goes on and `which` says which piece stays on `trace`. `limit` is the confidence needed for a match (0.8 is the released one). `when_moved` is given for links only.
- `onesheet_cuts_PHerc0139_w024-w035.json`: the answers of 0.5.0 on the cuts in `../0.4.0/`, where the single tests are.

The `turns` labels in this folder were computed again after the release, with the `second_layers` of the unrolling as well as its main surfaces. `unclear` is new. The labels in `../0.4.0/` use the main surfaces only and overstate the disputes.

The answers in these files came from a separate script that decides a little differently from `pieces` whether another wrap lies on the trace. The main RESULTS.md gives the counts by the tool's own rule.
