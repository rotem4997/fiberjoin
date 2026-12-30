# The test of 0.8.0: small pieces of one trace

Run once, on 30 December 2026. The rule and the places were fixed first, and nobody who worked on the change saw the places before the run.

- `pairs.csv`: 800 pairs, one per line: where it is, `truth` (`one sheet` or `different sheets`), whether the next sheet touches at the cut, the gap, the mesh behind the cut on both sides, and the answer of each version. The column `repair` is 0.8.0. `compared` says whether at least one strip was measured against the candidates.
- `answers.json.gz`: the full report for each pair. Neighbouring patches are called n0, n1 and so on there.

How the pairs were made: a trace patch was cut in two, straight, with a corner, or with the ragged outline of real OneSheet cuts. A right pair is the two halves. A wrong pair is one half and a piece of a neighbouring sheet, 47 to 400 um off, laid in the place of the other, with all true sheets taken off the list. In PHerc0139 and PHercParis4 a place was thrown away unless a second unrolling agreed.

- `small`: 300 + 300 pairs, run with `"follow_um": 48, "patches": true`.
- `large`: 100 + 100 pairs, patches of 15 mm, whole wraps listed, default options.

A link is `join` or `likely`. The limits set before the run: at least 10 points more right links than 0.7.0 and at most 3 wrong ones in the small group, at most 2 of them where sheets touch, at least 20% right by `join` alone in PHercParis4, the 95% range of the gain above zero, and no scroll losing more than 5 points. In the large group: at most 3 points of right links lost, at most 1 wrong link more than 0.7.0, and at most 2 in all. All were met.

Data: Vesuvius Challenge open data, CC BY-NC 4.0. These places are used now: a later version needs others.
