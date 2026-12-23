# fiberjoin and windcon on the same gaps

windcon: https://github.com/praysimanjuntak/windcon by praysimanjuntak (MIT), commit e905a32. Run here with its default settings. 23 December 2026.

They complement each other: fiberjoin makes fewer mistakes and is nearly the only one to join across the height of the scroll; windcon joins more along the winding.

| test | places | fiberjoin joins (wrong) | windcon joins (wrong) | both joined | right by at least one |
|---|---|---|---|---|---|
| hidden gaps, 2 mm | 171 | 75 (1) | 52 (4) | 24 | 99 |
| hidden gaps, 5 mm | 140 | 18 (0) | 5 (2) | 1 | 20 |
| real tears, held out | 239 | 17 (0) | 21 (5) | 2 | 31 |
| real tears, development | 159 | 33 (0) | 17 (2) | 6 | 42 |

Development tears were used to set fiberjoin's rule, so they favour it.

By direction, held-out tears and hidden gaps together (550 places):

| gap | places | fiberjoin joins (wrong) | windcon joins (wrong) |
|---|---|---|---|
| across the scroll's height | 339 | 67 (1) | 1 (0) |
| along the winding | 211 | 43 (0) | 77 (11) |

Onesheet cuts on six official PHerc0139 wraps (230 cuts, strips of 3-6 mm): right joins 103 fiberjoin, 75 windcon, 50 shared, 128 by at least one. Wrong: 0 and 10, plus 19 cuts where windcon's chains disagree.

The 54 pieces of the 45-47 trace: windcon ties 20 pairs, fiberjoin 14, 11 shared, 23 together. By the sheet numbers of AndreasHad04's [separate unrolling](https://github.com/AndreasHad04/pherc139-unrolled) none ties two sheets (those are automatic too). The 11 shared pairs are the 11 that fiberjoin joined in all three of its runs (0.3.0). The pieces were sent by windcon's author.

## Method
- windcon's tracer on every 5th slice, its smoothing and its linking between slices. The tracer was ported to numba for speed; on four 600 px test crops the paths equal the original's to 1e-5 px (`check_fast.py`).
- PHerc0172 is brighter and finer than the scan windcon was tuned on, so its slices were rescaled (size and brightness). windcon was not scored there without this change. The other two scrolls ran as they are.
- A chain joins if one of its paths has 5 vertices on the source wrap before the gap and 5 on a wrap after it, within 6 px (windcon's own scoring rules). A place is joined if at least 80 % of the crossing chains agree. Window: the same width as fiberjoin's strip, 5 mm on each side.
- "Right" is the official trace, or a trace within 47 um of it.
- fiberjoin's joins are its `match` answers: the 0.2.0 rule in the hidden gaps, the 0.3.0 rule at tears and cuts. The `likely` answers of 0.4.0 are not counted.
- `places.json` lists every gap and tear with both answers. `code/` holds the scripts as they were run, with fixed local paths, so they need editing to run elsewhere. `code/fast.py` is a port of windcon's tracer (MIT, `code/LICENSE-windcon`).

## Limits
- windcon was not made to jump 2-5 mm gaps. It makes constraints over whole scrolls and needs no existing patches; fiberjoin needs patches.
- In hidden gaps the papyrus is still in the scan, which helps both tools' scan following. windcon even needs it.
- Only the scan around the test places was traced.
- One scoring rule was changed after a first partial look, in windcon's favour: a point within 6 px of the source wrap counts as on it even if another wrap is nearer.
- Asking for two agreeing chains removes windcon's wrong joins in the gaps and tears (35, 1 and 6 joins left in the first three rows). That limit was chosen after seeing the results.
- Official traces can be wrong. Of 5 wrong windcon joins in gaps and tears on PHerc0139, 3 could be checked with AndreasHad04's sheets: all three are really wrong. Of 13 wrong joins at the wider onesheet strips (4 and 6 mm), 7 are wrong, 2 look like errors of the official trace, 4 could not be checked.
- 96 of the 239 held-out tears cannot be measured by fiberjoin; they count as not joined.
- fiberjoin's hidden-gap answers were recomputed from the stored scores with the released rule, because the `both_*` flags in `fresh_PHerc0172_2mm.json` and `fresh_PHerc1667_2mm.json` come from an earlier fit.
