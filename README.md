# fiberjoin

Joins traced papyrus patches across gaps, tears and cuts, and writes the joins as same-winding points for VC3D and the spiral fitter. It weighs two things: whether the fibres on both sides match, and where the scan leads the sheet inside the gap. CPU only, no training, no model weights.

When a sheet is torn, several nearby wraps are possible continuations. Following the sheet through the scan works while there is papyrus to follow. The fibres on both sides are separate evidence: a group of neighbouring fibres keeps its spacing and strength across a gap.

The part that follows the scan is [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport) (MIT), included here. What this project adds is the fibre match, the rule that combines the two, and an answer of "none of these".

Two commands:

- `fiberjoin match`: which wrap continues this one across a gap or a tear?
- `fiberjoin pieces`: a sheet-switch checker such as [OneSheet](https://github.com/praysimanjuntak/onesheet) cut this trace; which pieces still belong together?

Status: 0.6.0, a research prototype. If you joined pieces with 0.5.0 or earlier, run them again: see [below](#wrong-joins-in-050-and-the-guards-of-060). `pieces` has a [known weakness](#known-weakness-of-pieces-gaps-between-the-pieces) where there is a gap between two pieces, not fixed yet.

## Results

### Real tears never used before

239 tears from three scrolls, set aside until the rule was final. 137 could be measured; at the others there was too little surface, or the true wrap could not be compared.

| scroll | measured | chance | fibres only | follow the scan | **both** | right when it said "match" |
|---|---|---|---|---|---|---|
| PHerc0139 | 66 | 11% | 27 | 31 | **41** | 13 of 13 |
| PHerc0172 | 20 | 14% | 6 | 9 | **8** | 2 of 2 |
| PHerc1667 | 51 | 16% | 23 | 20 | **29** | 2 of 2 |
| all | 137 | 13% | 41% | 44% | **57%** | 17 of 17 |

- With the true wrap taken off the list it never said "match" (0 of 137). In 42 other tears the true wrap could not be compared, and there too it never said "match".
- Against following the scan alone, 38 tears were gained and 20 lost (sign test, p = 0.025). In PHerc0172, with 20 tears, there was no gain.
- It committed in 12% of the tears. Most of that is in PHerc0139.
- New in 0.3.0: the largest strip that can be measured is used, up to 48 x 5 mm. The weights and the limit for "match" are those of 0.2.0.
- A fourth scroll, PHerc0009B, was tried after that with nothing changed: 45 tears, 21 measured. Both together were right in 17, following the scan alone in 18, and fibres alone in only 6. "match" was right 3 of 3 times. So the fibres did not help there.

### Known weakness of `pieces`: gaps between the pieces

Found after the release of 0.6.0, and **not fixed yet**. It limits what every `pieces` result on this page shows. The `match` results, on real tears and hidden gaps, are not affected.

To compare two pieces, `pieces` lays a strip on each side of the cut. Only 70% of a strip has to lie on its own piece, so the strip can reach into the gap. If the trace changes sheet in that part of the gap, the test does not cross the change and can miss it. On real OneSheet cuts of six PHerc0139 wraps, at least one strip had most of its inner edge off its piece in about 70% of the tests.

The tests of wrong cuts further down could not show this, because they put the change of sheet exactly between the two strips. So we ran 0.6.0 again on 302 new places in four scrolls, 186 of them with the shape of a real OneSheet cut. In the wrong cuts the sheet changes at a random point inside the gap:

| | tested | `join` | `likely` |
|---|---|---|---|
| right cuts | 302 | 113 | 7 |
| wrong cuts, all wraps in the list | 260 | **1** | **1** |
| wrong cuts, the true wraps missing from the list | 260 | **4** | **3** |

- So the zeros in the `pieces` sections below hold for simpler cuts, not for every gap, and the joins on real traces were not checked across the whole gap.
- Look at a join in the scan before you rely on it, and list every wrap you have.
- The wrong cuts counted here have wraps at least 47 um apart. At 25 more places the wraps were closer: no wrong link with all wraps listed, 5 with the true ones missing.

### Cut traces

OneSheet was run on six official PHerc0139 wraps. Pieces were joined only when each one led to the other at the same strip width.

| strip width | places tested from both sides | joined | wrong | joined to another wrap with the true one hidden |
|---|---|---|---|---|
| 3 to 6 mm | 481 | 199 | 0 | 0 |
| 2 mm | 293 | 45 | 0 | 0 |

- "Wrong" is judged by the official trace, which may itself be wrong at a cut. Many places belong to the same cut at different widths, so they are not independent. All are in one scroll.
- On a trace of the untraced sheet between w045 and w047, sent by OneSheet's author in 54 pieces, 53 of 91 neighbouring pairs could be tested. In three runs whose strips lay about a pixel apart, the same 11 pairs were joined every time and three more only in some runs, so a join is not always stable. With the 11, the largest piece grows from 13.8 to 16.2 cm2.

### Next to windcon

[windcon](https://github.com/praysimanjuntak/windcon) by praysimanjuntak follows sheets through slices of the scan. On the same places, joins (wrong ones in brackets):

| test | places | fiberjoin | windcon | right by at least one |
|---|---|---|---|---|
| hidden gaps, 2 mm | 171 | 75 (1) | 52 (4) | 99 |
| hidden gaps, 5 mm | 140 | 18 (0) | 5 (2) | 20 |
| real tears, 0.3.0 held-out set | 239 | 17 (0) | 21 (5) | 31 |

fiberjoin joined 67 of 339 gaps across the scroll's height, windcon 1. Along the winding windcon joined 77 of 211 (11 wrong), fiberjoin 43 (none wrong). windcon was not made to jump gaps of this size, and unlike fiberjoin it needs no existing patches. [Method, limits and all places](results/windcon/README.md).

### Checked against a separate unrolling

AndreasHad04 published [all 108 turns of PHerc0139](https://github.com/AndreasHad04/pherc139-unrolled), made from the scan without any published trace or hand-set point. It was not used to build or tune this tool. If both sides of a cut lie on one sheet of that unrolling, a join is supported; if they lie on different sheets, a join would be wrong.

| | sides on the same sheet | joined | sides on different sheets | joined |
|---|---|---|---|---|
| 53 tested pairs of the 54 pieces | 36 | 14 in some run, 11 in every run | 17 | **0** |
| places on the six official wraps where both sides are clear | 465 | 189 | 10 | **0** |

- Eleven pairs drawn at random from the 53 would all lie on one sheet in about 0.8% of draws. The idea to compare the 11 joins with these turns came from feedback on Discord.
- Of the 13 tears in PHerc0139 where it said "match", the turns put both sides on one sheet in 11. The other two are unclear there.
- The turns can be wrong too: the same method agreed with 96% of the hand annotations on another scroll, by its author's measure. Only 10 places on the official wraps are real changes of sheet by these turns, so that row says little about how well such changes are caught.

### Twelve more cut traces

The same test on wraps w024 to w035, with every rule fixed beforehand: 191 cuts. These are the answers of 0.5.0 as a separate script computed them; for the tool's own answers see [0.6.0](#wrong-joins-in-050-and-the-guards-of-060). Here the count is per cut, with the answers `pieces` gives. `likely` is new in 0.4.0: a second, weaker answer, kept apart from `join`.

| answer | sides on the same sheet | sides on different sheets | not clear |
|---|---|---|---|
| `join` | 59 | **1** | 5 |
| `likely` | 20 | **0** | 0 |
| `unsure` | 80 | 7 | 14 |
| `conflict` or `other sheet` | 2 | 2 | 1 |

- **Corrected after the 0.5.0 release.** The first version of this table used only the main surfaces of the unrolling and left out its `second_layers`, 153 smaller pieces where a second sheet carries the number of a turn. It therefore said that 4 of the 85 links were disputed. With the whole unrolling it is 1, and 5 are not clear. The text also said that a traced sheet "has no turn of its own"; it has one, in `second_layers`. The error was ours.
- The disputed link is w034 57|72. The papyrus is crushed there, and slices of the 2.4 um scan did not settle it.
- At two other places near our joins one sheet changes its number along the way, as far as the scan shows (picture below). Both are near turns 32 to 34, where the unrolling's README says to look for a mistake first. Claude, an AI model, judged the slices, not a papyrologist.
- With the true wrap and its look-alikes hidden, neither answer linked anything to another wrap. On the six wraps above, which were used to choose the `likely` rule, it did so at 2 of 481 places, and `join` at none.

![Two places where one sheet carries two numbers: scan slices, the trace and the turns](docs/disputed-joins.jpg)

### Does it join pieces that do not belong together?

This is the test that matters most, so its last run used twelve wraps never used before (w036 to w039, w050, w053 to w059) and rules fixed beforehand. The cuts are real OneSheet cuts, 15 per wrap. A change of sheet elsewhere in a gap is not covered: see the [known weakness](#known-weakness-of-pieces-gaps-between-the-pieces).

- A **right** cut: both pieces lie on the same official wrap.
- A **wrong** cut: the same place, but beyond the cut the trace runs on along the next or the previous wrap, as it does after a real change of sheet. Places where the two wraps lie within 80 um of each other were left out.

| | tested | `join` | `likely` |
|---|---|---|---|
| right cuts | 180 | 69 (59 after the repeats) | 17 (14) |
| wrong cuts, all wraps in the list | 438 | **0** | **0** |
| wrong cuts, the true wraps missing from the list | 438 | **0** | **0** |

- It joins about a third of the cuts that should be joined (59 of 180) and says nothing about most of the others.
- None of 438 does not mean never: a true rate of about 0.7% could still give this result, and more if the places are not independent. They are not, since each cut gives up to four wrong ones.
- Do the repeats described below remove wrong links? At the released limit there were none to remove. With the limit lowered to 0.5 and the true wraps missing, 6 of 13 wrong joins survived the repeats, against 84 of 95 right ones. At 0.65 it was 1 of 5 against 75 of 92. So they catch about half or more, at the price of 1 right join in 5 to 9. The numbers of wrong joins are small.
- A trial run on w024 to w035 found an error in the `likely` rule of 0.4.0. A wrap that lay with the trace on one side of the cut was counted as the trace on both. At a real change of sheet this could link the pieces: up to 7 of 160 wrong cuts, depending on how ties fall. Corrected in 0.5.0, it is 0 of 160, with no right link lost. `join` was not affected. If you used `--likely` in 0.4.0, run it again.
- This was measured with 0.5.0 on real cuts in PHerc0139 only. At other places, in three scrolls, 0.5.0 did make wrong joins: see the next section.
- "Right" is the official trace. Changes of sheet inside crushed papyrus, with less than 80 um between the wraps, are not covered.

### Wrong joins in 0.5.0, and the guards of 0.6.0

The same kind of test at more places, in PHerc0172 and PHerc1667 and later in PHerc0139 as well, found wrong joins that 0.5.0 makes and its repeats do not catch. Two things were behind them:

- The listed wraps lie on each other or change places at the cut, so the list itself is unreliable there.
- The scan leads far from the trace, 60 to 125 um, and the fibres agree with the neighbouring sheet. Sheets are about 100 um apart.

`pieces` now says `unsure` in both cases: when another listed wrap lies right on the trace (within 15 um) on one side and not on the other, or two do; and when the scan leads 50 um or more from the trace. It also joins one new kind of cut, however weak the fibres: the scan leads straight to the other piece from both sides (under 35 um) and no other wrap is within 60 um.

The final test used new places in three scrolls, with everything fixed beforehand. It does not cover a change of sheet elsewhere in a gap: see the [known weakness](#known-weakness-of-pieces-gaps-between-the-pieces). Only joins that hold in all six repeats are counted:

| new places | tested | 0.5.0 `join` | 0.6.0 `join` |
|---|---|---|---|
| right cuts, PHerc0139 | 144 | 39 | **38** |
| right cuts, PHerc0172 | 132 | 13 | **27** |
| right cuts, PHerc1667 | 154 | 11 | **10** |
| wrong cuts, all wraps in the list | 1,341 | 1 | **0** |
| the same, the true wraps missing | 1,341 | 2 | **1** |
| wrong cuts, wraps under 47 um apart, all in the list | 233 | 48 | **0** |
| the same, the true wraps missing | 233 | 29 | **34** |

- 0.6.0 wrote no wrong `likely` link in this test. 0.5.0 wrote 2 where the wraps are at least 47 um apart.
- **The test did not quite meet its own condition**, which was no wrong join at all. The one left is w086 to w087 in PHerc0172, in a crushed fold. Neither the scan nor the fibres support the official trace there (45 to 90 um off, fibres at chance), so it may be the trace that changes sheet, but slices of the scan did not settle it. 0.5.0 makes the same join.
- The gain in right joins, 75 against 63, comes from PHerc0172 alone. In the other two scrolls 0.6.0 joins one fewer than 0.5.0.
- **The last row:** in 31 of its 34 joins the two official traces lie within 47 um of each other on both sides of the cut, so they probably follow one sheet and the join is probably not an error. The other 3 are among 107 cuts where the traces do part, and there it may join to the neighbour. List every wrap you have.
- On the 191 cuts of w024 to w035, used to choose the 15 um, 0.6.0 itself gives 49 joins that hold and 6 `likely`. By the separate unrolling the joins are 45 right, 3 unclear and 1 on different sheets (w034 57|72, crushed); the 6 `likely` are right. On the 54 pieces, 12 joins hold instead of 10, all 12 on one sheet of that unrolling.
- **Corrected after the release.** The counts on this page first came from a separate script, which decides a little differently from `pieces` whether another wrap lies on the trace. They are now counted by the tool's own rule. The table above first said 78 right joins for 0.6.0 and 65 for 0.5.0 (now 75 and 63), and 2 and 52 wrong ones for 0.5.0 (now 1 and 48). In the 0.5.0 test with 438 wrong cuts there are still no wrong links, 59 right joins hold instead of 58, and the right `likely` links went from 19 (15 after the repeats) to 17 (14). For w024 to w035 it said 53 joins, 51 right, 2 unclear and none wrong.
- The sections on 0.4.0 and 0.5.0 still show the first count for w024 to w035. By the tool's rule 8 of those 191 first answers of 0.5.0 change: 63 `join` instead of 65, and one of them, w033 14|16, is a real change of sheet. 0.6.0 calls that one `unstable`.
- A wrong cut is put together from two tests, not run as one trace. As a check, traces really put together this way at 4 of the wrong cuts were run through the installed 0.6.0. Three gave the same answer as the count. At w086 to w087, the one wrong join left, it said `unsure`, but it had chosen another place and gap there, so we still count it as wrong.
- This rule is the fourth. The first two failed their tests, and the third passed but refused many right joins (36 on w024 to w035). "Wrong" is by the official traces, which are sometimes wrong themselves, and the places are not independent. The numbers in the other sections are those of the version named there.

[All cuts and the fixed rules](results/0.6.0/).

### Does a join hold when the input moves?

New in 0.5.0. A join that depends on one pixel should not be trusted, so `pieces` now repeats every `join` and `likely` six times with the strips moved: 1 and 2 pixels each way along the cut, and 1 and 2 pixels back from it (a pixel is about 19 um). The papyrus is the same each time. A link that comes out weaker in any repeat is called `unstable` and is not written. This rule was set before the results were seen.

| w024 to w035 | at first | hold in all six | of these, disputed by the unrolling |
|---|---|---|---|
| `join` | 65 | **49** | 1 |
| `likely` | 20 | **15** | 0 |

- The repeats tell something new: joins that held in five of the moves also held in the sixth in 294 of 300 cases. The others did in 51 of 90.
- On the trace in 54 pieces, 10 of 12 joins hold. Two that were known to come and go, 12 with 44 (`join`) and 12 with 51 (`likely`), are both caught. One of the 11 that had held in three runs, 12 with 46, fell to `likely` in one repeat and is now `unstable` too.
- Stable does not mean right. How many wrong links the repeats catch is measured in the section above.
- It costs time: about seven times the tests for each linked pair.

### When the fibres are weak

`match` now also tests the source sheet against itself across a pretended gap of the same size (`own_strength`, in standard deviations above chance). Below 1 it reports `fibres: weak`: the answer then rests mostly on following the scan. The limit was set on places used before, and then tried on 173 new ones: wraps w052-w060 and w073-w079 of PHerc0172 (54 tears, 68 hidden gaps), and hidden gaps in PHerc0009B (48) and PHerc0814 (3).

| source sheet | places | fibres only | follow the scan | both |
|---|---|---|---|---|
| weak | 37 | 14 (38%) | 28 | 31 |
| clear | 116 | 93 (80%) | 70 | 102 |
| could not be tested | 20 | 10 | 12 | 15 |

- So it tells where the fibres can be trusted, not whether the final answer is right. Even on weak sheets, all 6 answers `match` were right.
- Weak places are found in both scrolls (12 of 112 in PHerc0172, 24 of 40 in PHerc0009B), so it is a matter of the place as well as the scroll. The places in PHerc0009B are new, but on wraps used before.
- A second way to read the fibres (`--second-reading`: three thicknesses, all depths) was tried at the same 173 places with its rule fixed beforehand. It did not put the right wrap first more often (150 against 148, 7 gained and 5 lost). It said `match` more often, 98 times against 80, always right, but with the true wrap taken off the list it was wrong 4 times instead of once. So it is off unless you ask for it.
- Masking the holes in the papyrus was tried as well and made the answers worse.

[All places and the fixed rule](results/weak-fibres/).

### Version 0.2.0: hidden gaps and the first tears

These numbers are for the 24 x 3 mm strip (`--small`). The larger strips were not measured on hidden gaps.

The tool picks one wrap out of about 10. "Follow the scan" is Papyrus Profile Transport alone, choosing the wrap nearest to where it ends.

| test | cases | chance | fibres only | follow the scan | **both** | right when it said "match" |
|---|---|---|---|---|---|---|
| hidden gaps, 2 mm | 171 | 11% | 63% | 76% | **82%** | 74 of 75 |
| hidden gaps, 5 mm | 140 | 12% | 42% | 51% | **59%** | 18 of 18 |
| real tears, 2-3 mm | 127 | 11% | 31% | 36% | **52%** | 10 of 10 |

Following the scan alone rarely gives grounds for a "match": fitted the same way, distance alone reached the limit in 1 of the 311 hidden gaps, against 93 (92 right) for both together.

With the true wrap taken off the list, it wrongly said "match" in 3 of 311 hidden gaps and in none of the tears.

By scroll, hidden gaps, follow the scan / both:

| scroll | 2 mm | 5 mm |
|---|---|---|
| PHerc0139 | 57 / 59 of 64 | 35 / 36 of 48 |
| PHerc0172 | 44 / 49 of 66 | 22 / 29 of 58 |
| PHerc1667 | 29 / 33 of 41 | 14 / 17 of 34 |

How this was done:

- The three numbers of the combining rule and the "match" limit were fitted on 204 other hidden gaps in PHerc0139 and PHerc0172, then frozen. PHerc1667 was not used at all before its test, but is scanned and traced differently.
- Hidden gaps are places in official segments where the tool may not see the mesh beyond the edge. The papyrus is still in the scan there, which helps following it.
- Real tears are places where at least 40% (PHerc0139) or 60% (PHerc0172) of the lines across the gap, over 12 mm, meet 0.4 mm or more of empty space. All 159 found were tried; 32 had too little surface beside them. 113 of the 127 are in PHerc0172.

### Limits

- The gain over following the scan is clear on real tears (30 cases gained, 10 lost). On hidden gaps it is smaller (53 gained, 31 lost).
- On real tears it seldom commits. The rest is a ranked guess, and about 4 in 10 tears have too little surface beside them to be tested.
- "Right" means the same wrap as the official trace, or a trace within 47 um of it. The official trace itself can be wrong at a tear. Neighbouring wraps often share a tear, so the cases are not independent.
- Papyrus Profile Transport was made for repairing surfaces, not for choosing a wrap. Its `adaptive` mode is used because it did best of its five on the first 132 cases.
- An earlier test emptied the gap artificially and made the fibres look better than following the scan. Real tears did not confirm that.
- The joins load into the spiral fitter, but have not been shown to improve a fit. Two short fits on a CPU were too short to settle and had no sheet directions from the scan, so they say nothing either way. A better test is running.
- It needs surface volumes of both patches at the same pixel size.

## Example: a trace that changes sheet

In PHerc0172 the official traces w068 and w069 lie on one sheet over about 5 cm2. ghostkit had already [listed this overlap](https://github.com/EconLearn/ghostkit). Which of the two belongs there?

    fiberjoin match examples/PHerc0172.json --source w068 --side left --edge 6200 --centre 2660 --gap 2 --include-source
    fiberjoin match examples/PHerc0172.json --source w069 --side left --edge 6700 --centre 3190 --gap 2 --include-source

Coming from w068 the answer is `match`, confidence 0.997 (fibres 6.5 standard deviations above chance). Coming from w069 at the same border it is `unsure`, 0.15, with "none of these" as the likeliest answer. So w069 probably left its own sheet there. The spacing agrees: inside the overlap the next trace, w070, is 217 um away where about 125 um is normal, while w067 keeps its usual distance.

![Cross-section: w069 drops onto w068](docs/w069.png)

This is one case. In another overlap (w066 and w067) the fibres and the spacing pointed to different traces, so do not use it as an automatic judge.

## Install

    pip install ".[compressed]"

## Use

List the segments in a JSON file. Paths can be local, https or `s3://vesuvius-challenge-open-data/...`. `examples/` holds three ready lists.

    {"voxel_um": 9.362, "level": 1, "cache": "~/.cache/fiberjoin",
     "ct": "path/to/volume.zarr/0", "ct_scale": 1,
     "segments": [{"name": "w048", "mesh": "path/to/x.tifxyz", "volume": "path/to/surface-volume.zarr"}]}

`voxel_um` is the size at level 0; use the level that gives 16-19 um pixels. `ct` is one level of the scan the meshes were traced on, with voxels of 8-10 um, and `ct_scale` turns mesh coordinates into its voxels (0.25 for level 2). Without `ct` only the fibres are used. `layer_step` averages layers that are thinner than about 9 um (4 for the PHerc1667 list). The cache keeps what it downloads (several GB for a full benchmark).

    fiberjoin match examples/PHerc0139.json --source w048 --side right --edge 2439 --centre 667 --gap 2 \
        --include-source --points links.json

- `--side`: where the gap lies, seen from the source segment (`below`, `above`, `left`, `right`).
- `--edge`: the last good row (above/below) or column (left/right), in pixels of the chosen level.
- `--centre`: the position along that edge. The strip compared is 48 mm wide and 5 mm deep, or 48 x 3, or 24 x 3: the largest that can be measured there. `--small` always takes 24 x 3.
- `--include-source`: lets the segment compete with itself, as in this hidden-gap example. Leave it out for a real gap.

It prints the ranked candidates, `confidence`, `none_of_these` (the chance that the true sheet is not in the list), `same_place` (traces that coincide with the winner there) and a verdict, `match` or `unsure`. `--points` writes confident links as same-winding point pairs in VC3D's point collection JSON. Coordinates are those of the mesh; use `--scale` to change frame.

### Pieces of a cut trace

    fiberjoin pieces segments.json --trace trace.tifxyz --pieces folder-of-pieces --points joins.json --report tests.json

`segments.json` lists the neighbouring wraps and the scan, as above, with the scan at level 0. The trace must be the mesh before it was cut. If it has no surface volume, one is built from the scan in `--work` and kept for the next run. Each pair of pieces gets one answer:

- `join`: both sides agree at one width and no confident test disagrees, or the scan leads straight from each piece to the other with no other wrap near. Never where the listed wraps lie on each other or the scan leads 50 um or more from the trace. Only these go into `--points`, if they also hold in the repeats.
- `likely`: not so, but the evidence of two opposite tests, averaged, points to the trace itself. Less certain; written only if you ask, to its own file, with `--likely likely.json`.
- `unstable`: a `join` or `likely` that did not hold when the strips were moved by a pixel or two. Written nowhere but in the report, with what each repeat said.
- `unsure`, `other sheet` (a confident test led to another wrap) or `conflict` (both).
- `not testable`: too little surface.

The ends of each point pair lie inside the pieces, because the fitter often fails to attach points on a rim.

### Reproduce

The new tears (each file takes 10 to 40 minutes):

    fiberjoin benchmark examples/tears/PHerc0139.json --places examples/tears/PHerc0139-tears.json

Hidden-gap tables (3 to 10 minutes per line on 4 cores):

    fiberjoin benchmark examples/PHerc0139.json --gap 2 --trials 70 --seed 9000 --small
    fiberjoin benchmark examples/PHerc1667.json --gap 2 --trials 160 --seed 9000 --small

Use `--gap 5` for the 5 mm rows and PHerc0172 with 70 trials. The `fit_` files in `results/` used `--seed 0 --trials 60`. The raw trials are there too, with the real tears (`real_tears.json`), the first comparison (`comparison/`) and the results of version 0.1.0. Tests: `pip install .[test] && pytest`.

## How it works

1. Average the CT layers of a strip on each side of the gap into four depth bands and keep only fibre-sized detail.
2. Straighten the fibres locally, so that both strips describe the pattern at the middle of the gap.
3. Correlate the two profiles in 2.8 mm blocks (smaller for pieces), allowing a sideways shift that changes slowly along the strip. Express the score against chance scores from the same strips, slid far apart or mirrored.
4. Extend the source mesh over the gap with Papyrus Profile Transport and measure how far each candidate lies from its end.
5. Turn both into a probability for each candidate and for "none of these". Say `match` from 0.8.

## Credits

The idea is not new. David and Sean described a "fiber fingerprint" in the Vesuvius Challenge Discord (September and October 2026), and Kendra suggested matching groups of fibres (2 October 2026). Qual and waldkauz worked on matching single fibres. Diego-dcv's vesuvius-topological-grid measured fibre striations inside a closed scroll. Papyrologists have long joined loose fragments this way.

The surface extension is Papyrus Profile Transport by r-echeverri, with a thin-plate fill by nestorvfx (both MIT, licences in `fiberjoin/_ppt/`). AndreasHad04 published the separate unrolling used as a check. ghostkit by EconLearn listed the w068/w069 overlap.

`pieces` grew out of feedback from praysimanjuntak, author of OneSheet, who sent a cut trace to try. [windcon](https://github.com/praysimanjuntak/windcon), by the same author, also makes same-winding points for the spiral fitter, by following sheets through slices of the scan. It needs no existing patches; fiberjoin starts from patches that already exist and compares their fibres. The two complement each other: see the [side-by-side comparison](results/windcon/README.md).

Data: Vesuvius Challenge open data. The code was written with Claude.

MIT licence.
