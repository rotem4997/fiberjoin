# fiberjoin

Joins traced papyrus patches across gaps, tears and cuts, and writes the joins as same-winding points for VC3D and the spiral fitter. It weighs two things: whether the fibres on both sides match, and where the scan leads the sheet inside the gap. CPU only, no training, no model weights.

When a sheet is torn, several nearby wraps are possible continuations. Following the sheet through the scan works while there is papyrus to follow. The fibres on both sides are separate evidence: a group of neighbouring fibres keeps its spacing and strength across a gap.

The part that follows the scan is [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport) (MIT), included here. What this project adds is the fibre match, the rule that combines the two, and an answer of "none of these".

Two commands:

- `fiberjoin match`: which wrap continues this one across a gap or a tear?
- `fiberjoin pieces`: a sheet-switch checker such as [OneSheet](https://github.com/praysimanjuntak/onesheet) cut this trace; which pieces still belong together?

A third one, `fiberjoin patches`, takes separate patches that never were one trace. It is [experimental and missed its test](#experimental-separate-patches).

Status: 0.8.2, a research prototype. New in 0.8.2: the links go into the object store of the team's spiral fitter and are tied there to the right two pieces ([how](#into-the-teams-spiral-fitter)); the answers are the same as in 0.8.1. New in 0.8: `pieces` finds more right joins between [small pieces of one trace](#080-small-pieces-of-one-trace), and a [fault in measuring distance](#known-fault-distances-beside-a-hole-or-an-edge) is corrected. `pieces` no longer stops with `KeyError: 'renderer'` or `'segments'` where Python starts its workers as new processes, as on macOS, Windows, and Linux from Python 3.14 ([issue 1](https://github.com/rotem4997/fiberjoin/issues/1); thanks to kmbrgandhi for the report and the diagnosis). That was tested on Linux with each way of starting workers; a user reports that `pieces` then ran on an Apple silicon Mac. Since 0.8.1 the tests also run [on GitHub's machines](https://github.com/rotem4997/fiberjoin/actions/workflows/tests.yml), on Linux, Windows and a Mac with Apple silicon, Windows paths with a backslash are read, and strips are built from the scan with less memory and the same answers. Nothing changes for large pieces. It joins papyrus that is already traced and opens none that is new. **Before you choose it: where your pieces touch each other, simply joining what touches links more of them** ([measured on OneSheet's pieces](#onesheets-pieces-in-phercparis4-against-joining-what-touches)); fiberjoin is for the gaps, and there it leaves most pairs open. If you joined pieces with 0.6.0 or earlier, run them again: there were more [wrong joins where two sheets touch](#070-where-two-sheets-touch). It still makes some, there and [at gaps](#known-weakness-of-pieces-gaps-between-the-pieces).

## Which command for your gap?

| what you have | command | what it needs |
|---|---|---|
| one trace with a tear in it: do both sides lie on one sheet? | `match ... --include-source` | an edge at least 24 mm wide with 3 mm of papyrus behind it, on both sides, and the neighbouring wraps |
| a trace that ends at a tear: which other trace goes on? | `match`, without `--include-source` | the same |
| pieces that a checker such as OneSheet cut from one trace | `pieces` | the trace as it was before the cut, **with mesh across the cut**, and the neighbouring wraps |
| separate patches, never one trace | `patches`, [experimental](#experimental-separate-patches) | about 6 mm or more of facing edge; most answers are "can't tell" |

If the pieces touch, you probably don't need this tool: [join what touches](#onesheets-pieces-in-phercparis4-against-joining-what-touches).

**Known limit: a hole in the mesh stops `pieces`.** Where the trace has no mesh at the tear itself, `pieces` usually can't test it ([8 of 8 places tried](#known-limit-a-hole-at-the-cut)), and it says so on the screen. That is not repaired in this version.

**Known limit: papyrus missing in the gap.** Where the scan shows no papyrus in the gap, `pieces` [links different sheets much more often](#080-small-pieces-of-one-trace), also by `join`. Don't rely on a link there.

**Your own meshes.** Write a list like this, next to your folders, and give the place as a row and column of the mesh, the last good node before the gap:

    {"voxel_um": 9.362, "level": 1, "cache": "~/.cache/fiberjoin",
     "ct": "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0", "ct_scale": 1,
     "segments": [{"name": "mine", "mesh": "mine.tifxyz"}, {"name": "next", "mesh": "next.tifxyz"}, {"name": "previous", "mesh": "previous.tifxyz"}]}

    fiberjoin match list.json --source mine --side below --node 72 75 --gap 1 --include-source

- The scan must be the one the meshes were traced on, and `voxel_um` its voxel size. List at least three other wraps: with fewer than four candidates the largest strips are not used.
- `--gap` is the width of the tear in mm. A mesh step is usually 20 voxels, here 0.19 mm.
- A mesh without a surface volume is fine: its strips are read from the scan and kept in the folder `surfaces`.

**Reading the answer.** `match` prints a table for programs and one sentence for you.

| it says | it means | what to do |
|---|---|---|
| `match` | the listed sheet goes on there, confidence 0.80 or more | look at it in the scan, then use the link |
| `unsure`, "comes first" | a ranking, not an answer | a hint where to look |
| `unsure`, "none of the listed" | the true sheet is probably not in your list | add wraps, or `--include-source` if both sides are one mesh |

`unsure` is the usual answer: at the [gaps we tried](#gaps-never-used-before) it said `match` in 12%.

## Try it on a gap in a trace

    git clone https://github.com/rotem4997/fiberjoin
    cd fiberjoin
    pip install ".[compressed]"
    fiberjoin match examples/tears/PHerc0139.json --source w030 --side below --edge 2695 --centre 1368 --gap 3 --include-source

This took about a minute in all on a 4-core Linux machine, and downloads about 250 MB of open data. The answer is `match`, w030, confidence 0.995.

![One strip above a tear, with three possible continuations below it](docs/which-wrap.png)

The strip above the tear is the same three times; below it are three of the seven wraps that were compared. The white line of mineral grains goes on in w030 only. This is one of the 17 held-out tears where the answer was `match`, picked because it is easy to see. The contrast of each strip is stretched separately. Scan data: Vesuvius Challenge, CC BY-NC 4.0.

## Results

### Gaps never used before

These places were found by code: the trace crosses 0.4 mm or more of empty space along at least 40% of its lines (60% in PHerc0172). This page calls them tears for short, but not all of them are. In a rough check of 30 such places in PHerc0139, PHerc0172 and PHerc0009B the papyrus was broken, holed or crumpled at about 22, with a clear break over most of the width at only 4; at the other 8 (of the 15 checked in PHerc0139) the sheet goes on and the trace runs beside it, which is easier to follow in the scan than a real hole. PHerc1667 was not checked.

239 tears from three scrolls, set aside until the rule was final. 137 could be measured; at the others there was too little surface, or the true wrap could not be compared.

| scroll | measured | chance | fibres only | follow the scan | **both** | right when it said "match" |
|---|---|---|---|---|---|---|
| PHerc0139 | 66 | 11% | 27 | 31 | **41** | 13 of 13 |
| PHerc0172 | 20 | 14% | 6 | 9 | **8** | 2 of 2 |
| PHerc1667 | 51 | 16% | 23 | 20 | **29** | 2 of 2 |
| all | 137 | 13% | 41% | 44% | **57%** | 17 of 17 |

Newer tools build on fiberjoin and report better results on some of this. These are their figures; we have not run them.

- [plymatch](https://github.com/CarlQLange/vesuvius-plymatch) by Carl Lange (MIT) replaces the fibre comparison with two small neural networks. On the 137 tears above it reports the right wrap first in 106, against our 78, and 94 against 78 with its strips drawn again from the scan. It is sure more often, and was right in 42 of 44 of those; fiberjoin in 17 of 17. On PHerc0009B both have 17 of 21.
- [wrapcode](https://huggingface.co/RDS777/wrapcode) by RDS777 (MIT) compares fibres over simulated gaps of 2 to 22 mm in PHercParis4. At 5 and 12 mm it reports more right answers than fiberjoin with default settings; with our finer grid the difference is not established, and it says it fails on windings 59 to 76.
- [rectobridge](https://github.com/sqa2022/rectobridge/blob/main/CONTINUATIONS.md) by sqa2022 (MIT) ranks our published hidden-gap measurements by another rule. It reports the right sheet first in 593 of 792 cases, against our 553; the rule was chosen on 588 of them.

- With the true wrap taken off the list it never said "match" (0 of 137). In 42 other tears the true wrap could not be compared, and there too it never said "match".
- Against following the scan alone, 38 tears were gained and 20 lost (sign test, p = 0.025). In PHerc0172, with 20 tears, there was no gain.
- It committed in 12% of the tears. Most of that is in PHerc0139.
- New in 0.3.0: the largest strip that can be measured is used, up to 48 x 5 mm. The weights and the limit for "match" are those of 0.2.0.
- A fourth scroll, PHerc0009B, was tried after that with nothing changed: 45 tears, 21 measured. Both together were right in 17, following the scan alone in 18, and fibres alone in only 6. "match" was right 3 of 3 times. So the fibres did not help there.

### 0.8.0: small pieces of one trace

0.7.0 checks a join by following the scan from before the cut to beyond it. That needs about 1 mm of mesh behind the cut, and where a piece had less, "cannot be asked" was counted as a no. So right joins between small pieces were lost. Now the scan is followed from as many rows of mesh as there are, at least 8. If even those are missing, there is no join, and the report says why.

This is for lists with `"follow_um": 48, "patches": true`. With these a link must also stay within 35 um of the trace, not 45. Without them only the check from before the cut works with fewer rows; the comparison at the cut is as in 0.7.0.

The test: 300 patches from four scrolls, about 4.6 mm wide, each cut in two. Each was tried twice: with its own other half, and with a piece of a neighbouring sheet in its place and the true sheet taken off the list. The places, the rule and the limits were fixed before the run, neither version had seen the places, and it was run once. `join` and `likely` together:

| | right pairs | 0.7.0 | **0.8.0** | wrong pairs | 0.7.0 | **0.8.0** |
|---|---|---|---|---|---|---|
| PHerc0139 | 77 | 18 | **44** | 77 | 0 | **0** |
| PHerc0172 | 107 | 13 | **32** | 107 | 0 | **1** |
| PHerc1667 | 30 | 5 | **9** | 30 | 0 | **0** |
| PHercParis4 | 86 | 24 | **71** | 86 | 0 | **0** |
| all | 300 | 60 | **156** | 300 | 0 | **1** |
| `join` alone | 300 | 51 | **124** | 300 | 0 | **0** |
| the next sheet touches at the cut (part of the above) | 152 | 22 | **54** | 152 | 0 | **1** |

The gain is 32 points (95%: 26 to 38): 106 right links are new and 10 are lost. It comes from the narrow pieces, where 0.7.0 could not ask:

| mesh behind the cut | right pairs | 0.7.0 | **0.8.0** |
|---|---|---|---|
| about 2.3 mm on both sides | 101 | 45 | **49** |
| about 1 mm on one side | 101 | 11 | **52** |
| about 1 mm on both sides | 98 | 4 | **55** |

All of it is due to the check that follows the scan. The [corrected distance](#known-fault-distances-beside-a-hole-or-an-edge) by itself, run on the 132 pairs where the two versions differ, changed 3 answers and neither gained nor lost a link.

**In this test the papyrus was whole at every cut. Where it is missing in the gap, wrong links are much more frequent, also by `join`.** At 34 places used in development, with the scan emptied in the computer over gaps of 0.75 and 1.5 mm, 0.8.0 linked 11 of 128 wrong pairs (6 by `join`) and 82 of 136 right ones. Small pieces, about 4.6 mm wide: 7 of 60 wrong. Wide ones: 4 of 68. These gaps are made up, not natural. 0.8.1 gives the same answers as 0.8.0. Don't rely on a link over a gap where the scan shows no papyrus. A check for this is being built.

What this does not show:

- **Large pieces gain nothing.** Whole wraps with the default options, 100 right and 100 wrong pairs from PHerc0172 (89) and PHerc1667 (11): right 42 before and 44 now, wrong 1 before and 1 now, the same pair.
- **The cuts were made by us, in smooth released traces.** They are not natural tears, and between patches that were traced separately it did [much worse](#experimental-separate-patches).
- In this test the trace itself still ran across the cut, as a trace cut by OneSheet does. Where its mesh is missing there, `pieces` [usually gives no answer](#pieces-of-a-cut-trace).
- About half of the right pairs are still not joined.
- One wrong link in 300 allows a true rate of up to about 1.8%, and one in 152 where sheets touch up to about 3.6%. That one is a `likely`, in PHerc0172, with 1 mm of mesh on both sides and the sheets touching. PHercParis4 had no touching places in the test. Of the 300 wrong pairs 291 could be compared, of the right ones 292.
- "Right" is the released trace or checked patch. In PHerc0139 and PHercParis4 a second unrolling had to agree. In 9 of the wrong pairs, over both groups, the second piece lies on a wrap that we otherwise keep out of development.
- Several versions of this change were tried, and the limit of 35 um was chosen, on other places before the test.
- The tables further down are those of the versions named there. They were not run again with 0.8.0, except as said [below](#known-fault-distances-beside-a-hole-or-an-edge).

[Rule, places and all answers](results/0.8.0/).

### OneSheet's pieces in PHercParis4, against joining what touches

Pieces that somebody else cut, in slices not used while 0.8.0 was being changed (8 of the 300 places of the test above lie in them): [OneSheet](https://github.com/praysimanjuntak/onesheet) 0.19.0, slices 8,000 to 9,000, 887 traces with 1,402 pairs of pieces up to 1.55 mm apart, run once with `"follow_um": 48, "patches": true`. **It missed the mark set before the run:** a link on at least 20% of the pairs that do not touch. It linked 131 of 733, 17.9%, and only 48 of those by `join`.

| pairs | all | `join` | `likely` | linked |
|---|---|---|---|---|
| touching | 669 | 274 | 172 | 446 (67%) |
| gap up to 0.45 mm | 207 | 29 | 45 | 74 (36%) |
| gap of 0.45 to 1.55 mm | 526 | 19 | 38 | 57 (11%) |
| not touching, together | 733 | 48 | 83 | **131 (17.9%)** |

Beside the simplest rule there is, joining every pair that touches, judged by the winding numbers of [sheetwalk](https://github.com/musicowololo-source/sheetwalk):

| | links | one sheet | different sheets | no clear number |
|---|---|---|---|---|
| **join what touches** | 669 | **622** | 35 | 12 |
| fiberjoin, `join` and `likely` | 577 | 536 | 24 | 17 |
| of these, pieces that touch | 446 | 422 | 15 | 9 |
| of these, pieces that do not touch | 131 | 114 | 9 | 8 |
| fiberjoin, `join` alone | 322 | 299 | 17 | 6 |

- **For pieces that touch, the simple rule is the better choice.** It links more right pairs, with a similar share on different sheets: 5.3% against 4.3%, of the links with a clear number.
- What fiberjoin adds is the 131 links across gaps, which that rule cannot make. By sheetwalk 9 of the 123 with a clear number are wrong.
- Not all 733 pairs lie on one sheet: by sheetwalk 423 do, 271 do not, and 39 have no clear number.
- sheetwalk's numbers are an automatic count, not people's, and some of its settings were chosen on part of these slices. AndreasHad04's unrolling covers about a quarter of the pairs and contradicts sheetwalk on 46 of the 397 that both decide.
- 285 pairs could not be tested. One trace stopped the program, because a listed neighbour was too thin to measure. Such a neighbour is now left out and named, also in the report; 0.7.0 stops there too.
- 65 taller traces were left out, and with them most larger pieces, so this says nothing about area.

### Experimental: separate patches

`fiberjoin patches FOLDER --ct SCAN --voxel-um UM --out answers` takes a folder of patches as VC3D writes them, finds the edges that face each other, and says for each pair `same sheet`, `other sheet` or `can't tell`, with a picture. [How to use it](PATCHES.md).

**It missed the mark we had set for it.** On natural gaps between separate patches it linked 16 of 110 right pairs (7 of them firmly) and none of 400 wrong ones, of which 140 could be compared. The mark was 33 of 110.

| right pairs, by gap | pairs | linked | of these `same sheet` |
|---|---|---|---|
| over 0.2 mm, all | 110 | 16 | 7 |
| 0.2 to 0.45 mm | 57 | 8 | |
| 0.45 to 1 mm | 40 | 8 | |
| over 1 mm | 13 | 0 | |
| touching, up to 0.2 mm | 100 | 14 | 8 |

- The other links are `likely`. The command prints those as `can't tell`, with the reason, so expect about 7 answers in 100 right pairs, not 16.
- 53 of the 110 could not be compared at all, most often because the shared edge is too short: the narrowest strip is 2 mm wide. **A link is rare below about 6 mm of facing edge.** Right pairs linked, by the length of that edge: up to 2 mm 1 of 36, 2 to 4 mm 4 of 24, 4 to 6 mm 3 of 31, over 6 mm 8 of 19.
- It said `other sheet` for 2 of the 110 right pairs.
- One scroll, PHerc0139, the scan of 9.362 um. The patches are ROSSAAT's [traced papyrus sheets](https://huggingface.co/datasets/ROSSAAT/herculaneum-traced-sheets) (CC BY-NC 4.0). "Right" means that two unrollings by others, AndreasHad04's and [sheetwalk](https://github.com/musicowololo-source/sheetwalk), agree. Both can be wrong.
- Most separate patches on one sheet simply touch. Joining every pair up to 0.2 mm apart gives most of the gain in area without fibres, and other tools do that.

### 0.7.0: where two sheets touch

Most wrong joins of 0.6.0 that we found are of one kind: the next sheet touches the traced one at the cut. The cut is often only 0.2 mm wide, so whichever sheet the scan is followed along, it arrives on the trace. `pieces` now follows the scan once more, from 0.3, 0.5 and 0.8 mm before the cut to as far beyond it, where the sheets have parted again, with the widest strips that fit.

- A `join` or `likely` that ends up 45 um or more from the trace becomes `unsure`.
- A pair that the other tests left open becomes `likely` if it stays within 35 um, unless the listed wraps contradict each other there.

The test used new places in four scrolls (PHerc0009B, PHerc0139, PHerc0172, PHerc1667), and its rule was written before the places were made. The scrolls and most wraps are those of development. `join` and `likely` together:

| | tested | 0.6.0 | **0.7.0** |
|---|---|---|---|
| the next sheet touches at the cut (30 um or less): right cuts | 173 | 80 | **77** |
| the same, wrong cuts, all wraps in the list | 173 | 0 | **0** |
| the same, wrong cuts, the true wraps missing | 173 | 13 | **2** |
| ordinary cuts: right cuts | 138 | 70 | **74** |
| the same, wrong cuts, all wraps in the list | 128 | 0 | **0** |
| the same, wrong cuts, the true wraps missing | 128 | 7 | **0** |

- **It still makes wrong joins where sheets touch and the true wrap is not in your list:** 2 of 173 here. An earlier test of the same check, with a limit of 50 um, had 6 of 139, so the true rate may well be higher than here. List every wrap you have, and look in the scan at any join there.
- `join` by itself, counted afterwards: 118 right and 0 wrong, against 147 right and 19 wrong in 0.6.0. The other 33 right links and both wrong ones are `likely`, which is written only with `--likely`. So without that option you get fewer joins than before.
- The gain in right links is in PHerc0139 only (82 against 67). The others lost some: PHerc0172 60 against 64, PHerc0009B 5 against 9, PHerc1667 4 against 10.
- Two earlier attempts failed rules written before their tests. The second was the check alone, without the added links: it allowed at most 3% wrong where sheets touch and the true wraps are missing, and got 4.3%. The rule for this version allowed 5%.
- Wrong cuts are counted where the wraps are at least 47 um apart. "Right" is the official trace, which can itself change sheet. The wrong cuts were built, not found.
- The counts in the other `pieces` sections are those of the version named there. The trace in 54 pieces was not run again with 0.7.0, so its joins may differ now.

[Rule, places, scripts and all answers](results/0.7.0/).

### Known fault: distances beside a hole or an edge

Fixed in 0.8.0. Up to 0.7.0 the distance from a point to a traced surface can be wrong where the nearest node of the mesh lies beside a hole or at the edge: the direction of the surface was worked out there from neighbours that do not exist. In the example that showed it, 65 to 90 um was reported where the true distance was 1 um. `match` and `pieces` use this distance, always as the middle value over a strip, so most answers do not feel it.

What was run again, 0.7.0 as it is against 0.7.0 with only this distance corrected:

| published figures | distances that moved | figures that change |
|---|---|---|
| 0.7.0, the 311 places of the table above, all 925 answers | in 142 answers | none |
| tears, PHerc0139, PHerc0172 and PHerc0009B (162 tears) | in 23 tears | none |
| hidden gaps, PHerc0172, 2 and 5 mm (the 124 cases of the table below) | in 6 cases | none |
| `pieces` on the 191 cuts of w024 to w035, 0.6.0's rule | in 56 cuts, by any rule | one `join` (w033 63\|77) becomes `unstable`: 48 joins hold instead of 49, 44 of them right instead of 45 |

- Your own answers can change where a piece has a hole or an edge close to the cut. On those 191 cuts 0.7.0 gives a weaker answer at three places and a stronger one nowhere. The separate unrolling puts all three on one sheet, so there the correction costs right links.
- The rerun of the PHerc1667 tears was stopped part way and is not counted. The hidden gaps there and in PHerc0139 were not rerun.
- Of the [places from sheetwalk](#at-natural-changes-of-sheet-it-joins-too-often) only the 28 pairs that 0.7.0 had turned down by this distance were looked at again. One wrong pair (w031) then passes: 43 um instead of 46, where the limit is 45. So 0.7.0's wrong links there would be 17 of 218 instead of 16. The pairs it had not turned down were not run again.
- Nothing else on this page was run again with only this corrected. That includes [PHercParis4](#phercparis4), where small patches have many edges, so the fault may matter most there; the OneSheet trace in 54 pieces and the other cut traces; the comparison with windcon; and the wrong cuts of 0.5.0 and 0.6.0.
- The 191 cuts were worked out with the tool's own functions in a script, not through the command. The joins of 0.5.0 there do not change.
- The table of tears is 0.3.0's. 0.7.0 gives slightly different counts for PHerc0139 with or without the correction: fibres only 28, follow the scan 30, both 40 of 66, where the table says 27, 31 and 41. "match" is right 13 of 13 times in both.

### Known weakness of `pieces`: gaps between the pieces

Found after the release of 0.6.0. The counts here are those of 0.6.0; the new check also crosses the gap, but this was not tested by itself. It limits what every `pieces` result on this page shows. The `match` results, on tears and hidden gaps, are not affected.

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

### Where the next sheet touches at the cut

In our tests with built cuts, most wrong joins of 0.6.0 are of one kind: the neighbouring sheet touches the traced one right at the cut, and the true wrap is missing from the list. The cut is often only 0.2 mm wide, so whichever sheet the scan is followed along, it arrives on the trace. 0.6.0 on 258 new places in four scrolls, `join` and `likely` together:

| | right cuts joined | wrong cuts joined, all wraps in the list | wrong cuts joined, the true wraps missing |
|---|---|---|---|
| a neighbouring sheet touches at the cut (30 um or less) | 50 of 139 | 1 of 139 | **17 of 139** |
| ordinary cuts | 53 of 119 | 0 of 105 | 0 of 105 |

- So list every wrap you have, and look in the scan at any join where the sheets touch.
- Wrong cuts were built, and are counted where the wraps are at least 47 um apart. "Right" is the official trace.
- Two attempts at a fix failed rules written before their tests. The second also follows the scan from up to 0.8 mm before the cut: 6 wrong joins instead of 18, 41 right ones instead of 50, but its limit was 3% wrong with the true wraps missing, and it came to 4.3%. So neither is released.

### At natural changes of sheet it joins too often

The wrong cuts in the tests on this page were built. We also tried `pieces` on 36 official PHerc0139 wraps, at places where the winding numbers of [sheetwalk](https://github.com/musicowololo-source/sheetwalk) change along one wrap, and judged the answers by version 1.0 of AndreasHad04's unrolling:

| pairs of neighbouring parts of one wrap | tested | 0.6.0 `join` | 0.7.0 `join` + `likely` |
|---|---|---|---|
| on one sheet | 46 | 12 | 3 + 3 |
| on different sheets: the official trace itself changes sheet | 218 | **34** | **15 + 1** |

- 0.7.0 joins half as many here, but by this version the right ones fell by half too, so it does not tell the two kinds apart any better at these places. 0.6.0 gave no `likely` here.

- So it did not correct sheetwalk's numbers, and a `join` where a trace may change sheet needs a look in the scan.
- The parts touch each other here, while OneSheet leaves out the doubtful zone, so these are not error rates for normal use.
- Version 1.1 of that unrolling (25 December 2026) gives new numbers. By it only 16 of these places lie on one sheet and 255 on different ones: 0.6.0 joined 5 and 40, 0.7.0 3 + 2 and 15 + 3. So by 1.1 the wrong joins fell and the right ones did not, but 16 places are few, and most joins here are still wrong by either version.
- One scroll. The official traces and both unrollings can be wrong, and most of the 34 were not settled by eye in the scan.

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
| tears, 0.3.0 held-out set | 239 | 17 (0) | 21 (5) | 31 |

fiberjoin joined 67 of 339 gaps across the scroll's height, windcon 1. Along the winding windcon joined 77 of 211 (11 wrong), fiberjoin 43 (none wrong). windcon was not made to jump gaps of this size, and unlike fiberjoin it needs no existing patches. [Method, limits and all places](results/windcon/README.md).

### Checked against a separate unrolling

AndreasHad04 published [all turns of PHerc0139](https://github.com/AndreasHad04/pherc139-unrolled), made from the scan without any published trace or hand-set point. The counts on this page are by its version 1.0, with 108 turns; version 1.1 has 118 and other numbers. It was not used to build or tune this tool. If both sides of a cut lie on one sheet of that unrolling, a join is supported; if they lie on different sheets, a join would be wrong.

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
- On the 191 cuts of w024 to w035, used to choose the 15 um, 0.6.0 itself gives 49 joins that hold and 6 `likely`. By the separate unrolling the joins are 45 right, 3 unclear and 1 on different sheets (w034 57|72, crushed); the 6 `likely` are right. With the [distance beside holes and edges](#known-fault-distances-beside-a-hole-or-an-edge) corrected, 48 hold and 44 are right. On the 54 pieces, 12 joins hold instead of 10, all 12 on one sheet of that unrolling.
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

### PHercParis4

Weights and limits unchanged; this scroll was never used to choose them.

| test | tests | follow the scan | fibres only | both | right when it said "match" |
|---|---|---|---|---|---|
| hidden gaps, 2 mm, official wraps | 70 | 54 | 42 | 55 | 35 of 36 |
| hidden gaps, 5 mm, official wraps | 49 | 12 | 20 | 22 | 6 of 6 |
| cuts of 0.4 mm in verified patches | 915 | 909 | 577 | 902 | 591 of 592 |
| cuts of 1.5 mm in verified patches | 849 | 746 | 324 | 754 | 217 of 217 |

The last two rows are 90 cuts in 30 patches of the spiral dataset, each tested from both sides at up to six strip sizes, so the tests are not independent. By the first rule of `pieces`, without its repeats, 66 of 85 testable cuts were joined at 0.4 mm and 24 of 88 at 1.5 mm, none to another sheet. With the true sheet hidden, 3 of 1733 tests named another sheet, never from both sides of a cut. Where the scan can be followed, as here, the fibres do not improve the ranking. The official wraps do not always lie on the papyrus in this scroll. [Raw results](results/PHercParis4).

After that the scan was followed on a grid of 48 um instead of 192 um (`"follow_um": 48` in the list), because on this scroll the coarse grid often lost the sheet. The grid was chosen on patches used before, then frozen together with the rule for patch lists and tried once on 45 new patches from other parts of the scroll. A cut counts as joined only if the join holds in all six moves:

| cuts | 0.5.0 | finer grid, `"patches": true` |
|---|---|---|
| right, 0.4 mm | 29 of 44 | 34 of 44 |
| right, 1.5 mm | 6 of 43 | 21 of 43 |
| wrong, true sheet listed | 0 of 64 | 0 of 64 |
| wrong, true sheet hidden | 0 of 64 | 0 of 64 |

The wrong cuts were made by running the trace on along another verified patch, 81 to 344 um away. None of 64 still allows an error rate of up to about 5%. Six more wrong cuts could not be tested. [Rule, places and all tests](results/PHercParis4).

### Version 0.2.0: hidden gaps and the first tears

These numbers are for the 24 x 3 mm strip (`--small`). The larger strips were not measured on hidden gaps.

The tool picks one wrap out of about 10. "Follow the scan" is Papyrus Profile Transport alone, choosing the wrap nearest to where it ends.

| test | cases | chance | fibres only | follow the scan | **both** | right when it said "match" |
|---|---|---|---|---|---|---|
| hidden gaps, 2 mm | 171 | 11% | 63% | 76% | **82%** | 74 of 75 |
| hidden gaps, 5 mm | 140 | 12% | 42% | 51% | **59%** | 18 of 18 |
| tears, 2-3 mm | 127 | 11% | 31% | 36% | **52%** | 10 of 10 |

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
- Tears are here places where at least 40% (PHerc0139) or 60% (PHerc0172) of the lines across the gap, over 12 mm, meet 0.4 mm or more of empty space. All 159 found were tried; 32 had too little surface beside them. 113 of the 127 are in PHerc0172.

### Limits

- The gain over following the scan is clear on tears (30 cases gained, 10 lost). On hidden gaps it is smaller (53 gained, 31 lost).
- On tears it seldom commits. The rest is a ranked guess, and about 4 in 10 tears have too little surface beside them to be tested.
- "Right" means the same wrap as the official trace, or a trace within 47 um of it. The official trace itself can be wrong at a tear. Neighbouring wraps often share a tear, so the cases are not independent.
- Papyrus Profile Transport was made for repairing surfaces, not for choosing a wrap. Its `adaptive` mode is used because it did best of its five on the first 132 cases.
- An earlier test emptied the gap artificially and made the fibres look better than following the scan. The tears did not confirm that.
- The joins load into the spiral fitter, but have not been shown to improve a fit. In short CPU fits of three small areas of PHerc0139, the share of the surface with the right sheet and the right spacing hardly changed: 13%, 34% and 26% without joins, 12%, 37% and 26% with the 102 joins of 0.5.0.
- It needs surface volumes of both patches at the same pixel size.

## Example: a trace that changes sheet

In PHerc0172 the official traces w068 and w069 lie on one sheet over about 5 cm2. ghostkit had already [listed this overlap](https://github.com/EconLearn/ghostkit). Which of the two belongs there?

    fiberjoin match examples/PHerc0172.json --source w068 --side left --edge 6200 --centre 2660 --gap 2 --include-source
    fiberjoin match examples/PHerc0172.json --source w069 --side left --edge 6700 --centre 3190 --gap 2 --include-source

Coming from w068 the answer is `match`, confidence 0.997 (fibres 6.5 standard deviations above chance). Coming from w069 at the same border it is `unsure`, 0.15, with "none of these" as the likeliest answer. So w069 probably left its own sheet there. The spacing agrees: inside the overlap the next trace, w070, is 217 um away where about 125 um is normal, while w067 keeps its usual distance.

![Cross-section: w069 drops onto w068](docs/w069.png)

This is one case. In another overlap (w066 and w067) the fibres and the spacing pointed to different traces, so do not use it as an automatic judge.

## Install

From a clone of this repository:

    pip install ".[compressed]"

## Use

List the segments in a JSON file. Paths can be local, https or `s3://vesuvius-challenge-open-data/...`. `examples/` holds three ready lists.

    {"voxel_um": 9.362, "level": 1, "cache": "~/.cache/fiberjoin",
     "ct": "path/to/volume.zarr/0", "ct_scale": 1,
     "segments": [{"name": "w048", "mesh": "path/to/x.tifxyz", "volume": "path/to/surface-volume.zarr"}]}

`voxel_um` is the size at level 0; use the level that gives 16-19 um pixels. `ct` is one level of the scan the meshes were traced on, with voxels of 8-10 um, and `ct_scale` turns mesh coordinates into its voxels (0.25 for level 2). Without `ct` only the fibres are used. `layer_step` averages layers that are thinner than about 9 um (4 for the PHerc1667 list). The cache keeps what it downloads (several GB for a full benchmark). Since 0.8.0 `pieces` also keeps the parts of the scan it has read there, several GB for a big trace; delete the folder when you are done.

    fiberjoin match examples/PHerc0139.json --source w048 --side right --edge 2439 --centre 667 --gap 2 \
        --include-source --points links.json

- `--side`: where the gap lies, seen from the source segment (`below`, `above`, `left`, `right`).
- `--node ROW COL`: the place as a row and column of the source mesh, the last good node before the gap. It replaces `--edge` and `--centre`.
- `--edge`: the last good row (above/below) or column (left/right), in pixels of the chosen level.
- `--centre`: the position along that edge. The strip compared is 48 mm wide and 5 mm deep, or 48 x 3, or 24 x 3: the largest that can be measured there. `--small` always takes 24 x 3.
- `--include-source`: lets the segment compete with itself. Give it when the tear is inside one trace: the right answer is then the trace's own far side, and without this option it is not among the candidates. In the one case we tried, a made tear in PHerc0139, the answer was `unsure`, "none of the listed" (0.64), without it, and with it `match` on the right sheet, confidence 0.96. That is one example, not a success rate. Leave it out where the trace ends at the gap.

It prints the ranked candidates, `confidence`, `none_of_these` (the chance that the true sheet is not in the list), `same_place` (traces that coincide with the winner there) and a verdict, `match` or `unsure`. `--points` writes confident links as same-winding point pairs in VC3D's point collection JSON. Coordinates are those of the mesh; use `--scale` to change frame.

### Long meshes, and segments without a surface volume

A mesh that goes round the scroll more than once, as in PHercParis4, competes turn by turn: `w038-045@2` is one turn of it, and the turn the source lies on keeps the plain name. A segment listed without `volume` gets its strips from the scan (`ct`) when they are needed; they are kept in the folder `surfaces` names.

`"follow_um"` sets the grid on which the sheet is followed through the scan. The default is 20 voxels; 48 is for small pieces, and is slower. `"patches": true` is for a list of patches that may overlap, instead of one trace per wrap: many patches on one sheet are then normal, and a join is refused only if a patch lies on the trace on one side of the cut and near it, but off it, on the other. Use both together [for small pieces](#080-small-pieces-of-one-trace) a few mm wide; for whole wraps leave them out.

### Pieces of a cut trace

    fiberjoin pieces segments.json --trace trace.tifxyz --pieces folder-of-pieces --points joins.json --report tests.json

`segments.json` lists the neighbouring wraps and the scan, as above, with the scan at level 0. The trace must be the mesh before it was cut. If it has no surface volume, one is built from the scan in `--work` and kept for the next run. Each pair of pieces gets one answer:

- `join`: both sides agree at one width and no confident test disagrees, or the scan leads straight from each piece to the other with no other wrap near. Never where the listed wraps lie on each other or the scan leads 50 um or more from the trace, or 45 um when it is followed from further back (35 um with `"patches": true`). Only these go into `--points`, if they also hold in the repeats.
- `likely`: not so, but the evidence of two opposite tests, averaged, points to the trace itself. Or the other tests left the pair open, but the scan stays on the trace from well before the cut to well beyond it. Less certain; written only if you ask, to its own file, with `--likely likely.json`.
- `unstable`: a `join` or `likely` that did not hold when the strips were moved by a pixel or two. Written nowhere but in the report, with what each repeat said.
- `unsure`, `other sheet` (a confident test led to another wrap) or `conflict` (both).
- `not testable`: too little surface.

A listed neighbour with too little surface to compare is left out, with a message, and named under `left_out` in the report. The other answers then rest on the neighbours that remain, so replace it if it could be the true sheet.

The ends of each point pair lie inside the pieces, because the fitter often fails to attach points on a rim.

#### Into the team's spiral fitter

The fitter in [villa](https://github.com/ScrollPrize/villa) takes its points from an object store. Put the pieces and the links into it with villa's own commands:

    vc_object_ingest --db scroll.vcobj --author NAME --derive-uuids UUID --volume-uuid VOLUME --scale-factor 1 \
        --surface folder-of-pieces --point-collections joins.json --tag fiberjoin
    vc_object_links --db scroll.vcobj --author NAME --link-pcl-surfaces

The second line ties the ends of each link to the surfaces; the fitter also does that when it starts. `VOLUME`, `UUID` and the scale factor must be the ones the rest of your store was made with. The points are in the voxels of your meshes; `--scale` multiplies them if the store uses another scan. villa looks for pieces directly in the folder you give, each with its `meta.json`. If you give single pieces, leave out the slash at the end: with it villa stores them without a name.

Each link carries the names that villa gives its two surfaces (`between_surfaces__A__B`): the `name` in `meta.json`, or else the folder's name without its last ending. villa then ties the ends to these two. For this each name must be the only one of its kind in the whole store, the uncut trace included, because villa keeps one surface per name. Where fiberjoin sees two folders with one name, it says so and leaves the names out of those links; it can't see what else your store holds, and `match` doesn't compare the names of candidates it reads from the web. Links from version 0.8.1 and earlier don't carry them. villa then ties each end to the largest surface near it, so where the uncut trace is in the same store both ends land on that and the link says nothing. Checked with villa at 30 December 2026 on 22 cut traces, with the uncut trace in the store: with the names all 174 links were tied to their two pieces, without them none. This checks that the links arrive, not that they improve a fit.

#### Known limit: a hole at the cut

`pieces` needs mesh that still runs across the cut. Where the trace itself has a hole there, it usually gives no answer: with 0.75 mm of mesh missing, 8 of 8 places we tried came out `not testable`, while all 8 could be tested with the mesh whole (PHerc0139, default options, the same in 0.7.0 and 0.8.0). For a tear inside one trace use `match` with `--include-source`; it needs an edge at least 24 mm wide and 3 mm deep.

### Reproduce

The new tears (each file takes 10 to 40 minutes):

    fiberjoin benchmark examples/tears/PHerc0139.json --places examples/tears/PHerc0139-tears.json

Hidden-gap tables (3 to 10 minutes per line on 4 cores):

    fiberjoin benchmark examples/PHerc0139.json --gap 2 --trials 70 --seed 9000 --small
    fiberjoin benchmark examples/PHerc1667.json --gap 2 --trials 160 --seed 9000 --small

Use `--gap 5` for the 5 mm rows and PHerc0172 with 70 trials. The `fit_` files in `results/` used `--seed 0 --trials 60`. The raw trials are there too, with the tears (`real_tears.json`), the first comparison (`comparison/`) and the results of version 0.1.0. Tests: `pip install .[test] && pytest`.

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

Data: Vesuvius Challenge open data. The separate patches of the experimental test are from "Traced papyrus sheets in 25 Herculaneum scrolls (herculaneum-traced-sheets)" by ROSSAAT, made from scans by ScrollPrize / Vesuvius Challenge, CC BY-NC 4.0. The code was written with Claude.

MIT licence.
