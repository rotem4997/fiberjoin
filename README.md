# fiberjoin

A traced sheet of papyrus stops at a gap. Which sheet goes on behind it? fiberjoin compares the fibres on both sides, follows the sheet through the scan between them, and names the sheet it finds most likely, or says "unsure". It writes its joins as same-winding points for VC3D and [the spiral fitter](USE.md#into-the-teams-spiral-fitter), named so that the fitter's object store ties them to the right two pieces. CPU only, no training, no model weights.

It joins papyrus that is already traced and opens none that is new. Status: a research prototype.

![One strip above a gap, with three possible continuations below it](docs/which-wrap.png)

*The strip above the gap is the same three times; below it are three of the seven wraps that were compared. The white line of mineral grains goes on in w030 only. This is one of the 17 held-out places where the answer was `match`, picked because it is easy to see; each strip's contrast is stretched separately. Scan data: Vesuvius Challenge, CC BY-NC 4.0.*

## Which command for your gap?

| what you have | command | what it needs |
|---|---|---|
| **pieces that touch** | none: [join what touches](RESULTS.md#onesheets-pieces-in-phercparis4-against-joining-what-touches) links more of them | |
| one trace with a gap in it: do both sides lie on one sheet? | `match ... --include-source` | an edge at least 24 mm wide with 3 mm of papyrus behind it, on both sides, and the neighbouring wraps |
| a trace that ends at a gap: which other trace goes on? | `match` | the same |
| pieces that a checker such as [OneSheet](https://github.com/praysimanjuntak/onesheet) cut from one trace | `pieces` | the trace as it was before the cut, and the neighbouring wraps. The mesh may be missing at the cut, over up to 0.75 mm; it then finds about a third |
| separate patches, never one trace | `patches`, [experimental](PATCHES.md) | about 6 mm or more of facing edge; most answers are "can't tell" |
| joined pieces, and you want one surface of them | `surface`, [new in 0.9](USE.md#one-surface-from-the-joined-pieces-surface) | the answers of `pieces` or `patches`; if you have good winding numbers, use [fold-join](https://github.com/Wezylnia/fold-join) instead |

## Install and try

    git clone https://github.com/rotem4997/fiberjoin
    cd fiberjoin
    pip install ".[compressed]"
    fiberjoin match examples/tears/PHerc0139.json --source w030 --side below --edge 2695 --centre 1368 --gap 3 --include-source

About a minute on a 4-core Linux machine, with about 250 MB of open data to download. The answer is `match`, w030, confidence 0.995.

**On your own meshes:** [how to write the list, all options, and how to read each answer](USE.md). Used by us on Linux. The tests, with a small `pieces` and a small `patches` run, also pass on GitHub's Windows and Apple silicon Mac machines (0.8.2), and a user reports that `pieces` works on their Mac.

## Results

"Linked" counts `join` and the weaker `likely` together. Every test with its limits, by version: [RESULTS.md](RESULTS.md).

<a id="try-it-on-a-gap-in-a-trace"></a><a id="gaps-never-used-before"></a><a id="080-small-pieces-of-one-trace"></a><a id="onesheets-pieces-in-phercparis4-against-joining-what-touches"></a><a id="experimental-separate-patches"></a><a id="070-where-two-sheets-touch"></a><a id="known-fault-distances-beside-a-hole-or-an-edge"></a><a id="known-weakness-of-pieces-gaps-between-the-pieces"></a><a id="where-the-next-sheet-touches-at-the-cut"></a><a id="at-natural-changes-of-sheet-it-joins-too-often"></a><a id="cut-traces"></a><a id="next-to-windcon"></a><a id="checked-against-a-separate-unrolling"></a><a id="twelve-more-cut-traces"></a><a id="does-it-join-pieces-that-do-not-belong-together"></a><a id="wrong-joins-in-050-and-the-guards-of-060"></a><a id="does-a-join-hold-when-the-input-moves"></a><a id="when-the-fibres-are-weak"></a><a id="phercparis4"></a><a id="version-020-hidden-gaps-and-the-first-tears"></a><a id="example-a-trace-that-changes-sheet"></a><a id="install"></a><a id="use"></a><a id="long-meshes-and-segments-without-a-surface-volume"></a><a id="pieces-of-a-cut-trace"></a><a id="known-limit-a-hole-at-the-cut"></a><a id="reproduce"></a><a id="try-it-on-a-real-tear"></a><a id="real-tears-never-used-before"></a><a id="twelve-more-cut-traces-with-joins-that-the-unrolling-disputes"></a>Looking for a section that was here before? The tests are whole in [RESULTS.md](RESULTS.md), the options in [USE.md](USE.md), with [pieces of a cut trace](USE.md#pieces-of-a-cut-trace).

| test | fiberjoin | beside it |
|---|---|---|
| **`pieces`** over a hole in the mesh, up to 0.75 mm, cut by us in released wraps, both sides from one trace; 157 right and 157 wrong pairs in four scrolls, never used before | linked **50** right and **0** wrong (small pieces 22 of 90, wide ones 28 of 67) | version 0.8.0, on 20 of the places: 0 and 0; the plain rule: 65 and 5, and with a stricter limit, 25 um, 37 and 1 |
| **`pieces`**, small pieces cut by us from one trace, mesh still across the cut, with `"follow_um": 48, "patches": true` in the list; 300 right pairs, and 300 wrong ones with the true sheet taken off the list; four scrolls | linked **156** right and **1** wrong | version 0.7.0: 60 and 0; [a plain rule](#a-plain-rule), carrying both sides on smoothly: 195 and 11 |
| **`pieces`**, large pieces, default options, cut by us in the computer in one scroll, PHerc0172; 100 right and 99 wrong pairs, never used before | linked **75** right (48 by `join`) and **0** wrong | version 0.8.2: 54 (46) and 0; the plain rule: 73 and 1 |
| the same places, but the trace slips to the next sheet just before the cut, made by us; 98 pairs that should not be linked | linked **8** (2 by `join`) | version 0.8.2: 13 (12); **the plain rule: 62** |
| OneSheet's pieces in PHercParis4, 733 pairs that do not touch, 423 of them on one sheet | linked 131 (17.9%): 114 on one sheet, 9 on different ones, 8 undecided; **missed our mark of 20%** | joining what touches can't link these |
| the same, 669 pairs that touch | linked 446: 422 on one sheet, 15 on different ones, 9 undecided | **joining what touches: all 669,** 622 on one sheet, 35 on different ones, 12 undecided |
| **`match`**, 137 places where a trace crosses empty space, three scrolls: right sheet first | 78 (57%) | following the scan alone 44%, fibres alone 41%, chance 13%; [plymatch](https://github.com/CarlQLange/vesuvius-plymatch) **106**, or 94 with its strips drawn again |
| the same: it said `match` | 17 times, all right | plymatch 44 times, 42 right |
| the same kind in PHerc0009B, 21 places | 17 | following the scan alone 18, plymatch 17 |
| **`patches`**, natural gaps between separate patches, 110 right and 400 wrong pairs | linked 16 right, 7 of them firmly, and 0 wrong (140 of the 400 could be compared); **missed our mark of 33** | |

- plymatch builds on fiberjoin and replaces its fibre comparison with two small neural networks. The figures in the table are its own. We ran it on 113 other places in PHerc0172, used before in development: right sheet first in 77, ours in 56. But it was sometimes sure and wrong, so [`match --reader plymatch`](USE.md#a-second-reader-of-the-fibres-plymatch) shows its ranking beside our answer and never decides. Other tools built on fiberjoin also report better results in places: [wrapcode and rectobridge](RESULTS.md#gaps-never-used-before).
- **Not all of the 137 places are tears.** They were found by code. In a rough check of 30 such places in PHerc0139, PHerc0172 and PHerc0009B (none in PHerc1667) the papyrus was broken, holed or crumpled at about 22, with a clear break at only 4; at the other 8 (of the 15 checked in PHerc0139) the sheet goes on and the trace runs beside it, which is easier to follow in the scan than a real hole. So the 57% may be better than what a real tear gives.
- The small pieces were cut by us from smooth released traces, about 4.6 mm wide, and the trace still ran across the cut. **For pieces this small, [set the two options](USE.md#long-meshes-and-segments-without-a-surface-volume) in your list;** the result was not measured with the defaults. OneSheet's pieces were run with them too.
- In the two rows on OneSheet's pieces, "one sheet" and "different" are by the automatic winding numbers of [sheetwalk](https://github.com/musicowololo-source/sheetwalk), not by people.
- <a id="a-plain-rule"></a>**The plain rule** carries both meshes on smoothly over the gap and links them if they meet within 35 um, without scan, fibres or neighbours. **On large pieces of one smooth trace it finds about as many right links as fiberjoin,** 73 to our 75, with 1 wrong link to our none. The difference is where the trace has slipped to another sheet just before the cut: it linked 62 of 98 such pairs, fiberjoin 8. If you are sure that your trace doesn't slip, the plain rule may be enough. On small pieces it links more, but is wrong 11 times to our once; made stricter, down to our 1 wrong link (15 um, chosen afterwards), it finds 105 right to our 156. Both sides came from one smooth trace, which favours it: they fit by construction, and the wrong sheets were at least 47 um away. On separately traced patches it was not measured.
- "Right" is otherwise mostly the released trace, which can itself be wrong at a gap. Most scrolls and wraps are those used in development, and neighbouring places are not independent.

## Limits

- **"Unsure" is the usual answer.** `match` committed at 12% of the 137 places, and 13 of its 17 answers are in PHerc0139. `pieces` leaves about half of the right pairs between small pieces open, and a quarter between large ones.
- **Look whether your trace leaves the scroll.** Some released traces run on beyond it, where the scan is empty, such as the outer wraps of PHerc1667. `pieces` doesn't notice, and `gap_without_papyrus` usually reads 0 there. Don't rely on a link at such a place.
- **The result for large pieces is one test in one scroll.** The cuts were made in the computer; none is a natural tear. No wrong link in 99 still allows about 3% wrong. The meshes there have a node every 0.158 mm (meshes with one every 0.187 mm, as in PHerc0139, were used in development only). On other meshes, such as the released ones of PHerc1667 with one every 0.05 mm, the answer is that of 0.8.2: the new rule has no valid test there yet ([a correction](RESULTS.md#correction-pherc1667-1-january-2027)). Smaller pieces (under 2 mm behind the cut, or under 11 mm2), as most of OneSheet's are, are judged as in 0.8.2; in the same run, at places used before, both versions linked 12 of 30 right pairs and none of 30 wrong ones. At ragged cuts it linked 3 of 23 slipped traces where 0.8.2 linked none, and 21 of 24 right pairs against 13.
- **`match` can name a neighbour when the true sheet is not in your list.** It did at 2 of 87 places in the released traces of PHerc0172, used in development, where a neighbour ran within about 0.15 mm; at 181 other gaps never. List all the wraps near the gap.
- **At damaged places `pieces` links about a quarter.** At 112 places in released traces of PHerc0139 and PHerc0172 where the scan shows damaged papyrus, with the mesh cut by us along the damage, a draft of 0.9 linked 29 of 112 right pairs (13 by `join`; version 0.8.2: 11), none of 109 pairs of neighbouring sheets, and 2 of 92 where we made the trace slip to the next sheet just before the damage. The places were used in development, "right" is the released trace itself, and nobody else has checked this.
- **A hole in the mesh still stops `pieces` more often than not.** Over holes of up to 0.75 mm it linked 50 of 157 right pairs and none of 157 wrong ones, which still allows about 2% wrong. Three earlier versions of this part missed their check. Over wider holes the answer is always `unsure`: at 1.5 mm it found 25 of 170 on ground used in development. **If the edge is at least 24 mm wide, ask `match --include-source` instead, from both sides:** at 44 places used in development, cut by us 26 mm wide with smooth rims and about 0.75 mm of mesh missing, it linked 32 right pairs and 1 wrong one, where `pieces` linked 20 and 0.
- **Where papyrus is missing in the gap, not only mesh, `pieces` links different sheets about four times as often.** On the same 264 cuts at 34 places used in development, 0.8.0 linked 3 of 128 wrong pairs with the papyrus in place and 11 with it emptied in the computer (6 by `join`), and 79 and 82 of 136 right ones. 0.7.0 did the same: 14 of 128. All with the two options for small pieces, gaps of 0.75 and 1.5 mm, cut sideways with smooth rims; not measured with the defaults, for up-down cuts or for ragged rims. On 98 right and 93 wrong pairs never used before, large and small, 0.8.2 linked 44 right ones and no wrong one; why the two sets differ isn't known. 0.9 answers there as 0.8.2 does: a stricter rule for it missed its check. These gaps are made up, not natural. Don't rely on a link over a gap where the scan shows no papyrus.
- **It makes wrong joins where two sheets touch and the true one is not in your list:** [2 of 173](RESULTS.md#070-where-two-sheets-touch) for 0.7.0, and 6 of 139 in an earlier test of the same check with a looser limit, 50 um instead of 45. List every wrap you have.
- **Where a trace itself changes sheet it joins too often:** 0.7.0 linked [16 of 218 such places](RESULTS.md#at-natural-changes-of-sheet-it-joins-too-often) in PHerc0139 (17 with the distance corrected in 0.8.0), and only 6 of 46 where the sheet goes on, by version 1.0 of AndreasHad04's unrolling. By its version 1.1 it is 18 of 255 and 5 of 16. 0.8.0 as a whole was not run there. It does not correct a winding count.
- **A change of sheet inside the gap can be missed,** because a compared strip can reach into the gap. With the true wrap missing from the list, 0.6.0 linked [7 of 260 wrong cuts](RESULTS.md#known-weakness-of-pieces-gaps-between-the-pieces). Later versions were not tested for this by itself.
- **The fibres do not help everywhere.** At the places above in PHerc0172 (20) and PHerc0009B (21) `match` was no better than following the scan alone.
- **It has not been shown to improve a spiral fit.** In short fits of three small areas its joins hardly changed the result.
- Look at every join in the scan before you rely on it.

If you joined pieces with 0.6.0 or earlier, run them again: there were more wrong joins where sheets touch. Up to 0.7.0 a [distance beside a hole or an edge](RESULTS.md#known-fault-distances-beside-a-hole-or-an-edge) could be wrong, and `pieces` stopped on macOS, Windows and Python 3.14 ([issue 1](https://github.com/rotem4997/fiberjoin/issues/1), thanks to kmbrgandhi).

## How it works

The part that follows the scan is [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport) (MIT), included here. What this project adds is the fibre match, the rule that combines the two, and an answer of "none of these".

1. Average the CT layers of a strip on each side of the gap into four depth bands and keep only fibre-sized detail.
2. Straighten the fibres locally, so that both strips describe the pattern at the middle of the gap.
3. Correlate the two profiles in 2.8 mm blocks (smaller for pieces), allowing a sideways shift that changes slowly along the strip. Express the score against chance scores from the same strips, slid far apart or mirrored.
4. Extend the source mesh over the gap with Papyrus Profile Transport and measure how far each candidate lies from its end.
5. Turn both into a probability for each candidate and for "none of these". Say `match` from 0.8.

## Credits

The idea is not new. David and Sean described a "fiber fingerprint" in the Vesuvius Challenge Discord (September and October 2026), and Kendra suggested matching groups of fibres (2 October 2026). Qual and waldkauz worked on matching single fibres. Diego-dcv's vesuvius-topological-grid measured fibre striations inside a closed scroll. Papyrologists have long joined loose fragments this way.

The surface extension is Papyrus Profile Transport by r-echeverri, with a thin-plate fill by nestorvfx (both MIT, licences in `fiberjoin/_ppt/`). AndreasHad04 published the separate unrolling used as a check. ghostkit by EconLearn listed the w068/w069 overlap.

`pieces` grew out of feedback from praysimanjuntak, author of OneSheet, who sent a cut trace to try. [windcon](https://github.com/praysimanjuntak/windcon), by the same author, also makes same-winding points for the spiral fitter, by following sheets through slices of the scan. It needs no existing patches; fiberjoin starts from patches that already exist and compares their fibres. The two complement each other: see the [side-by-side comparison](results/windcon/README.md).

[fold-join](https://github.com/Wezylnia/fold-join) by Wezylnia joined traced pieces into one surface before `surface` did.

Data: Vesuvius Challenge open data. The separate patches of the experimental test are from "Traced papyrus sheets in 25 Herculaneum scrolls (herculaneum-traced-sheets)" by ROSSAAT, made from scans by ScrollPrize / Vesuvius Challenge, CC BY-NC 4.0. The code was written with Claude.

MIT licence.
