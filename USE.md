# fiberjoin: how to use it

The [README](README.md) says which command fits which gap. Here are the lists, the options and the answers in full.

## Your own meshes

Write a list like this, next to your folders, and give the place as a row and column of the mesh, the last good node before the gap:

    {"voxel_um": 9.362, "level": 1, "cache": "~/.cache/fiberjoin",
     "ct": "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0", "ct_scale": 1,
     "segments": [{"name": "mine", "mesh": "mine.tifxyz"}, {"name": "next", "mesh": "next.tifxyz"}, {"name": "previous", "mesh": "previous.tifxyz"}]}

    fiberjoin match list.json --source mine --side below --node 72 75 --gap 1 --include-source

- The scan must be the one the meshes were traced on, and `voxel_um` its voxel size. List at least three other wraps: with fewer than four candidates the largest strips are not used.
- `--gap` is the width of the tear in mm. A mesh step is usually 20 voxels, here 0.19 mm.
- A mesh without a surface volume is fine: its strips are read from the scan and kept in the folder `surfaces`.

## Reading the answer of `match`

`match` prints a table for programs and one sentence for you.

| it says | it means | what to do |
|---|---|---|
| `match` | the listed sheet goes on there, confidence 0.80 or more | look at it in the scan, then use the link |
| `unsure`, "comes first" | a ranking, not an answer | a hint where to look |
| `unsure`, "none of the listed" | the true sheet is probably not in your list | add wraps, or `--include-source` if both sides are one mesh |

`unsure` is the usual answer: at the [gaps we tried](RESULTS.md#gaps-never-used-before) it said `match` in 12%.

## Lists and options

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

### A second reader of the fibres: plymatch

`match ... --reader plymatch` also asks [plymatch](https://github.com/CarlQLange/vesuvius-plymatch) by Carl Lange (MIT; its reader and networks are copied in `fiberjoin/_plymatch`, with the licence). Our own answer stays exactly as it is. Its ranking of the same candidates is added under `reader`.

- **It is a ranking, a place to look first. It never says `match` and writes no links.** On 181 used places it was sure of a wrong sheet, or sure when the right one was hidden from it, in 9.
- What it adds: on 113 places in PHerc0172, used in development and not on its own page, it put the right sheet first in 77 and we in 56 (only it 33, only we 12). In PHerc0009B, 21 places, both had 17. These are gaps in released traces, judged by the trace. Not run by us on PHerc1667 or PHercParis4.
- For `pieces` it made no difference (1 more right link in 100 pairs), so it isn't offered there.
- It needs PyTorch, which isn't installed with fiberjoin: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- It reads the fibres from the published surface volumes where every sheet has one a level finer than your list uses (`level` 1 in our examples). Otherwise, as for your own traces, it draws the strips straight from the scan named in the list. `--reader-strips volume` or `scan` overrides this, and the output says which way was used. Carl Lange counted 106 of 137 right first with the volumes. With strips drawn from the scan, on a surface he disturbed on purpose as a check, it was 94. We draw without the disturbance and haven't measured how often that is right.
- Drawing from the scan is slow and heavy: allow a few minutes and about 4 GB of memory for one gap.
- The scan must be followed over the gap. Otherwise it says why it wasn't asked.
- Where plymatch is sure, our own reading puts the same sheet first, and the fibres fit at that sheet's mesh and not mainly in front of it or behind it, the answer says that both readers name it (`both_readers_name`). A hint, not a match: on 268 places used in development it was right at 102 and wrong at 1, and at 3 it named a sheet when the right one was missing from the list. It adds five more readings of one sheet.
- It has two networks, one trained on PHerc. 139 and one on PHerc. 172. If your list names one of these scrolls, only the other network is asked; else both. `--reader-network 139`, `172` or `both` overrides this. If your files are renamed copies from one of them, set it yourself.

### Long meshes, and segments without a surface volume

A mesh that goes round the scroll more than once, as in PHercParis4, competes turn by turn: `w038-045@2` is one turn of it, and the turn the source lies on keeps the plain name. A segment listed without `volume` gets its strips from the scan (`ct`) when they are needed; they are kept in the folder `surfaces` names.

`"follow_um"` sets the grid on which the sheet is followed through the scan. The default is 20 voxels; 48 is for small pieces, and is slower. `"patches": true` is for a list of patches that may overlap, instead of one trace per wrap: many patches on one sheet are then normal, and a join is refused only if a patch lies on the trace on one side of the cut and near it, but off it, on the other. Use both together [for small pieces](RESULTS.md#080-small-pieces-of-one-trace) a few mm wide; for whole wraps leave them out.

### Pieces of a cut trace

    fiberjoin pieces segments.json --trace trace.tifxyz --pieces folder-of-pieces --points joins.json --report tests.json

`segments.json` lists the neighbouring wraps and the scan, as above, with the scan at level 0. The trace must be the mesh before it was cut. If it has no surface volume, one is built from the scan in `--work` and kept for the next run. It is used again only for exactly the same mesh and scan; after a correction of the mesh a new one is built beside it. Up to version 0.8.2 this was not checked: there, delete `trace-surface.zarr`, `trace-surface.zarr_rims.zarr` and `surfaces` after every change of a mesh. Each pair of pieces gets one answer:

Two pieces of one cut trace, with mesh and papyrus in the gap, are judged by three measures: where the sheet leads when it is followed through the scan over the cut, how far apart the pieces pass when the shape of each is carried on, and how far the layers of the scan climb between them. Their mean, `apart_um`, must be under 32 um. The fibres can then only speak against a link. This holds for pieces that reach at least 2 mm back from the cut and measure at least 11 mm2, on meshes with a node every 0.150 to 0.159 or 0.178 to 0.190 mm, 20 voxels of a scan of 7.9 or 9.4 um. The first kind was tested, the second used in development only. It needs the level at half the size of the scan you list; if there is none, or the nodes lie otherwise, the report says so under `three_measures`, and the answer is that of 0.8.2. Then:

- `join`: `apart_um` is under the limit and nothing below speaks against it.
- `likely`: the same, but a piece may glide over to another sheet shortly before the cut (`may_glide_um` of 60 or more), or the listed wraps lie on each other, or the fibre tests did not hold in the repeats. `why` says which.
- `unsure`, `other sheet`, `conflict`: as below.

**Where papyrus is missing in the gap, not only mesh, the three measures don't apply, and the answer is that of version 0.8.2.** A stricter rule for this was tried and missed its check, so it isn't in. The report gives the share as `gap_without_papyrus`, from 0.3 on the command names the pair, and [you shouldn't rely on such a link](README.md#limits) without looking.

Smaller pieces, pieces with a hole in the mesh or without papyrus between them, and lists with `"patches": true` are judged by the fibres and the followed sheet:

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

Where the trace itself has no mesh at the cut, `pieces` starts behind the rims of the hole. A link then needs two fibre tests that agree, and over holes wider than 0.75 mm the answer is always `unsure`; the report gives `mesh_missing` and `hole_mm`. It found [50 of 157 right pairs and none of 157 wrong ones](README.md#results). If the edge is at least 24 mm wide and 3 mm deep, `match` with `--include-source` finds more.

### One surface from the joined pieces: `surface`

    fiberjoin surface PATCHES --voxel-um 9.362 --answers answers/pairs.csv --out sheets
    fiberjoin surface PIECES --trace TRACE --voxel-um 9.362 --answers report.json --out sheets

This writes the patches that were found to belong together as one tifxyz surface each: `sheet_0000/` and so on, with `how.tif`, which marks every cell as traced or filled and says why it was filled, and `patch.tif`, which says which patch it came from. `joins.csv` lists every join, used or refused, with the reason. `--touching` also joins patches whose edges touch, without asking the fibres; `--likely` also uses the answers `likely`. Both are off unless asked for. The surfaces go into villa's object store like any other piece (checked with villa at 30 December 2026).

Joining patches into one sheet isn't new: [fold-join](https://github.com/Wezylnia/fold-join) did it before, from winding numbers. On the one set of patches where both were run, it made larger sheets, and when it kept good winding numbers also more correct ones. If you have good winding numbers, use fold-join. This command needs none, and marks what it filled.

- The filling is the smoothest surface over the gap. It doesn't look at the scan. On 100 cuts made by us in released PHerc0172 wraps, with the partner given, it lay 6.6 um off the hidden mesh in the middle, and 96% within 50 um; at gaps of 1.5 mm 90%. A straight line over the same gaps gave 7.0 um and 93%.
- This tests the shape of the filling, not the choice of the partner: a wrong answer gives a wrong surface.
- A patch that changes sheet inside itself stays wrong. Nothing here finds that.
- The gain in area is small so far, because few pairs get a fibre answer.
- 138 of these surfaces were read correctly by villa's own tifxyz reader, which VC3D uses. The VC3D window itself was not opened. Not tried on Windows or a Mac.

### Reproduce

The new tears (each file takes 10 to 40 minutes):

    fiberjoin benchmark examples/tears/PHerc0139.json --places examples/tears/PHerc0139-tears.json

Hidden-gap tables (3 to 10 minutes per line on 4 cores):

    fiberjoin benchmark examples/PHerc0139.json --gap 2 --trials 70 --seed 9000 --small
    fiberjoin benchmark examples/PHerc1667.json --gap 2 --trials 160 --seed 9000 --small

Use `--gap 5` for the 5 mm rows and PHerc0172 with 70 trials. The `fit_` files in `results/` used `--seed 0 --trials 60`. The raw trials are there too, with the tears (`real_tears.json`), the first comparison (`comparison/`) and the results of version 0.1.0. Tests: `pip install .[test] && pytest`.
