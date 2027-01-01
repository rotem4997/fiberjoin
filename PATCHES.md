# `fiberjoin patches`: a folder of separate patches in

**Experimental. It missed the mark set for it:** on natural gaps between separate patches it linked 16 of 110 right pairs (7 of them firmly) and none of 400 wrong ones, of which 140 could be compared. The mark was 33. Most answers are "can't tell". The numbers are in the [README](RESULTS.md#experimental-separate-patches).

`fiberjoin pieces` needs one trace that was cut into pieces. `fiberjoin patches` takes separate patches as they are: each with its own grid, turned, mirrored or with another step.

    fiberjoin patches FOLDER --ct SCAN.zarr/0 --voxel-um 9.362 --out answers

- `FOLDER` holds tifxyz patches (folders with `x.tif`, `y.tif`, `z.tif`), as VC3D writes them. Put in every patch you have near the gaps, not only the two you ask about: an answer needs at least three other sheets it could have chosen.
- `--ct` is the scan the patches lie in, zarr v2, level 0. An address on the open data server works; only the parts that are needed are downloaded.
- `--pair A B`, `--pairs FILE` and `--heights FROM TO` limit the run. `--list` only lists the facing pairs.

What comes out:

- `pairs.csv`: one line per facing pair with `same sheet`, `other sheet` or `can't tell`, the reason in words, the place, the width of the gap and the time it took;
- `pictures/`: the strips on both sides for every tested pair;
- `same-sheet.json`: points for VC3D and the spiral fitter, for the pairs that came out as `same sheet`;
- `report.json`: every test.

How it works: it finds rims that face each other, lays both patches on one upright grid, and then does what `pieces` does. Differences from `pieces`, the same for every pair: the sheet is followed on a grid of 48 um, and a strip has to lie on the patch by 99%, or by 90% where it fits nowhere at 99%.

## Limits

- "Can't tell" is the usual answer: more than nine in ten pairs that do lie on one sheet get it. In the report some of those are `likely`; with them about 85 in 100 stay open.
- The facing edges must run beside each other for at least 2 mm to be compared at all. A link is rare below about 6 mm: in the test 8 of 91 right pairs up to 6 mm were linked, and 8 of 19 above.
- `likely` in the report means that both directions only point to one sheet when they are averaged. It is shown as "can't tell", with that reason.
- It joins patches that are already traced. It opens no new papyrus.
- Rims that touch need no fibres: joining every pair up to 0.2 mm apart gives most of the gain, and other tools do that. This command is for the gaps.
- Practised and tested on one scroll, PHerc0139, scan of 9.362 um.
- Two patches that lie on each other, uneven grids and rims that do not fit one flat grid are refused with a reason.
- A pair takes about 20 to 40 seconds on one core, a worker about 1.5 GB of memory. With less than 8 GB use `--workers 2`. With `--cache` the parts of the scan that were read stay on disk: 12 GB after about 300 pairs.
