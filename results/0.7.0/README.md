# The test of 0.7.0

Written before any of its places were made. The one test of this version; `score.txt` is what `score203.py` printed when every place was done.

**Question:** is it better than 0.6.0, that is, about as many right links and clearly fewer wrong ones? It does not ask whether a join is safe where sheets touch.

**Places**, in PHerc1667, PHerc0139, PHerc0009B and PHerc0172, at least 8 mm from the places of the development sets and of the tests before, as far as those are on file:

- T (seed 203, `touchk.py`): a neighbouring wrap touches the traced one at the cut (30 um or less) and lies 47 to 400 um from it in the median.
- O (seed 105, `prodk.py`): ordinary cuts, straight or with the shape of a real OneSheet cut.

At each place both versions ran through `rejoin()` on the right pieces, on wrong pieces with all wraps listed, and on wrong pieces with the true wraps missing. In a wrong cut the trace changes to the neighbouring wrap at a random point inside the gap. `join` and `likely` count together, and wrong ones only where the wraps are 47 um or more apart.

**Rule.** T1: 0.6.0 makes at least 6 wrong links in T, else the test cannot tell. T2: the new version at most half of them. T3: at most 1 with all wraps listed. T4: at most 5% with the true wraps missing. O1: in O at most 1 wrong link, or at most those of 0.6.0. S: in no scroll more than one wrong link above 0.6.0. R1: at least 90% of the right links of 0.6.0, R2: at least 80% in T and in O.

All met. The test before this one (`failed_before/`) allowed 3% where this one allows 5%, and failed with 4.3%. This version came to 1.2%.

The limits of 45 and 35 um were picked on 301 used places: right 120 against 118, wrong 6 against 22. The scripts are those that ran; their paths are those of the machine they ran on. "Right" is the official trace.
