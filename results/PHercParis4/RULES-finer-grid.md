Frozen 2026-12-23 before any answer on the patches below was computed.
Rule for PHercParis4: follow the scan on a grid of 5 scan voxels (48 um) instead of 20 (192 um). decide() with led_both_ways and off_the_trace of the
parallel thread, thresholds unchanged. Its wraps_overlap guard is replaced: a listed patch that lies on the trace (47 um) on one side of the cut
and off it (47 to 400 um) on the other means unsure. In a list of overlapping patches the original guard fires at right cuts as well.
A join counts only if it holds in all six moves. Weights and the 0.8 limit are those of 0.4.0.
Chosen on: 60 right and 60 wrong cuts of s1 (used).
Fresh: 45 verified patches drawn from s2_src.json (z below 12000 or above 13800 in 9.6 um voxels; the first test used 12300 to 13500), none in the list of the first test.
Per patch up to 2 right cuts and 2 wrong ones (the trace runs on along another verified patch 25 to 350 um away), gaps 0.4 and 1.5 mm.
Counts: right cuts joined and stable, against 0.5.0 (grid 20, its own rule). Wrong cuts joined and stable, true sheet listed and hidden. Under 47 um apart is reported apart.
Pass: no wrong stable join at 47 um or more, and more right stable joins than 0.5.0. Any wrong one is looked at.
