Written before any score on the verified patches of PHercParis4 was seen (2026-12-23).
Tool: weights, limit and strip sizes of fiberjoin 0.4.0, unchanged.
Places: All source patches in s1_src.json. In each, cuts across the rows and across the columns, at random, up to 6 per
patch, where the strips on both sides have surface. Gap 0.4 mm (as a cut trace) and 1.5 mm. Sizes 6x2, 4x1.5, 3x1.5, 3x1, 2x1, 2x0.6 as `pieces` uses.
join: at one size both directions say match on the source patch (or a patch within 47 um of it), and no confident test points elsewhere.
wrong: a join-strength answer for another sheet. Counted (a) with the true sheet in the list, (b) with it and everything within 47 um of it hidden.
Report: share joined, wrong with truth present, wrong with truth hidden (forward confident; and both ways).
Placement: 4.4 mm of patch on both sides of the cut, 85% filled (the scan follower needs 3.8 mm).
