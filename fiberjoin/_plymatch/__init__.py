"""plymatch by Carl Lange, https://github.com/CarlQLange/vesuvius-plymatch at 8c2031e, MIT licence (see LICENSE here).

The reader of fibres and its two networks, copied so that `match --reader plymatch` can use them. network.py, weights.json and the two trained-on-*.pt
files are unchanged. strips.py and match.py have one more option, `at_um`, which reads a candidate at a fixed distance from its mesh; without it they
work as his. match.py is without the function `match` and the import that only it used; ours is in fiberjoin/reader.py. redraw.py is
without its two programs and the table of three scrolls: `drawn` is told how many layers to draw, and whether to disturb the surface, as his check did.
"""
