"""Margin check that separates the running header and footer from the body (development only).

Reads the page PNGs written by `swift dev/pdfinfo.swift file.pdf --png DIR` (2 pixels per point).
The header and footer sit inside the margin on purpose (as in Word's defaults); the body text and the
floats must stay at least MIN_CM from every page edge.

Usage: python dev/margins.py DIR
"""
import glob
import os
import sys

import matplotlib.image as mpimg
import numpy as np

MIN_CM = 2.54
BAND_CM = 2.30          # rows closer to the top or bottom edge than this belong to the header or footer
PX_PER_CM = 2 * 72 / 2.54

directory = sys.argv[1]
ok = True
for path in sorted(glob.glob(os.path.join(directory, "page*.png"))):
    img = mpimg.imread(path)[..., :3]
    ink = (img < 250 / 255).any(axis=2)
    h, w = ink.shape
    band = int(BAND_CM * PX_PER_CM)
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink[band:h - band].any(axis=0))[0]
    body_rows = rows[(rows >= band) & (rows < h - band)]
    top_hdr = rows[rows < band]
    bot_ftr = rows[rows >= h - band]
    left = cols.min() / PX_PER_CM
    right = (w - 1 - cols.max()) / PX_PER_CM
    top = body_rows.min() / PX_PER_CM
    bottom = (h - 1 - body_rows.max()) / PX_PER_CM
    page_ok = min(left, right, top, bottom) >= MIN_CM
    ok &= page_ok
    print(f"{os.path.basename(path)}: body ink from the edges  left {left:.2f}  right {right:.2f}  top {top:.2f}  bottom {bottom:.2f} cm "
          f"-> {'OK' if page_ok else 'TOO CLOSE'} (need >= {MIN_CM})")
    print(f"    header ink rows {top_hdr.min() / PX_PER_CM:.2f}-{top_hdr.max() / PX_PER_CM:.2f} cm from the top; "
          f"footer ink rows {(h - 1 - bot_ftr.max()) / PX_PER_CM:.2f}-{(h - 1 - bot_ftr.min()) / PX_PER_CM:.2f} cm from the bottom")
sys.exit(0 if ok else 1)
