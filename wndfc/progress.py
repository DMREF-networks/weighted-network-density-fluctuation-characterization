"""Progress bar for the long loops, drawn on the error stream.

Off unless ``enabled`` is set (the command line sets it on a terminal), so library
calls stay silent.  A bar only reports: it changes no chunking, order or result.
"""
from __future__ import annotations

import sys
import time

enabled = False
_WIDTH = 30


def track(items, total=None, label="", size=None):
    """Yield from ``items``; when ``enabled``, redraw ``label: [###...]  42%  3s  eta 4s``
    as they complete and erase it at the end.  ``total`` defaults to ``len(items)``;
    ``size(item)`` is the share of ``total`` one item accounts for (default 1)."""
    if not enabled:
        yield from items
        return
    total = len(items) if total is None else total
    t0 = time.time()
    done, last, width = 0, None, 0
    try:
        for item in items:
            now = time.time()
            if last is None or now - last >= 0.1:
                last = now
                frac = min(1.0, done / total) if total > 0 else 0.0
                eta = f"{(now - t0) * (1.0 - frac) / frac:.0f}s" if frac > 0 else "--"
                n = int(frac * _WIDTH)
                line = (f"  {label}: [{'#' * n}{'.' * (_WIDTH - n)}] {100 * frac:3.0f}%  "
                        f"{now - t0:.0f}s  eta {eta}")
                sys.stderr.write("\r" + line.ljust(width))
                sys.stderr.flush()
                width = len(line)
            yield item
            done += size(item) if size else 1
    finally:
        if width:
            sys.stderr.write("\r" + " " * width + "\r")
            sys.stderr.flush()
