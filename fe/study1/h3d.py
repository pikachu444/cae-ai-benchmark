"""Minimal H3D reader: the zlib blocks OpenCourant writes, in file order.

A nodal vector set is one ID block followed by three float32 blocks (X, Y, Z) of N values.
Nodes are listed by ascending ID, unlike the ANIM files.
"""

import zlib

import numpy as np


def blocks(path):
    data = path.read_bytes()
    i, found = 0, []
    while i < len(data) - 2:
        head, flags = data[i], data[i + 1]
        if head & 15 == 8 and head >> 4 <= 7 and (head * 256 + flags) % 31 == 0 and not flags & 32:
            stream = zlib.decompressobj()
            try:
                raw = stream.decompress(data[i:])
            except zlib.error:
                i += 1
                continue
            if stream.eof and len(raw) > 16:
                found.append(raw)
                i = len(data) - len(stream.unused_data)
                continue
        i += 1
    return found


def nodal_vectors(path, count, sets=3):
    """Last `sets` nodal vector fields [N,3]: final displacement, displacement TMAX, contact TMAX."""
    big = [np.frombuffer(b, "<f4") for b in blocks(path) if len(b) == 4 * count]
    first = len(big) - 4 * sets
    if first < 0:
        raise ValueError(f"expected {sets} nodal vector sets in {path.name}")
    return [np.stack(big[first + 4 * k + 1 : first + 4 * k + 4], 1).astype(float) for k in range(sets)]
