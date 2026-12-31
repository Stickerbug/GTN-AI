"""Decode bounded groups in parallel, joining sparse columns in first-seen order."""
from __future__ import annotations

import gzip
import os
from array import array
from itertools import islice

import numpy as np


def chunks(paths, size):
    for source, path in enumerate(paths):
        with gzip.open(path, "rb") as stream:
            while lines := list(islice(stream, size)):
                yield source, lines


def packed(encode, paths, size):
    workers = int(os.environ.get("PHELREN_PACK_WORKERS", "1"))
    if not 1 <= workers <= 32:
        raise ValueError("PHELREN_PACK_WORKERS must be between 1 and 32")
    jobs = chunks(paths, size)
    if workers == 1:
        yield from map(encode, jobs)
    else:
        from multiprocessing import get_context

        # Preserve file order even when a matched pair straddles a chunk.
        with get_context("spawn").Pool(workers) as pool:
            yield from pool.imap(encode, jobs)


class Columns:
    def __init__(self):
        self.vocab = {}
        self.rows, self.cols = array("i"), array("i")
        self.values = array("f")

    def append(self, offset, keys, rows, cols, values):
        # Local ids minimize IPC. First-seen order must not depend on the
        # number of workers, or a new column could change the trained model.
        remap = np.array([self.vocab.setdefault(k, len(self.vocab)) for k in keys], np.int32)
        self.rows.frombytes((np.frombuffer(rows, np.int32) + offset).tobytes())
        self.cols.frombytes(remap[np.frombuffer(cols, np.int32)].tobytes())
        self.values.extend(values)
