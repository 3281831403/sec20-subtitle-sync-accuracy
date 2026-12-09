"""Subtitle drift compensation trading sync-score accuracy against payload size (initial implementation)."""

from __future__ import annotations

import struct

_MAGIC = b"SUBS"
_BUCKETS = 8


def _clamp(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _bucket(value):
    index = int(float(value) * _BUCKETS)
    if index < 0:
        return 0
    if index >= _BUCKETS:
        return _BUCKETS - 1
    return index


def _byte(value):
    return int(round(_clamp(value) * 255.0))


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    totals = [0.0] * _BUCKETS
    counts = [0] * _BUCKETS
    grand_total = 0.0
    for item in samples:
        bucket = _bucket(item["v"])
        value = float(item["y"])
        totals[bucket] += value
        counts[bucket] += 1
        grand_total += value
    average = grand_total / len(samples)
    table = []
    for bucket in range(_BUCKETS):
        if counts[bucket]:
            table.append(_byte(totals[bucket] / counts[bucket]))
        else:
            table.append(_byte(average))
    return {"table": table}


def score(model, queries):
    table = model["table"]
    out = []
    for query in queries:
        out.append(table[_bucket(query["v"])] / 255.0)
    return out


def serialize(model):
    return _MAGIC + bytes(model["table"])


def deserialize(data):
    if len(data) != 4 + _BUCKETS or data[:4] != _MAGIC:
        raise ValueError("bad payload")
    return {"table": list(data[4:])}
