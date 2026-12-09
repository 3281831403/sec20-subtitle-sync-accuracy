"""Class-aware, outlier-robust subtitle drift correction with a compact table.

The sync signal has an additive structure: every film type (``c``) carries a
stable level while the query position (``v``) falls into one of eight time
buckets that share one drift curve across all types::

    y(c, v) ~ level[c] + curve[bucket(v)] + noise

The initial implementation ignored the film type and serialized only the
eight-bucket global average (``SUBS`` + 8 bytes = 12 bytes).  With several
film types their distinct levels were averaged into a flat line, so the fit
collapsed as the number of types grew while the payload stayed at 12 bytes.

This module fits the two-way additive model with alternating conditional
means (deterministic least squares for the additive design), trims gross
outliers with a MAD-based residual cutoff so injected spikes cannot drag the
levels, and serializes the per-type levels as one unsigned byte each and the
shared bucket curve as signed bytes.  The payload is
``8 + n_classes + n_buckets`` bytes (16 + n_classes for 8 buckets), so it
stays under the 120-byte limit even for a hundred film types while keeping
the differences between types intact.
"""

from __future__ import annotations

import statistics
import struct

_MAGIC = b"SUBS"
_FORMAT = 1
_BUCKETS = 8

# Curve components are small signed offsets; quantize with 255 levels so a
# stored signed byte reconstructs ``q / 255`` (resolution ~0.0039).
_CURVE_SCALE = 255.0
# Alternating-mean passes for each additive fit (converges in a few passes).
_FIT_PASSES = 16
# Robust trimming: two trim-and-refit rounds with a MAD-scaled cutoff.
_TRIM_ROUNDS = 2
_TRIM_K = 3.5          # cutoff = max(floor, K * 1.4826 * MAD(residuals))
_TRIM_FLOOR = 0.08     # absolute cutoff floor in sync-score units


def _clamp01(value):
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


def _encode_u8(value):
    return int(round(_clamp01(float(value)) * 255.0)) & 0xFF


def _encode_s8(value):
    q = int(round(float(value) * _CURVE_SCALE))
    if q < -128:
        q = -128
    elif q > 127:
        q = 127
    # bytearray stores the two's-complement byte; deserialize reads it as "b".
    return q & 0xFF


def _class_count(samples):
    max_class = -1
    for item in samples:
        class_id = int(item["c"])
        if class_id > max_class:
            max_class = class_id
    if max_class < 0:
        raise ValueError("sample class ids must be non-negative")
    return max_class + 1


def _additive_fit(samples, n_classes, keep=None):
    """Fit ``y ~= level[c] + curve[bucket(v)]`` by alternating means.

    ``keep`` is an optional bool mask selecting the samples used (robust
    trimming).  Returns gauge-re-centered ``(levels, curves)``; the prediction
    ``level[c] + curve[b]`` is invariant to the level/curve gauge freedom.
    """
    if keep is None:
        keep = [True] * len(samples)
    selected = [i for i, allowed in enumerate(keep) if allowed]
    if not selected:
        raise ValueError("no samples remain after trimming")

    total = 0.0
    class_sum = [0.0] * n_classes
    class_count = [0] * n_classes
    for i in selected:
        item = samples[i]
        y = float(item["y"])
        total += y
        class_id = int(item["c"])
        class_sum[class_id] += y
        class_count[class_id] += 1
    global_mean = total / len(selected)

    # Warm start: each type's own mean level (empty types fall back to the
    # global mean).
    level = [
        class_sum[c] / class_count[c] if class_count[c] else global_mean
        for c in range(n_classes)
    ]
    curve = [0.0] * _BUCKETS

    for _ in range(_FIT_PASSES):
        bucket_residual = [0.0] * _BUCKETS
        bucket_count = [0] * _BUCKETS
        for i in selected:
            item = samples[i]
            bucket_index = _bucket(item["v"])
            class_id = int(item["c"])
            bucket_residual[bucket_index] += float(item["y"]) - level[class_id]
            bucket_count[bucket_index] += 1
        for b in range(_BUCKETS):
            if bucket_count[b]:
                curve[b] = bucket_residual[b] / bucket_count[b]

        class_residual = [0.0] * n_classes
        class_residual_count = [0] * n_classes
        for i in selected:
            item = samples[i]
            bucket_index = _bucket(item["v"])
            class_id = int(item["c"])
            class_residual[class_id] += float(item["y"]) - curve[bucket_index]
            class_residual_count[class_id] += 1
        for c in range(n_classes):
            if class_residual_count[c]:
                level[c] = class_residual[c] / class_residual_count[c]

    # Re-center the gauge: move the mean bucket effect into the class levels
    # so curve stays centered near zero (signed byte) and level is an
    # absolute class anchor.  Their sum is unchanged.
    gauge = sum(curve) / _BUCKETS
    levels = [value + gauge for value in level]
    curves = [value - gauge for value in curve]
    return levels, curves


def _residual_cutoff(samples, levels, curves):
    residuals = [
        float(item["y"])
        - (levels[int(item["c"])] + curves[_bucket(item["v"])])
        for item in samples
    ]
    median = statistics.median(residuals)
    mad = statistics.median([abs(r - median) for r in residuals])
    scale = 1.4826 * mad if mad > 1e-12 else 0.02
    return max(_TRIM_FLOOR, _TRIM_K * scale), residuals


def fit(samples):
    """Fit the robust additive correction model.

    Returns a plain dict with float components usable directly by
    :func:`score`; :func:`serialize` quantizes them for transport.  The fit is
    fully deterministic (no randomness).  Gross outliers (e.g. injected
    spikes) are removed via MAD residual trimming and the model is refit; on
    clean workloads the cutoff never binds and the ordinary additive fit is
    returned.
    """
    if not samples:
        raise ValueError("samples are required")

    n_classes = _class_count(samples)
    levels, curves = _additive_fit(samples, n_classes)

    keep = [True] * len(samples)
    for _ in range(_TRIM_ROUNDS):
        cutoff, residuals = _residual_cutoff(samples, levels, curves)
        new_keep = [abs(r) <= cutoff for r in residuals]
        kept = sum(new_keep)
        # Defensive guard: trimming must never discard a majority of records.
        if kept < max(2, int(0.5 * len(samples))):
            break
        keep = new_keep
        levels, curves = _additive_fit(samples, n_classes, keep=keep)

    return {"levels": levels, "curves": curves}


def score(model, queries):
    levels = model["levels"]
    curves = model["curves"]
    n_classes = len(levels)
    default_level = sum(levels) / n_classes if n_classes else 0.5
    n_buckets = len(curves)

    out = []
    for query in queries:
        class_id = int(query["c"])
        bucket_index = _bucket(query["v"])
        if 0 <= class_id < n_classes:
            level = levels[class_id]
        else:
            level = default_level
        if 0 <= bucket_index < n_buckets:
            curve = curves[bucket_index]
        else:
            curve = 0.0
        out.append(_clamp01(float(level) + float(curve)))
    return out


def serialize(model):
    """Encode the model as ``SUBS|fmt|n_classes:H|n_buckets:B|levels...|curves...``.

    Each class level is one unsigned byte (``round(level*255)``); each bucket
    curve is one signed byte (``round(curve*255)``).  Size is
    ``8 + n_classes + n_buckets`` bytes (16 + n_classes for 8 buckets).
    """
    levels = list(model["levels"])
    curves = list(model["curves"])
    n_classes = len(levels)
    if n_classes > 0xFFFF:
        raise ValueError("too many classes for payload format")

    payload = bytearray()
    payload += _MAGIC
    payload.append(_FORMAT)
    payload += struct.pack("<H", n_classes)
    payload.append(len(curves))
    for value in levels:
        payload.append(_encode_u8(value))
    for value in curves:
        payload.append(_encode_s8(value))
    return bytes(payload)


def deserialize(data):
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("bad payload")
    if len(data) < 8 or bytes(data[:4]) != _MAGIC:
        raise ValueError("bad payload")
    if data[4] != _FORMAT:
        raise ValueError("unsupported payload format")
    (n_classes,) = struct.unpack_from("<H", data, 5)
    n_buckets = data[7]
    expected_size = 8 + n_classes + n_buckets
    if len(data) != expected_size or n_buckets == 0:
        raise ValueError("bad payload")

    offset = 8
    levels = [data[offset + i] / 255.0 for i in range(n_classes)]
    offset += n_classes
    curves = [
        struct.unpack_from("b", data, offset + i)[0] / _CURVE_SCALE
        for i in range(n_buckets)
    ]
    return {"levels": levels, "curves": curves}
