"""Quantization with exact float32 repair at threshold crossings.

Main idea: quantize a map, identify changed decisions at registered thresholds,
and save original values only at those positions. Use raw storage if the
uncompressed payload would grow. This module is not an anomaly detector.
"""
from pathlib import Path
import numpy as np


def validate_scores(scores):
    scores = np.asarray(scores)
    if scores.dtype != np.float32 or scores.ndim != 2 or scores.size == 0:
        raise ValueError("scores must be a nonempty 2D float32 array")
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("scores must be finite and in [0, 1]")
    return np.ascontiguousarray(scores)


def validate_thresholds(thresholds):
    values = np.asarray(thresholds, dtype=np.float32)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("thresholds must be a nonempty finite 1D sequence")
    if values.min() < 0 or values.max() > 1:
        raise ValueError("thresholds must be in [0, 1]")
    return np.unique(values)


def quantize_scores(scores, bits):
    """Round half to even in float64; reconstruct in float32."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    q = np.rint(scores.astype(np.float64) * ((1 << bits) - 1)).astype(np.uint8)
    restored = (q.astype(np.float64) / ((1 << bits) - 1)).astype(np.float32)
    return q, restored


def pack_codes(q, bits):
    flat = q.ravel()
    if bits == 8:
        return flat.copy()
    if flat.size % 2:
        flat = np.pad(flat, (0, 1))
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)


def unpack_codes(payload, bits, count):
    if bits == 8:
        return payload.copy()
    q = np.empty(payload.size * 2, dtype=np.uint8)
    q[0::2] = payload & 15
    q[1::2] = payload >> 4
    return q[:count]


def encode_map(scores, path, thresholds=(0.37,), bits=4, guard=True):
    """Write a self-describing NPZ. Return payload accounting (not ZIP size)."""
    scores = validate_scores(scores)
    thresholds = validate_thresholds(thresholds)
    q, approx = quantize_scores(scores, bits)
    mismatch = np.zeros(scores.shape, dtype=bool)
    if guard:
        for threshold in thresholds:
            mismatch |= (scores >= threshold) != (approx >= threshold)
    index_dtype = np.uint16 if scores.size <= 65536 else np.uint32
    indices = np.flatnonzero(mismatch).astype(index_dtype)
    values = scores.ravel()[indices].copy()
    payload = pack_codes(q, bits)
    candidate_bytes = payload.nbytes + indices.nbytes + values.nbytes
    raw_mode = guard and candidate_bytes >= scores.nbytes
    mode = "raw" if raw_mode else "quantized"
    if raw_mode:
        payload = scores.ravel().copy()
        indices = np.empty(0, dtype=index_dtype)
        values = np.empty(0, dtype=np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, version=np.array(1, np.uint8),
                            mode=np.array(mode), bits=np.array(bits, np.uint8),
                            shape=np.array(scores.shape, np.uint32),
                            thresholds=thresholds, payload=payload,
                            indices=indices, values=values)
    return {"mode": mode, "candidate_repairs": int(mismatch.sum()),
            "stored_repairs": int(indices.size),
            "payload_bytes": int(payload.nbytes + indices.nbytes + values.nbytes),
            "file_bytes": path.stat().st_size}


def decode_map(path):
    """Read archives produced by encode_map; object arrays are never allowed."""
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["version"]) != 1:
            raise ValueError("unsupported codec version")
        mode = str(archive["mode"])
        bits = int(archive["bits"])
        if bits not in (4, 8):
            raise ValueError("invalid bits")
        shape = archive["shape"]
        if shape.shape != (2,) or shape.dtype != np.uint32 or np.any(shape == 0):
            raise ValueError("invalid shape")
        shape = tuple(int(x) for x in shape)
        count = shape[0] * shape[1]
        if count > 100_000_000:
            raise ValueError("map exceeds decoder limit")
        payload = archive["payload"]
        indices, values = archive["indices"], archive["values"]
        thresholds = validate_thresholds(archive["thresholds"])
        if indices.ndim != 1 or values.ndim != 1 or indices.size != values.size:
            raise ValueError("invalid repair arrays")
        if indices.dtype not in (np.dtype("uint16"), np.dtype("uint32")):
            raise ValueError("invalid index dtype")
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("invalid repair values")
        if indices.size and (int(indices.max()) >= count or len(np.unique(indices)) != indices.size):
            raise ValueError("invalid repair indices")
        if mode == "raw":
            if payload.dtype != np.float32 or payload.size != count or indices.size:
                raise ValueError("invalid raw payload")
            restored = payload.reshape(shape).copy()
        elif mode == "quantized":
            expected = count if bits == 8 else (count + 1) // 2
            if payload.dtype != np.uint8 or payload.ndim != 1 or payload.size != expected:
                raise ValueError("invalid quantized payload")
            q = unpack_codes(payload, bits, count)
            restored = (q.astype(np.float64) / ((1 << bits) - 1)).astype(np.float32)
            restored[indices] = values
            restored = restored.reshape(shape)
        else:
            raise ValueError("invalid storage mode")
    return validate_scores(restored), thresholds
