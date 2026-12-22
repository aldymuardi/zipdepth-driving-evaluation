"""Metrics for the driving-video evaluation.

The formulas, constants and random seed were fixed before any test result was seen.
This file is the English version of the original; names changed, calculations did not.

Aldy Muardi, 2026. Written with AI assistance.
The KITTI alignment, crop, mask and depth limits follow the evaluation code of ZipDepth (Marigold protocol).
"""
import csv

import cv2
import numpy as np

SOURCE_WH = (1920, 1080)  # label coordinates are pixels of the 1080p clips
MIN_DEPTH, MAX_DEPTH, MIN_DISPARITY = 1e-3, 80.0, 1e-3
SEED, RESAMPLES = 20261222, 10_000


# ---------- 1. Ordinal accuracy on the labelled clips ----------

def read_points(depth, xs, ys, method="bilinear"):
    """Read depth at source-pixel positions. `depth` is one map at the model's own resolution."""
    h, w = depth.shape
    x = (np.asarray(xs, np.float32) + 0.5) * w / SOURCE_WH[0] - 0.5
    y = (np.asarray(ys, np.float32) + 0.5) * h / SOURCE_WH[1] - 0.5
    d = depth.astype(np.float32)
    if method == "median3":  # sensitivity check only
        d = cv2.medianBlur(d, 3)
    return cv2.remap(d, x.reshape(-1, 1), y.reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def load_labels(path):
    """Return the pairs that have a final label (at least two of three rounds agree on A or B)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["final_label"] in ("a", "b")]


def score_pairs(labels, depth_of, method="bilinear"):
    """Score each pair. `depth_of(clip, frame)` returns a depth map. Large value = near. A tie is wrong."""
    rows = []
    for r in labels:
        d = depth_of(r["clip"], int(r["frame"]))
        a, b = read_points(d, [float(r["ax"]), float(r["bx"])], [float(r["ay"]), float(r["by"])], method)
        answer = "a" if a > b else "b" if b > a else "tie"
        rows.append({"id": r["id"], "clip": r["clip"], "frame": int(r["frame"]), "pair_type": r["pair_type"], "votes": r["votes"],
                     "label": r["final_label"], "value_a": float(a), "value_b": float(b), "model": answer,
                     "correct": int(answer == r["final_label"])})
    return rows


def bootstrap_by_frame(values):
    """95% interval of the mean. Whole frames are resampled within each clip, because pairs in one frame are related.

    `values` is a list of (clip, frame, value).
    """
    clips = {}
    for clip, frame, v in values:
        clips.setdefault(clip, {}).setdefault(frame, []).append(v)
    rng = np.random.default_rng(SEED)
    total, count = np.zeros(RESAMPLES), np.zeros(RESAMPLES)
    for clip in sorted(clips):
        s = np.array([[sum(v), len(v)] for _, v in sorted(clips[clip].items())], float)
        pick = rng.integers(0, len(s), (RESAMPLES, len(s)))
        total += s[pick, 0].sum(1)
        count += s[pick, 1].sum(1)
    return tuple(float(x) for x in np.percentile(total / count, (2.5, 97.5)))


# ---------- 2. Scale stability on the KITTI sequences ----------

def crop_kitti(a):
    """KITTI benchmark crop, 1216x352."""
    h, w = a.shape[:2]
    top, left = h - 352, (w - 1216) // 2
    return a[top:top + 352, left:left + 1216]


def eigen_mask(h, w):
    m = np.zeros((h, w), bool)
    m[int(0.3324324 * h):int(0.91351351 * h), int(0.0359477 * w):int(0.96405229 * w)] = True
    return m


def prepare(pred, gt_png):
    """Return prediction and reference depth (m) for the valid pixels of one frame."""
    gt = gt_png.astype(np.float32) / 256.0
    p = cv2.resize(pred.astype(np.float32), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    valid = (gt > MIN_DEPTH) & (gt < MAX_DEPTH)
    p, gt, valid = crop_kitti(p), crop_kitti(gt), crop_kitti(valid)
    valid = valid & eigen_mask(*gt.shape)
    return p[valid].astype(np.float64), gt[valid].astype(np.float64)


def normal_equations(p, z):
    """Sums needed to fit s * p + t = 1 / z. Pixels with p = 0 are left out of the fit, as in the ZipDepth code."""
    k = p > 0
    x, y = p[k], 1.0 / z[k]
    return np.array([(x * x).sum(), x.sum(), k.sum(), (x * y).sum(), y.sum()])


def solve(e):
    xx, x, n, xy, y = e
    det = xx * n - x * x
    return (n * xy - x * y) / det, (xx * y - x * xy) / det


def errors(p, z, s, t):
    """AbsRel and delta1 after applying one scale and shift."""
    d = np.clip(1.0 / np.clip(s * p + t, MIN_DISPARITY, None), MIN_DEPTH, MAX_DEPTH)
    return float(np.mean(np.abs(d - z) / z)), float(np.mean(np.maximum(d / z, z / d) < 1.25))


def scale_stability(frames):
    """`frames` is a list of (prediction, reference PNG). Every frame has the same weight in the averages.

    instability = AbsRel with one fit for the whole sequence - AbsRel with one fit per frame
    """
    data = [prepare(*f) for f in frames]
    sums = [normal_equations(p, z) for p, z in data]
    fits = [solve(e) for e in sums]
    s, t = solve(np.sum(sums, axis=0))
    per_frame = np.array([errors(p, z, *f) for (p, z), f in zip(data, fits)])
    sequence = np.array([errors(p, z, s, t) for p, z in data])
    scales = np.array([f[0] for f in fits])
    return {"frames": len(data), "absrel_per_frame": float(per_frame[:, 0].mean()), "delta1_per_frame": float(per_frame[:, 1].mean()),
            "absrel_sequence": float(sequence[:, 0].mean()), "delta1_sequence": float(sequence[:, 1].mean()),
            "instability": float((sequence[:, 0] - per_frame[:, 0]).mean()),
            "scale_variation": float(scales.std() / abs(scales.mean())),
            "per_frame_rows": [{"scale": float(f[0]), "shift": float(f[1]), "absrel_frame": float(a), "absrel_sequence": float(b)}
                               for f, a, b in zip(fits, per_frame[:, 0], sequence[:, 0])]}
