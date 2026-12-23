"""MPJPE and PA-MPJPE in mm, MPJVE and AKV in mm per frame."""

from __future__ import annotations

import numpy as np

METRICS = ("MPJPE", "PA-MPJPE", "MPJVE", "AKV")


def mpjpe(pred, true):
    """Mean distance over the joints, per frame."""
    return np.linalg.norm(pred - true, axis=-1).mean(-1)


def pa_mpjpe(pred, true):
    """MPJPE per frame after the best rotation and translation of the prediction (no scaling)."""
    pred = pred - pred.mean(1, keepdims=True)
    true = true - true.mean(1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("nji,njk->nik", pred, true))
    sign = np.ones(u.shape[:2])
    sign[:, -1] = np.sign(np.linalg.det(u @ vt))  # a rotation, never a reflection
    return mpjpe(pred @ ((u * sign[:, None]) @ vt), true)


def evaluate(pred, true, recording, frame):
    """pred, true [N, joints, 3] in mm. ``recording`` and ``frame`` [N] put the frames in order; velocities are only taken
    between consecutive frames of the same recording.

    AKV is the mean speed of the predicted joints; ``GT-AKV`` is the same for the true motion.
    """
    order = np.lexsort((frame, recording))
    pred, true = np.asarray(pred, np.float64)[order], np.asarray(true, np.float64)[order]
    recording, frame = np.asarray(recording)[order], np.asarray(frame)[order]
    consecutive = (recording[1:] == recording[:-1]) & (frame[1:] - frame[:-1] == 1)
    v_pred, v_true = (pred[1:] - pred[:-1])[consecutive], (true[1:] - true[:-1])[consecutive]
    return {
        "MPJPE": float(mpjpe(pred, true).mean()),
        "PA-MPJPE": float(pa_mpjpe(pred, true).mean()),
        "MPJVE": float(np.linalg.norm(v_pred - v_true, axis=-1).mean()),
        "AKV": float(np.linalg.norm(v_pred, axis=-1).mean()),
        "GT-AKV": float(np.linalg.norm(v_true, axis=-1).mean()),
        "frames": len(pred),
    }
