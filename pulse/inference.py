"""Checkpoints and predictions, shared by training, stabiliser training and testing."""

from __future__ import annotations

import numpy as np
import torch

from .data import Loader, RadarPoseData
from .features import spectrum
from .metrics import evaluate
from .model import PULSE, PULSEConfig


def load_checkpoint(path, device="cpu"):
    """-> model in evaluation mode, checkpoint dictionary."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = PULSE(PULSEConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def frame_outputs(model, loader, device, change=None):
    """Frame-wise poses, inputs of the stabiliser (None without one) and frame rows, for all batches of the loader.

    ``change(radar, rows)``: optional replacement of ``spectrum(radar)``.
    """
    model.eval()
    device, poses, hiddens, rows = torch.device(device), [], [], []
    for radar, _, row in loader:
        radar = radar.to(device, non_blocking=True)
        x = change(radar, row) if change else spectrum(radar)
        with torch.autocast(device.type, torch.bfloat16):
            pose, hidden = model.frame(x)
        poses.append(pose.float().cpu())
        rows.append(row)
        if hidden is not None:
            hiddens.append(hidden.half().cpu())
    return torch.cat(poses), torch.cat(hiddens) if hiddens else None, torch.cat(rows).numpy()


def to_recordings(values, recording, frame, device):
    """List of [N, ...] -> list of [T, recordings, ...] in time order, padded at the end. Also returns (time, column) of every row."""
    column = torch.from_numpy(np.unique(recording, return_inverse=True)[1]).to(device)
    time = torch.from_numpy(np.asarray(frame)).long().to(device)
    out = []
    for v in values:
        o = torch.zeros(int(time.max()) + 1, int(column.max()) + 1, *v.shape[1:], dtype=v.dtype, device=device)
        o[time, column] = v.to(device)
        out.append(o)
    return out, (time, column)


@torch.no_grad()
def stabilise(stabilizer, pose, hidden, recording, frame, device):
    """Run the stabiliser over every recording from its first frame; the same as calling the model frame by frame."""
    (p, h), (time, column) = to_recordings([pose, hidden], recording, frame, device)
    return stabilizer(p, h.float())[time, column].cpu().numpy()


def predict(model, data, device, batch_size=64, workers=2):
    """-> poses [N, J, 3] in mm, frame rows [N]."""
    pose, hidden, rows = frame_outputs(model, Loader(data, batch_size, workers=workers), device)
    if hidden is None:
        return pose.numpy(), rows
    return stabilise(model.stab, pose, hidden, data.recording[rows], data.frame[rows], device), rows


def test(model, data, device, batch_size=64):
    """-> metrics (see pulse/metrics.py), poses, frame rows."""
    pose, rows = predict(model, data, device, batch_size)
    return evaluate(pose, data.pose[rows], data.recording[rows], data.frame[rows]), pose, rows


def open_split(root, split, cfg, **options):
    """RadarPoseData with the people and the window length of a checkpoint or configuration."""
    people = {k: cfg["data"][k] for k in ("val_people", "test_people")}
    return RadarPoseData(root, split, cfg["model"].get("k_frames", 1), **people, **options)
