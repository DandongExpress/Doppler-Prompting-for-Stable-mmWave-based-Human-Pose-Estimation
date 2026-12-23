"""Test one checkpoint:

    python eval.py --ckpt checkpoints/<name>.pt [--root data/mmradpose_prepared] [--split test] [--save poses.npz]

There is no post-processing outside the model. Models with the stabiliser use their own previous output; the others are strictly
frame-wise.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from pulse.inference import load_checkpoint, open_split, test

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data/mmradpose_prepared", help="output of tools/preprocess_mmradpose.py")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--save", help="write the predicted poses (mm, relative to the pelvis) to this .npz file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    model, ckpt = load_checkpoint(a.ckpt, a.device)
    data = open_split(a.root, a.split, ckpt["cfg"])
    m, pose, rows = test(model, data, a.device)
    kind = "with stabiliser" if model.stab is not None else "frame-wise"
    print(f"{a.split}: {m['frames']} frames, K = {model.cfg.k_frames}, {kind}")
    print("  ".join(f"{k} {v:.2f}" for k, v in m.items() if k != "frames"))
    if a.save:
        names = np.array(data.recordings)[data.recording[rows]]
        np.savez_compressed(a.save, pred_mm=pose.astype(np.float32), recording=names, frame=data.frame[rows])
