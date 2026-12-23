"""Second stage, NOT part of the paper: train the temporal stabiliser on top of the frozen PULSE network.

    python stabilize.py --ckpt runs/pulse_1f_seed0/last.pt --out runs/pulse_1f_seed0

Loss = position error + velocity error + w * predicted speed. Two models are written:

    <out>/stab.pt       w = 0: best accuracy, AKV close to the speed of the true motion
    <out>/stab_akv.pt   the smallest w whose AKV on the validation person is not above ``stabilizer.target_akv`` of the
                        configuration, the AKV of the paper. AKV is the speed of the prediction; pushing it below the true
                        speed costs position accuracy.

Only the training people are used for training, only the validation person for choosing w. The network fits its training people
much better than new people, so a stabiliser trained on their plain recordings would trust the poses too much. It is therefore
trained on changed copies: every recording gets its own constant viewing angle, range shift and channel errors.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from pulse.data import Loader
from pulse.features import recording_changes, shift_range, spectrum
from pulse.inference import frame_outputs, load_checkpoint, open_split, stabilise, to_recordings
from pulse.metrics import METRICS, evaluate
from pulse.model import PULSE, PULSEConfig, Stabilizer

STEPS, RECORDINGS, LENGTH, LR = 600, 48, 192, 4e-3


def changed_recordings(model, data, device, amount, seed):
    """Frame-wise poses and hidden features of the training recordings, each with a constant change of the sensor."""
    factors, shifts = recording_changes(len(data.recordings), amount, seed)
    factors, shifts = factors.to(device), shifts.to(device)

    def change(radar, rows):
        r = torch.from_numpy(data.recording[rows.numpy()]).long().to(device)
        z = torch.view_as_complex(radar.float()) * factors[r][:, None, :, None, None]
        return shift_range(spectrum(torch.view_as_real(z)), shifts[r])

    pose, hidden, rows = frame_outputs(model, Loader(data, 64), device, change)
    values = [pose, hidden, torch.from_numpy(data.pose[rows]), torch.ones(len(rows), dtype=torch.bool)]
    return to_recordings(values, data.recording[rows], data.frame[rows], device)[0]


def fit(stabilizer, pose, hidden, true, real, velocity, weight, seed):
    """Train on random windows of whole recordings; ``real`` [T, recordings] marks the frames that are not padding."""
    rng, frames = np.random.default_rng(seed), real.sum(0).cpu().numpy()
    adamw = torch.optim.AdamW(stabilizer.parameters(), LR / 2, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(adamw, LR, STEPS)
    stabilizer.train()
    for i in range(1, STEPS + 1):
        w = weight * min(1.0, 2 * i / STEPS)  # grows during the first half
        rec = rng.choice(len(frames), min(RECORDINGS, len(frames)), False)
        start = np.array([rng.integers(0, max(1, n - LENGTH)) for n in frames[rec]])
        t = torch.from_numpy(start[None] + np.arange(LENGTH)[:, None]).to(pose.device).clamp(max=len(pose) - 1)
        rec = torch.from_numpy(rec).to(pose.device)[None].expand(LENGTH, -1)
        y, g, ok = stabilizer(pose[t, rec], hidden[t, rec].float()), true[t, rec], real[t, rec]
        vy, vg, both = y[1:] - y[:-1], g[1:] - g[:-1], ok[1:] & ok[:-1]
        loss = (y - g).norm(dim=-1)[ok].mean() + velocity * (vy - vg).norm(dim=-1)[both].mean() + w * vy.norm(dim=-1)[both].mean()
        adamw.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(stabilizer.parameters(), 5.0)
        adamw.step()
        schedule.step()
    return stabilizer.eval()


def search_weight(akv_of, target, low=4.0, high=6.0, tolerance=0.1, trials=8):
    """Smallest tried weight with ``akv_of(weight) <= target``. AKV falls with the weight; stops within ``tolerance`` below."""
    akv = {}
    while (a := akv_of(low)) <= target and low > 0.5:
        akv[low], high, low = a, low, low / 2
    akv[low] = a
    if high not in akv:
        while (a := akv_of(high)) > target:
            akv[high], low, high = a, high, high * 1.5
        akv[high] = a
    for _ in range(trials):
        if akv[low] <= target or akv[high] >= target - tolerance:
            break
        share = (akv[low] - target + tolerance / 2) / (akv[low] - akv[high])
        w = round(low + (high - low) * min(0.9, max(0.1, share)), 3)
        if w in akv:
            break
        akv[w] = akv_of(w)
        low, high = (w, high) if akv[w] > target else (low, w)
    return min(w for w, a in akv.items() if a <= target)


def stabilize(ckpt_path, out, root=None, device="cuda"):
    """-> {"stab": path, "stab_akv": path}. Existing files are kept."""
    paths = {k: os.path.join(out, k + ".pt") for k in ("stab", "stab_akv")}
    if all(map(os.path.exists, paths.values())):
        print(f"{out}: the stabiliser is already trained")
        return paths
    base, ckpt = load_checkpoint(ckpt_path)
    cfg, seed, device = ckpt["cfg"], ckpt["cfg"]["train"]["seed"], torch.device(device)
    S, root = cfg["stabilizer"], root or cfg["data"]["root"]
    model = PULSE(PULSEConfig(**{**ckpt["model_cfg"], "stabilizer": True}))
    model.load_state_dict(base.state_dict(), strict=False)
    model.to(device).eval()

    train, val = open_split(root, "train", cfg), open_split(root, "val", cfg)
    copies = [changed_recordings(model, train, device, S["change"], 100 * seed + i) for i in range(S["copies"])]
    copies = [torch.cat(v, 1) for v in zip(*copies)]
    pose, hidden, rows = frame_outputs(model, Loader(val, 64), device)
    where = val.recording[rows], val.frame[rows]

    def report(name, prediction):
        m = evaluate(prediction, val.pose[rows], *where)
        print(f"  validation, {name:<26}" + "  ".join(f"{k} {m[k]:.2f}" for k in METRICS), flush=True)
        return m

    def second_stage(weight):
        torch.manual_seed(seed)
        model.stab = Stabilizer(model.cfg.head_hidden, model.patches, model.cfg.num_joints, model.cfg.stabilizer_width).to(device)
        fit(model.stab, *copies, S["velocity"], weight, seed)
        m = report(f"stabiliser, w = {weight:g}", stabilise(model.stab, pose, hidden, *where, device))
        states[weight] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        return m["AKV"]

    def write(weight, path):
        s = {"model": states[weight], "model_cfg": model.cfg.to_dict(), "epoch": ckpt["epoch"]}
        torch.save({**s, "cfg": {**cfg, "stabilizer": {**S, "weight": weight}}}, path)

    states = {}
    report("frame-wise", pose.numpy())
    second_stage(0)
    write(0, paths["stab"])
    best = search_weight(second_stage, S["target_akv"])
    print(f"  chosen: w = {best:g}")
    write(best, paths["stab_akv"])
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="last.pt of train.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", help="prepared data (default: the folder used in training)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stabilize(a.ckpt, a.out, a.root, a.device)
