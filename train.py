"""First stage: train the PULSE network on mmRadPose.

    python train.py --config configs/pulse_1f_mmradpose.yaml --out runs/pulse_1f_seed0 [--set train.seed=1 ...]

Running the same command again resumes from <out>/last.pt. The person in ``val_people`` is only used to report progress; the
weights after the last epoch are kept. The test people are not read here, see eval.py. The second stage is stabilize.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

from pulse.data import Loader
from pulse.features import shift_range, spectrum
from pulse.inference import open_split, test
from pulse.metrics import METRICS
from pulse.model import PULSE, Drop, PULSEConfig


def load_config(path, overrides=()):
    """YAML file plus ``section.key=value`` overrides."""
    with open(path, encoding="utf8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        if section != "model" and name not in cfg[section]:
            sys.exit(f"unknown option {key}")
        cfg[section][name] = yaml.safe_load(value)
    return cfg


def learning_rate(step, maximum, total, warm_up=0.1):
    """One-cycle schedule: cosine from maximum/25 up during the first tenth, then cosine down to almost zero. It depends only on
    the step, so a resumed run needs no scheduler state."""

    def cosine(a, b, t):
        return b + (a - b) * (1 + math.cos(math.pi * t)) / 2

    up = max(1.0, warm_up * total - 1)
    if step <= up:
        return cosine(maximum / 25, maximum, step / up)
    return cosine(maximum, maximum / 25e4, min(1.0, (step - up) / (total - 1 - up)))


def distance(a, b):
    """Mean over the joints of the Euclidean distance in mm."""
    return (a - b).norm(dim=-1).mean()


def save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(cfg, out, device="cuda"):
    T = cfg["train"]
    os.makedirs(out, exist_ok=True)
    last, device = os.path.join(out, "last.pt"), torch.device(device)
    random.seed(T["seed"]), np.random.seed(T["seed"]), torch.manual_seed(T["seed"])
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    pairs = T["velocity"] > 0  # also load frame t-1
    data, val = open_split(cfg["data"]["root"], "train", cfg, pairs=pairs), open_split(cfg["data"]["root"], "val", cfg)
    loader = Loader(data, T["batch_size"], shuffle=True, seed=T["seed"], workers=T["workers"])
    model = PULSE(PULSEConfig(**cfg["model"])).to(device)
    model.set_pose_stats(*data.pose_stats())
    for m in model.modules():
        if isinstance(m, Drop):
            m.pair = pairs
    step_model = torch.compile(model) if T["compile"] else model  # the same weights
    adamw = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"], fused=device.type == "cuda")
    total, first, history = T["epochs"] * len(loader), 1, []

    if os.path.exists(last):
        s = torch.load(last, map_location=device, weights_only=True)
        ignore = {"workers", "compile"}
        if s["cfg"]["model"] != cfg["model"] or any(s["cfg"]["train"][k] != v for k, v in T.items() if k not in ignore):
            sys.exit(f"{last} was trained with other settings; use another --out")
        if s["epoch"] == T["epochs"]:
            print(f"{last}: already finished")
            return last
        model.load_state_dict(s["model"]), adamw.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(s["cuda_rng"].cpu())
        first, history = s["epoch"] + 1, s["history"]

    parameters = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{out}: {parameters:.1f} M parameters, K = {model.cfg.k_frames}, {len(data)} training and {len(val)} validation frames")
    for epoch in range(first, T["epochs"] + 1):
        model.train()
        loader.epoch, t0, summed = epoch, time.time(), torch.zeros((), device=device)
        for i, (radar, pose, _) in enumerate(loader):
            for group in adamw.param_groups:
                group["lr"] = learning_rate((epoch - 1) * len(loader) + i, T["lr"], total)
            x, pose = spectrum(radar.to(device, non_blocking=True)), pose.to(device, non_blocking=True)
            if T["range_shift"]:
                x = shift_range(x, torch.randint(-T["range_shift"], T["range_shift"] + 1, (len(x),), device=device))
            if pairs:  # frames t, then frames t-1
                x, pose = torch.cat([x[:, 1:], x[:, :-1]]), torch.cat([pose[:, 0], pose[:, 1]])
            with torch.autocast(device.type, torch.bfloat16):
                pred = step_model(x)
            loss = position = distance(pred, pose)
            if pairs:
                (now, before), (true_now, true_before) = pred.chunk(2), pose.chunk(2)
                loss = position + T["velocity"] * distance(now - before, true_now - true_before)
            adamw.zero_grad(set_to_none=True)
            loss.backward()
            if T["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
            adamw.step()
            summed += position.detach()
            if (i + 1) % 500 == 0:
                mean = summed.item() / (i + 1)
                if not math.isfinite(mean):
                    sys.exit("the loss is not finite")
                print(f"  epoch {epoch} step {i + 1}/{len(loader)}: training error {mean:.1f} mm", flush=True)
        m, _, _ = test(model, val, device)
        row = {"epoch": epoch, "train_MPJPE": summed.item() / len(loader), **{k: m[k] for k in METRICS}}
        history.append(row)
        rng = {"rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}
        state = {"model": model.state_dict(), "model_cfg": model.cfg.to_dict(), "cfg": cfg, "epoch": epoch, "history": history}
        save({**state, "optimizer": adamw.state_dict(), **rng}, last)
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        scores = " ".join(f"{k} {m[k]:.2f}" for k in METRICS)
        print(
            f"epoch {epoch}/{T['epochs']}: training error {row['train_MPJPE']:.1f} mm | validation {scores} | {time.time() - t0:.0f} s",
            flush=True,
        )
    return last


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    train(load_config(a.config, a.set), a.out, a.device)
