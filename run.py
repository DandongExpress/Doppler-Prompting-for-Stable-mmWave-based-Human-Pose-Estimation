"""PULSE on mmRadPose in one command.

    python run.py --data data/mmRadPose_rawdata            # prepare the data, load the released weights, test
    python run.py --data data/mmRadPose_rawdata --train    # the same, then train from scratch and test the new models

1. weights:   the released checkpoints are read from checkpoints/; a missing file is downloaded from the GitHub page
2. data:      the raw recordings are converted once into data/mmradpose_prepared (about 22 GB)
3. test:      the models are built, the weights loaded and tested on participants 1, 2 and 12, who are never used in training
4. training:  with --train, both stages (network, then stabiliser) are trained and tested in the same way. An interrupted
              training continues when the command is repeated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch

from pulse.inference import load_checkpoint, open_split, test
from pulse.metrics import METRICS
from tools.preprocess_mmradpose import is_prepared, prepare

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = {"stab_akv": "stabiliser, low AKV", "stab": "stabiliser, no AKV target", "framewise": "no stabiliser"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def released_weights(folder, model, seeds):
    """Paths of the released checkpoints. Missing files are downloaded, every file is checked."""
    with open(os.path.join(HERE, "weights.json")) as f:
        release = json.load(f)
    paths = []
    for w in release["files"]:
        if w["model"] != model or w["seed"] not in seeds:
            continue
        path = os.path.join(folder, w["name"])
        if not os.path.exists(path):
            os.makedirs(folder, exist_ok=True)
            print("downloading", w["name"], flush=True)
            try:
                torch.hub.download_url_to_file(f"{release['url']}/{w['name']}", path, progress=sys.stderr.isatty())
            except OSError as e:
                sys.exit(f"could not download {w['name']} ({e}); put the file into {folder}/ by hand")
        if sha256(path) != w["sha256"]:
            sys.exit(f"{path} is damaged; delete it and run the command again")
        paths.append(path)
    if not paths:
        sys.exit(f"no released weights for {model} with seeds {seeds}")
    return paths


def test_all(paths, root, device):
    """Metrics of every checkpoint on the test people."""
    results = []
    for path in paths:
        model, ckpt = load_checkpoint(path, device)
        m, _, _ = test(model, open_split(root, "test", ckpt["cfg"]), device)
        results.append(m)
        print(f"  {path}\n    " + "  ".join(f"{k} {m[k]:.2f}" for k in METRICS), flush=True)
    return results


def train_model(model, seed, root, device, runs):
    """Both stages, each in its own process -> {stage: checkpoint}."""
    out = os.path.join(runs, f"pulse_{model}_seed{seed}")
    config = os.path.join(HERE, "configs", f"pulse_{model}_mmradpose.yaml")
    last = os.path.join(out, "last.pt")
    first = ["train.py", "--config", config, "--out", out, "--set", f"train.seed={seed}", f"data.root={root}"]
    second = ["stabilize.py", "--ckpt", last, "--out", out, "--root", root]
    for script, *options in (first, second):
        command = [sys.executable, "-W", "ignore", os.path.join(HERE, script), "--device", device, *options]
        if subprocess.run(command).returncode:
            sys.exit(f"{script} stopped; run the same command again to continue")
    return {"framewise": last, "stab": os.path.join(out, "stab.pt"), "stab_akv": os.path.join(out, "stab_akv.pt")}


def summary(rows):
    print("\nTest on participants 1, 2, 12. MPJPE and PA-MPJPE in mm, MPJVE and AKV in mm per frame.\n")
    print(f"{'model':<44}{'seeds':>5}" + "".join(f"{k:>16}" for k in METRICS))
    for name, results in rows:
        values = np.array([[m[k] for k in METRICS] for m in results])
        n = len(values)
        spread = values.std(0, ddof=1) if n > 1 else [None] * len(METRICS)
        cells = [f"{a:.2f}" + (f" ± {s:.2f}" if n > 1 else "") for a, s in zip(values.mean(0), spread)]
        print(f"{name:<44}{n:>5}" + "".join(f"{c:>16}" for c in cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="unpacked mmRadPose_rawdata folder (radar/ and skeletons/); only needed the first time")
    ap.add_argument("--prepared", default="data/mmradpose_prepared", help="folder for the converted data")
    ap.add_argument("--models", nargs="+", default=["1f", "kf"], choices=["1f", "kf"], help="single-frame, multi-frame (K = 9)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="released checkpoints to test")
    ap.add_argument("--train", action="store_true", help="also train from scratch")
    ap.add_argument("--train_seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--stages", nargs="+", default=["stab_akv"], choices=STAGES, help="models of the new training to test")
    ap.add_argument("--weights", default="checkpoints", help="folder of the released checkpoints")
    ap.add_argument("--runs", default="runs", help="folder for new trainings")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.train and not a.device.startswith("cuda"):
        sys.exit("training needs an NVIDIA GPU")

    print("== 1. released weights", flush=True)
    weights = {m: released_weights(a.weights, m, a.seeds) for m in a.models}
    print(f"{sum(map(len, weights.values()))} checkpoints in {a.weights}/")

    print("== 2. data", flush=True)
    if not is_prepared(a.prepared):
        if not a.data:
            sys.exit("give the folder of the raw recordings with --data (download: https://zenodo.org/records/14738837)")
        prepare(a.data, a.prepared, a.device)
    print(f"prepared data in {a.prepared}/")

    print("== 3. test of the released weights", flush=True)
    rows = [(f"PULSE {m.upper()}, released weights", test_all(weights[m], a.prepared, a.device)) for m in a.models]

    if a.train:
        print("== 4. training", flush=True)
        for m in a.models:
            new = [train_model(m, seed, a.prepared, a.device, a.runs) for seed in a.train_seeds]
            for stage in a.stages:
                results = test_all([paths[stage] for paths in new], a.prepared, a.device)
                rows.append((f"PULSE {m.upper()}, trained here ({STAGES[stage]})", results))
    summary(rows)


if __name__ == "__main__":
    main()
