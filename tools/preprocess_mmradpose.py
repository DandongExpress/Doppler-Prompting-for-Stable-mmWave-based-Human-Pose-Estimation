"""Raw mmRadPose recordings -> compact range-Doppler cubes for PULSE. Runs once, about 22 GB of output.

    python tools/preprocess_mmradpose.py --data data/mmRadPose_rawdata --out data/mmradpose_prepared

Input (https://zenodo.org/records/14738837, mmRadPose_rawdata.tar, unpacked):
    radar/data_cube_parsed_<id>.npz       complex [T, 4 elevation, 4 azimuth, 64 fast-time samples, 128 chirps]
    skeletons/skeleton_<id>.npy           26 joints in metres
The fourth axis holds raw fast-time samples, so the range FFT is done here.

Output: spec.npy float16 [N, 12 antennas, 48 range bins, 48 Doppler bins, 2], pose.npy float32 [N, 26, 3] (mm, relative to the
pelvis), rec.npy and frame.npy (recording and frame of every row), info.json. The raw files are only read. Static removal,
angle FFT, Doppler bands and normalisation run on the GPU for every batch, see pulse/features.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pulse.features import VIRTUAL, range_doppler

RANGE_BINS, DOPPLER_BINS = 48, 48
PUBLISHED = 429, 202063  # recordings and frames of the data behind the released weights


def find_raw(path):
    """The folder with radar/ and skeletons/: ``path`` itself or a folder inside it."""
    for folder in (path, os.path.join(path, "mmRadPose_rawdata")):
        if os.path.isdir(os.path.join(folder, "radar")) and os.path.isdir(os.path.join(folder, "skeletons")):
            return folder
    sys.exit(f"{path}: no folders radar/ and skeletons/ found. Unpack mmRadPose_rawdata.tar and give its folder with --data.")


def is_prepared(out):
    return os.path.exists(os.path.join(out, "info.json"))


def prepare(data, out, device="cuda", workers=4, batch=48):
    if is_prepared(out):
        return
    root = find_raw(data)
    names = sorted(f[len("data_cube_parsed_") : -4] for f in os.listdir(f"{root}/radar") if f.endswith(".npz"))
    skeletons = [np.load(f"{root}/skeletons/skeleton_{n}.npy").reshape(-1, 26, 3) for n in names]
    lengths = [len(s) for s in skeletons]
    start = np.concatenate([[0], np.cumsum(lengths)])
    total = int(start[-1])
    print(f"{len(names)} recordings, {total} frames -> {out}", flush=True)
    if (len(names), total) != PUBLISHED:
        print("note: the released weights were trained and tested on {} recordings, {} frames".format(*PUBLISHED))

    os.makedirs(out, exist_ok=True)
    pose = np.concatenate(skeletons)
    if not np.isfinite(pose).all():
        sys.exit("the skeletons contain values that are not finite")
    np.save(f"{out}/pose.npy", ((pose - pose[:, :1]) * 1000).astype(np.float32))
    np.save(f"{out}/rec.npy", np.repeat(np.arange(len(names)), lengths).astype(np.int32))
    np.save(f"{out}/frame.npy", np.concatenate([np.arange(k) for k in lengths]).astype(np.int32))
    shape = (total, len(VIRTUAL), RANGE_BINS, DOPPLER_BINS, 2)
    spec = np.lib.format.open_memmap(f"{out}/spec.npy", "w+", np.float16, shape)

    def load(i):
        with np.load(f"{root}/radar/data_cube_parsed_{names[i]}.npz") as f:
            cube = f["arr_0"]
        if cube.shape != (lengths[i], 4, 4, 64, 128):
            raise ValueError(f"{names[i]}: radar {cube.shape}, skeleton {lengths[i]} frames")
        return np.stack([cube[:, row, col] for row, col in VIRTUAL], 1).astype(np.complex64)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        pending = {i: pool.submit(load, i) for i in range(min(workers + 1, len(names)))}  # a short queue keeps memory use small
        for i in range(len(names)):
            cube = pending.pop(i).result()
            if i + workers + 1 < len(names):
                pending[i + workers + 1] = pool.submit(load, i + workers + 1)
            for j in range(0, len(cube), batch):
                z = range_doppler(torch.from_numpy(cube[j : j + batch]).to(device), RANGE_BINS, DOPPLER_BINS)
                spec[start[i] + j : start[i] + j + len(z)] = z.half().cpu().numpy()
            if (i + 1) % 20 == 0 or i + 1 == len(names):
                print(f"  {i + 1}/{len(names)} recordings, {time.time() - t0:.0f} s", flush=True)
    spec.flush()
    with open(f"{out}/info.tmp", "w") as f:
        json.dump({"recordings": names, "lengths": lengths}, f, indent=1)
    os.replace(f"{out}/info.tmp", f"{out}/info.json")  # exists only when everything else is complete


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="unpacked mmRadPose_rawdata folder")
    ap.add_argument("--out", default="data/mmradpose_prepared")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    prepare(a.data, a.out, a.device, a.workers)
