"""Prepared mmRadPose data (output of tools/preprocess_mmradpose.py) -> batches."""

from __future__ import annotations

import json
import os
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np
import torch


class RadarPoseData:
    """Frames of one split. Indexed by an array of positions; returns a whole batch.

    split:     "train", "val" or "test". The split is by person: ``val_people`` and ``test_people`` are participant numbers,
               everybody else is training data.
    k_frames:  length of the input window. It ends at the current frame and never looks ahead. Before the start of a recording,
               the first frame is repeated, so 1F and KF models are trained and tested on the same frames.
    pairs:     the window is one frame longer and the poses are those of frames t and t-1, for the velocity loss.
    """

    def __init__(self, root, split, k_frames=1, val_people=(3,), test_people=(1, 2, 12), pairs=False):
        self.root, self.pairs, self.window = root, pairs, int(k_frames) + bool(pairs)
        with open(os.path.join(root, "info.json")) as f:
            self.recordings = json.load(f)["recordings"]
        self.recording = np.load(os.path.join(root, "rec.npy"))
        self.frame = np.load(os.path.join(root, "frame.npy"))
        self.pose = np.load(os.path.join(root, "pose.npy"))
        self.index = np.flatnonzero(self.split_of_frames(val_people, test_people) == split)
        self._radar = None

    def split_of_frames(self, val_people, test_people):
        val, test = set(val_people), set(test_people)
        person = np.array([int(re.match(r"p(\d+)_", name).group(1)) for name in self.recordings])
        if val & test:
            raise ValueError("validation and test people overlap")
        missing = (val | test) - set(person.tolist())
        if missing:
            raise ValueError(f"no recordings of participants {sorted(missing)} in {self.root}")
        split = np.where(np.isin(person, list(val)), "val", np.where(np.isin(person, list(test)), "test", "train"))
        return split[self.recording]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, positions):
        """-> radar [B, window, 12, range, Doppler, 2], pose [B, joints, 3] or [B, 2, joints, 3], frame rows [B]."""
        if self._radar is None:
            self._radar = np.load(os.path.join(self.root, "spec.npy"), mmap_mode="r")
        row = self.index[np.asarray(positions)]
        back = np.arange(self.window - 1, -1, -1)
        rows = row[:, None] - np.minimum(back[None], self.frame[row][:, None])
        radar = np.empty((rows.size, *self._radar.shape[1:]), self._radar.dtype)
        for i, r in enumerate(rows.reshape(-1)):
            radar[i] = self._radar[r]
        pose = self.pose[rows[:, [-1, -2]]] if self.pairs else self.pose[row]
        return torch.from_numpy(radar.reshape(*rows.shape, *radar.shape[1:])), torch.from_numpy(pose), torch.from_numpy(row)

    def pose_stats(self):
        p = self.pose[self.index]
        return p.mean(0), p.std(0) + 1e-3  # the pelvis is constant


class Loader:
    """Batches of a RadarPoseData, read ahead by a few threads. The order depends only on (seed, epoch), so a resumed run sees
    the same batches."""

    def __init__(self, data, batch_size, shuffle=False, seed=0, workers=4):
        self.data, self.batch_size, self.shuffle, self.seed, self.workers = data, batch_size, shuffle, seed, workers
        self.epoch = 0

    def __len__(self):
        n = len(self.data)
        return n // self.batch_size if self.shuffle else (n + self.batch_size - 1) // self.batch_size

    def batches(self):
        n = len(self.data)
        order = np.random.default_rng((self.seed, self.epoch)).permutation(n) if self.shuffle else np.arange(n)
        for i in range(len(self)):
            yield order[i * self.batch_size : (i + 1) * self.batch_size]

    def load(self, positions):
        batch = self.data[positions]
        return tuple(t.pin_memory() for t in batch) if torch.cuda.is_available() else batch

    def __iter__(self):
        pool, todo, ahead = ThreadPoolExecutor(self.workers), self.batches(), deque()
        try:
            ahead.extend(pool.submit(self.load, b) for b in islice(todo, self.workers + 2))
            while ahead:
                batch = ahead.popleft().result()
                ahead.extend(pool.submit(self.load, b) for b in islice(todo, 1))
                yield batch
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
