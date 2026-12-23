"""python tests/test_pulse.py   (CPU, less than a minute; also works with pytest). Needs no dataset."""

import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pulse import PULSE, PULSEConfig, PULSEPrompting
from pulse.data import Loader, RadarPoseData
from pulse.features import BANDS, VIRTUAL, range_doppler, shift_range, spectrum
from pulse.inference import stabilise
from pulse.metrics import evaluate, mpjpe, pa_mpjpe
from pulse.model import DopplerPrompting, Drop, neighborhood_mask
from stabilize import search_weight
from tools.preprocess_mmradpose import is_prepared, prepare
from train import learning_rate, load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = (64, 8, 8)


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def target(range_bin, doppler, azimuth, elevation):
    """Raw samples of one ideal point target; angles in cycles per antenna."""
    s, c = torch.arange(64)[:, None], torch.arange(128)[None]
    phase = [range_bin * s / 64 + doppler * c / 128 + azimuth * col + elevation * row for row, col in VIRTUAL]
    return torch.stack([torch.polar(torch.ones(64, 128), 2 * np.pi * p) for p in phase])[None]


def test_pa_mpjpe_removes_rotation_and_translation_only():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(6, 26, 3)) * 200
    pred = np.stack([x @ rotation(rng) + rng.normal(size=3) * 500 for x in true])
    assert mpjpe(pred, true).min() > 50 and pa_mpjpe(pred, true).max() < 1e-6
    assert pa_mpjpe(true * [1, 1, -1], true).min() > 10 and pa_mpjpe(1.3 * pred, true).min() > 10


def test_velocities_do_not_cross_recordings():
    t, true, pred = np.arange(4.0), np.zeros((8, 2, 3)), np.zeros((8, 2, 3))
    true[:4, :, 0], pred[:4, :, 1], pred[4:] = t[:, None] * 3, t[:, None] * 4, 1000
    order = np.random.default_rng(0).permutation(8)
    m = evaluate(pred[order], true[order], np.repeat([0, 1], 4)[order], np.tile(np.arange(4), 2)[order])
    assert np.isclose(m["MPJVE"], 2.5) and np.isclose(m["AKV"], 2) and np.isclose(m["GT-AKV"], 1.5)


def test_network_has_the_sizes_of_the_configuration_files():
    for name, k in (("1f", 1), ("kf", 9)):
        cfg = PULSEConfig(**load_config(f"{ROOT}/configs/pulse_{name}_mmradpose.yaml")["model"])
        model = PULSE(cfg)
        assert cfg == PULSEConfig(k_frames=k) and round(sum(p.numel() for p in model.parameters()) / 1e6, 1) == 12.0
        assert neighborhood_mask(cfg.grid, 3).shape == (256, 4096) and len(BANDS) == cfg.doppler_bins == 16
        pose = model(torch.randn(2, k, 16, *GRID))
        pose.square().mean().backward()
        assert pose.shape == (2, 26, 3) and all(p.grad.abs().sum() > 0 for p in model.parameters())


def test_attention_equals_the_written_formula():
    torch.manual_seed(0)
    cfg = PULSEConfig(beta=2.0, k_frames=3)
    layer = DopplerPrompting(cfg).double().eval()
    torch.nn.init.normal_(layer.bias)
    tokens, x = torch.randn(1, 256, 32).double(), torch.randn(1, 3, 16, *GRID).double()
    out, _ = layer(tokens, x)
    t = layer.norm_v(layer.f_v(x[0].permute(0, 2, 3, 4, 1).reshape(3, -1, 16)))
    g = torch.sigmoid(layer.f_g(t))
    doppler, gate = (g * t).sum(0) / (g.sum(0) + cfg.eps), g.mean(0)[:, 0]
    for r, a, e in ((0, 0, 0), (5, 2, 1), (15, 3, 3)):
        i = (r * 4 + a) * 4 + e
        cells = neighborhood_mask(GRID, 3)[i].nonzero()[:, 0]
        offsets = [((c // 64 - 4 * r + 4) * 6 + (c // 8 % 8 - 2 * a + 2)) * 6 + (c % 8 - 2 * e + 2) for c in cells.tolist()]
        s = layer.norm_q(tokens[0, i])
        q, k, v = layer.w_q(s).view(4, 8), layer.w_k(doppler[cells]).view(-1, 4, 8), layer.w_v(doppler[cells]).view(-1, 4, 8)
        w = torch.softmax(torch.einsum("hd,lhd->hl", q, k) / 8**0.5 + 2.0 * gate[cells] + layer.bias[:, offsets], -1)
        c = layer.proj(torch.einsum("hl,lhd->hd", w, v).reshape(-1))
        assert torch.allclose(out[0, i], tokens[0, i] + torch.sigmoid(layer.f_lambda(s)) * c)


def test_ablation_switches():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 16, *GRID)
    other = x.clone()
    other[:, 0] = torch.randn(1, 16, *GRID)  # another past frame
    for option in ("prompting", "gate", "local", "scale", "rel_pos"):
        model = PULSE(PULSEConfig(k_frames=3, head_hidden=64, **{option: False})).eval()
        with torch.no_grad():
            assert torch.allclose(model(x), model(other), atol=1e-6) == (option == "prompting")


def test_stabiliser_frame_by_frame_equals_whole_recordings():
    torch.manual_seed(0)
    model = PULSE(PULSEConfig(head_hidden=64, stabilizer=True)).eval()
    model.set_pose_stats(np.zeros((26, 3)), np.full((26, 3), 1000.0))
    x, recording, frame = torch.randn(7, 1, 16, *GRID), np.repeat([0, 1], [4, 3]), np.array([0, 1, 2, 3, 0, 1, 2])
    with torch.no_grad():
        pose, hidden = model.frame(x)
        out, previous = [], None
        for i in range(7):
            previous = model(x[i : i + 1], previous if frame[i] else None)
            out.append(previous)
    order = np.array([5, 0, 3, 6, 1, 4, 2])
    whole = stabilise(model.stab, pose[order], hidden[order], recording[order], frame[order], "cpu")
    assert np.abs(torch.cat(out).numpy()[order] - whole).max() < 1e-2


def test_weight_search_returns_the_smallest_weight_below_the_target():
    for target_akv in (12.0, 6.5, 5.4, 3.0, 1.0):
        tried = {}

        def akv(w):
            tried[w] = 13.0 / (1 + (w / 5) ** 4)
            return tried[w]

        w = search_weight(akv, target_akv)
        assert target_akv - 0.4 < tried[w] <= target_akv and w == min(k for k, v in tried.items() if v <= target_akv)


def test_front_end_puts_a_target_in_the_right_cell():
    for range_bin, doppler, az, el in ((20, 1, 0.0, 0.0), (33, -3, 0.25, 0.0), (10, 2, -0.25, 0.25)):
        z = range_doppler(target(range_bin, doppler, az, el))
        f = spectrum(z[None])
        assert z.shape == (1, 12, 48, 48, 2) and f.shape == (1, 1, 16, *GRID)
        band, r, a, e = np.unravel_index(int(f.argmax()), f.shape)[2:]
        assert abs(r - (range_bin + 0.5) * 64 / 48) < 1.5 and (a, e) == (4 + int(8 * az), 4 + int(8 * el))
        assert BANDS[band] == (doppler, doppler)
        assert torch.equal(shift_range(f, torch.tensor([3]))[..., 3:, :, :], f[..., :-3, :, :])


def test_static_returns_are_removed():
    moving, wall = torch.randn(1, 12, 64, 128, dtype=torch.complex64), torch.randn(1, 12, 64, 1, dtype=torch.complex64)
    a, b = spectrum(range_doppler(moving)[None]), spectrum(range_doppler(moving + 50 * wall)[None])
    assert (a - b).abs().mean() < 0.01


def test_dropout_mask_is_shared_by_both_frames_of_a_pair():
    drop = Drop(0.5)
    drop.pair = True
    y = drop(torch.ones(8, 400))
    assert torch.equal(y[:4], y[4:]) and 0.8 < y.mean() < 1.2


def test_schedule_is_one_cycle():
    o = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1)
    s = torch.optim.lr_scheduler.OneCycleLR(o, 1e-3, total_steps=500, pct_start=0.1)
    for i in range(499):
        assert np.isclose(o.param_groups[0]["lr"], learning_rate(i, 1e-3, 500), rtol=1e-6, atol=1e-12)
        o.step(), s.step()


def test_preprocessing_split_windows_and_loader():
    rng = np.random.default_rng(0)
    names, lengths = ["p10_an0_ac0_r0", "p1_an0_ac0_r0", "p3_an0_ac0_r0", "p4_an0_ac0_r0"], [5, 4, 3, 6]
    with tempfile.TemporaryDirectory() as folder:
        raw, out = f"{folder}/mmRadPose_rawdata", f"{folder}/prepared"
        os.makedirs(f"{raw}/radar"), os.makedirs(f"{raw}/skeletons")
        for name, n in zip(names, lengths):
            cube = rng.integers(-99, 99, (n, 4, 4, 64, 128)) + 1j * rng.integers(-99, 99, (n, 4, 4, 64, 128))
            np.savez(f"{raw}/radar/data_cube_parsed_{name}.npz", cube.astype(np.complex64))
            np.save(f"{raw}/skeletons/skeleton_{name}.npy", rng.normal(size=(n, 26, 3)))
        assert not is_prepared(out)
        prepare(folder, out, device="cpu", workers=2, batch=2)
        assert is_prepared(out)
        with open(f"{out}/info.json") as f:
            assert json.load(f)["recordings"] == sorted(names)

        people = {"val_people": [3], "test_people": [1]}
        data = {s: RadarPoseData(out, s, 3, **people) for s in ("train", "val", "test")}
        assert [len(data[s]) for s in ("train", "val", "test")] == [11, 3, 4]
        assert np.abs(data["train"].pose[:, 0]).max() == 0  # relative to the pelvis
        spec = np.load(f"{out}/spec.npy")
        radar, pose, row = data["train"][np.arange(11)]
        for x, i in zip(radar.numpy(), row.numpy()):
            t = data["train"].frame[i]
            for back in range(3):  # never looks ahead, never leaves the recording
                assert np.array_equal(x[2 - back], spec[i - min(back, t)])
        pairs = RadarPoseData(out, "train", 3, **people, pairs=True)[np.arange(11)]
        assert torch.equal(pairs[0][:, 1:], radar) and torch.equal(pairs[1][:, 0], pose)

        loader = Loader(data["train"], 4, shuffle=True, seed=1, workers=2)
        epochs = []
        for loader.epoch in (1, 2, 1):
            epochs.append([b[2].tolist() for b in loader])
        assert epochs[0] == epochs[2] != epochs[1] and len(epochs[0]) == 2
        assert sum([b[2].tolist() for b in Loader(data["test"], 3)], []) == data["test"].index.tolist()
        try:
            RadarPoseData(out, "train", val_people=[7], test_people=[1])
            raise AssertionError("accepted unknown people")
        except ValueError:
            pass


def test_plug_in_front_end():
    front = PULSEPrompting()
    assert front(torch.randn(2, 64, 64, 16)).shape == front(torch.randn(2, 9, 64, 64, 16)).shape == (2, 256, 32)


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("passed", name[5:].replace("_", " "))
