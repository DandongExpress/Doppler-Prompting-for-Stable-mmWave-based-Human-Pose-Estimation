"""Radar front end: complex range-Doppler cube -> the range-angle-Doppler input of PULSE.

``range_doppler`` runs once, in the preprocessing. ``spectrum`` runs on the GPU for every batch:

    remove the zero-Doppler bin (static returns) -> Hann window over the chirps -> 2D angle FFT (8 azimuth x 8 elevation)
    -> magnitude -> 16 Doppler bands -> 64 range cells -> log -> standardisation of every frame
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# mmRadPose stores a 4 x 4 grid of virtual antennas (elevation x azimuth); these 12 positions are filled.
VIRTUAL = [(row, col) for row in range(4) for col in range(4) if not (row < 2 and col < 2)]

# First and last Doppler bin of each of the D = 16 bands, relative to zero Doppler. The bands are narrow around zero, where the
# energy of human motion is. Zero Doppler itself is left out because it is removed with the static returns.
BANDS = [(-24, -17), (-16, -11), (-10, -7), (-6, -5), (-4, -4), (-3, -3), (-2, -2), (-1, -1)]
BANDS += [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 10), (11, 16), (17, 23)]

RANGE_CELLS = 64
LOG_FLOOR = 1e-5


def range_doppler(cube, range_bins=48, doppler_bins=48):
    """Raw complex samples [B, 12, samples, chirps] -> [B, 12, range_bins, doppler_bins, 2 (re, im)], zero Doppler in the middle.

    On mmRadPose, 48 range bins and 48 of the 128 Doppler bins hold all motion energy above the noise floor.
    """
    samples, chirps = cube.shape[2:]
    window = torch.hann_window(samples + 2, periodic=False, device=cube.device)[1:-1]
    z = torch.fft.fft(cube * window[:, None], dim=2)[:, :, :range_bins] / window.sum()
    z = torch.fft.fftshift(torch.fft.fft(z, dim=3), dim=3) / chirps
    middle = chirps // 2
    return torch.view_as_real(z[..., middle - doppler_bins // 2 : middle + doppler_bins // 2])


@torch.no_grad()
def spectrum(z):
    """[..., 12, range, Doppler, 2] from ``range_doppler`` -> [..., 16 bands, 64 range, 8 azimuth, 8 elevation]."""
    lead = z.shape[:-4]
    z = torch.view_as_complex(z.float().contiguous()).flatten(0, len(lead) - 1)
    batch, _, bins, doppler = z.shape
    zero = doppler // 2
    z = z.clone()
    z[..., zero] = 0
    z = 0.5 * z - 0.25 * (z.roll(1, -1) + z.roll(-1, -1))  # a Hann window over the chirps, applied in the Doppler domain

    array = z.new_zeros(batch, 4, 4, bins, doppler)
    for i, (row, col) in enumerate(VIRTUAL):
        array[:, row, col] = z[:, i]
    beams = torch.fft.fftshift(torch.fft.fft2(array, s=(8, 8), dim=(1, 2)), dim=(1, 2)).abs()  # [B, el, az, range, Doppler]
    m = torch.stack([beams[..., zero + lo : zero + hi + 1].mean(-1) for lo, hi in BANDS], 1)  # [B, D, el, az, range]

    eye = torch.eye(bins, device=m.device)[None]
    m = m @ F.interpolate(eye, size=RANGE_CELLS, mode="linear", align_corners=False)[0]
    f = torch.log(m.permute(0, 1, 4, 3, 2) + LOG_FLOOR)
    f = (f - f.mean((1, 2, 3, 4), keepdim=True)) / (f.std((1, 2, 3, 4), keepdim=True) + 1e-6)
    return f.reshape(*lead, *f.shape[1:])


def shift_range(x, cells):
    """Move the scene of every sample away from the radar by ``cells`` [B] range cells. x [B, K, D, range, azimuth, elevation]."""
    batch, _, _, size = x.shape[:4]
    source = (torch.arange(size, device=x.device) - cells[:, None]).clamp(0, size - 1)
    return x[torch.arange(batch, device=x.device)[:, None], :, :, source].permute(0, 2, 3, 1, 4, 5).contiguous()


def recording_changes(num_recordings, amount, seed):
    """One constant change of the sensor per recording, used to train the stabiliser (see stabilize.py).

    Viewing angle up to 0.5 azimuth and 0.3 elevation beams, gain error 10 % and phase error 0.15 rad per channel, all times
    ``amount``, and a shift by up to 4 range cells. Returns complex channel factors [recordings, 12] and shifts [recordings].
    """
    g = torch.Generator().manual_seed(1000 + seed)
    position = torch.tensor(VIRTUAL, dtype=torch.float32)
    angle = (2 * torch.rand(num_recordings, 2, generator=g) - 1) * torch.tensor([0.3, 0.5])
    gain, phase = torch.randn(2, num_recordings, len(VIRTUAL), generator=g)
    phase = amount * (2 * math.pi / 8 * angle @ position.T + 0.15 * phase)
    return torch.polar(1 + 0.1 * amount * gain, phase), torch.randint(-4, 5, (num_recordings,), generator=g)
