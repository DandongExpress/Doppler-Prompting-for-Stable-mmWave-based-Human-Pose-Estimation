"""The PULSE network for mmRadPose: radar window -> 3D joints.

The range-angle grid has 64 x 64 cells; the 64 angle cells are the beams of the 2D antenna array, 8 azimuth x 8 elevation. A
4 x 4 patch covers 4 range cells x (2 x 2) beams, which gives 256 spatial tokens and 4096 Doppler tokens.

1. Spatial tokens: the Doppler-averaged magnitude of the current frame, cut into patches by a convolutional encoder.
2. Doppler tokens: the spectrum of every cell becomes a token f_v(.) with a confidence gate g = sigmoid(f_g(token)).
   With K > 1 frames, the tokens of a cell are averaged over time with the gates as weights.
3. Doppler prompting: every spatial token attends to the Doppler tokens of its 3 x 3 patch neighbourhood, with beta * g added to
   the logits. The result is added to the spatial token, scaled by a learned lambda.
4. Pose: 4 Transformer layers and an MLP on all tokens.
5. Optional second stage, NOT part of the paper: ``Stabilizer``, a causal temporal update of the output.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = (4, 2, 2)  # range cells, azimuth beams, elevation beams


@dataclass
class PULSEConfig:
    num_joints: int = 26
    doppler_bins: int = 16
    grid: tuple = (64, 8, 8)  # range cells, azimuth beams, elevation beams
    embed_dim: int = 32
    depth: int = 4
    num_heads: int = 4
    encoder_channels: int = 32  # first layer of the convolutional patch encoder
    head_hidden: int = 1408  # hidden units of the pose MLP; gives the 12.0 M parameters of the paper
    dropout: float = 0.1
    k_frames: int = 1  # 1: single-frame (1F), 9: multi-frame (KF)
    neighborhood: int = 3  # patches per axis
    beta: float = 1.0
    eps: float = 1e-6
    rel_pos: bool = True  # learned attention bias for the position of a cell relative to the patch
    # switches for ablations
    prompting: bool = True  # False: no Doppler prompting at all
    gate: bool = True  # False: plain mean over the K frames, no bias in the attention logits
    local: bool = True  # False: every spatial token attends to all cells
    scale: bool = True  # False: lambda = 1
    # second stage
    stabilizer: bool = False
    stabilizer_width: int = 128

    to_dict = asdict


class Drop(nn.Module):
    """Dropout. With ``pair`` the two halves of the batch are frames t and t-1 and share one mask, so that dropout does not look
    like motion to the velocity loss."""

    def __init__(self, p):
        super().__init__()
        self.p, self.pair = p, False

    def forward(self, x):
        if not self.training or not self.p:
            return x
        keep = torch.rand_like(x[: len(x) // 2] if self.pair else x) >= self.p
        return x * (torch.cat([keep, keep]) if self.pair else keep) / (1 - self.p)


def neighborhood_mask(grid, n):
    """[patches, cells]: True where the cell lies in the n x n x n patch neighbourhood of the patch."""
    near = []
    for size, p in zip(grid, PATCH):
        near.append((torch.arange(size // p)[:, None] - torch.arange(size)[None] // p).abs() <= n // 2)
    r, a, e = near  # [patches on this axis, cells on this axis]
    m = r[:, None, None, :, None, None] & a[None, :, None, None, :, None] & e[None, None, :, None, None, :]
    return m.reshape(r.shape[0] * a.shape[0] * e.shape[0], -1)


class DopplerPrompting(nn.Module):
    """Confidence-gated local cross-attention from spatial tokens to Doppler tokens."""

    def __init__(self, cfg: PULSEConfig):
        super().__init__()
        d = cfg.embed_dim
        self.cfg, self.heads = cfg, cfg.num_heads
        self.f_v = nn.Sequential(nn.Linear(cfg.doppler_bins, d), nn.GELU(), nn.Linear(d, d))
        self.norm_v, self.norm_q = nn.LayerNorm(d), nn.LayerNorm(d)
        self.f_g = nn.Linear(d, 1) if cfg.gate else None
        self.w_q, self.w_k, self.w_v, self.proj = (nn.Linear(d, d) for _ in range(4))
        self.f_lambda = nn.Linear(d, 1) if cfg.scale else None

        # The neighbourhood of all patches at one range lies in a window of a few range cells. The attention runs per row of
        # patches and window, with a mask for the angles. Same result as one mask over all cells, but faster.
        ranges, azimuths, elevations = cfg.grid
        beams = azimuths * elevations
        self.rows = ranges // PATCH[0]
        self.step = PATCH[0] * beams
        self.pad = cfg.neighborhood // 2 * self.step
        self.window = 2 * self.pad + self.step
        self.register_buffer("near", self._per_row(neighborhood_mask(cfg.grid, cfg.neighborhood)), persistent=False)

        self.bias = None
        if cfg.rel_pos and cfg.local:
            reach = [cfg.neighborhood // 2 * p for p in PATCH]
            size = [2 * n + p for n, p in zip(reach, PATCH)]  # offsets -n .. p + n - 1 on each axis
            off = [(torch.arange(s) - n - (p - 1) / 2) / p for s, n, p in zip(size, reach, PATCH)]
            distance = off[0][:, None, None] ** 2 + off[1][None, :, None] ** 2 + off[2][None, None, :] ** 2
            self.bias = nn.Parameter(-distance.flatten().repeat(cfg.num_heads, 1))  # starts with a preference for near cells
            cells = torch.stack(torch.meshgrid(*map(torch.arange, cfg.grid), indexing="ij"), -1).view(-1, 3)
            corners = [torch.arange(0, s, p) for s, p in zip(cfg.grid, PATCH)]
            corners = torch.stack(torch.meshgrid(*corners, indexing="ij"), -1).view(-1, 3)
            o = cells[None] - corners[:, None] + torch.tensor(reach)
            o = o.clamp(min=torch.zeros(3, dtype=torch.long), max=torch.tensor(size) - 1)
            offset = (o[..., 0] * size[1] + o[..., 1]) * size[2] + o[..., 2]
            self.register_buffer("offset", self._per_row(offset), persistent=False)

    def _per_row(self, m):
        """[patches, cells] -> [rows, patches per row, cells of the window]."""
        m = F.pad(m, (self.pad, self.pad)).view(self.rows, -1, m.shape[1] + 2 * self.pad)
        return torch.stack([m[i, :, i * self.step : i * self.step + self.window] for i in range(self.rows)])

    def _windows(self, t):
        """[B, cells, d] -> [B * rows, cells of the window, d], zeros outside the grid."""
        return F.pad(t, (0, 0, self.pad, self.pad)).unfold(1, self.window, self.step).transpose(2, 3).flatten(0, 1)

    def doppler_tokens(self, x):
        """[B, K, D, range, azimuth, elevation] -> tokens [B, cells, d], gate [B, cells] (None without gating)."""
        t = self.norm_v(self.f_v(x.flatten(3).transpose(2, 3)))  # [B, K, cells, d]
        if self.f_g is None:
            return t.mean(1), None
        g = torch.sigmoid(self.f_g(t))
        return (g * t).sum(1) / (g.sum(1) + self.cfg.eps), g.mean(1)[..., 0]

    def forward(self, tokens, x):
        """tokens [B, patches, d], x [B, K, D, range, azimuth, elevation] -> prompted tokens, gate [B, cells]."""
        batch, patches, d = tokens.shape
        query = self.norm_q(tokens)
        doppler, gate = self.doppler_tokens(x)
        q, k, v = self.w_q(query), self.w_k(doppler), self.w_v(doppler)
        logits = None if gate is None else (self.cfg.beta * gate).to(q.dtype)
        if self.cfg.local:
            n = patches // self.rows
            q, k, v = q.reshape(batch * self.rows, n, d), self._windows(k), self._windows(v)
            if logits is None:
                logits = q.new_zeros(batch * self.rows, self.window)
            else:
                logits = self._windows(logits[..., None])[..., 0]
            logits = logits[:, None, None].expand(-1, 1, n, -1)
            if self.bias is not None:
                logits = logits + self.bias[:, self.offset].transpose(0, 1).to(logits.dtype).repeat(batch, 1, 1, 1)
            logits = logits.masked_fill(~self.near.repeat(batch, 1, 1)[:, None], float("-inf"))
        elif logits is not None:
            logits = logits[:, None, None].expand(-1, 1, patches, -1)
        q, k, v = (t.reshape(len(t), -1, self.heads, d // self.heads).transpose(1, 2) for t in (q, k, v))
        c = F.scaled_dot_product_attention(q, k, v, attn_mask=logits)
        c = self.proj(c.transpose(1, 2).reshape(batch, patches, d))
        if self.f_lambda is not None:
            c = torch.sigmoid(self.f_lambda(query)) * c
        return tokens + c, gate


class Layer(nn.Module):
    """Pre-norm Transformer layer."""

    def __init__(self, d, heads, dropout, ratio=4):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ratio * d), nn.GELU(), Drop(dropout), nn.Linear(ratio * d, d))
        self.drop = Drop(dropout)

    def forward(self, x):
        batch, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(batch, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, n, d)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.ff(self.n2(x)))


class Stabilizer(nn.Module):
    """Second stage, NOT part of the paper. The output follows the frame-wise pose x_t only as far as it is reliable:

        d = x_t + r_t - y_(t-1),   y_t = y_(t-1) + a_t * max(0, 1 - s_t / |d|) * d        per joint, 0 < a_t < 1, s_t > 0

    Changes smaller than s_t mm are ignored, larger ones are followed at the rate a_t. r_t is a linear correction of the pose
    head. All three come from the hidden features of the current frame, the confidence gate of PULSE averaged per patch, and |d|.
    Causal: the only memory is the previous output.
    """

    def __init__(self, hidden, patches, joints, width):
        super().__init__()
        inputs = hidden + patches
        self.enc = nn.Sequential(nn.LayerNorm(inputs), Drop(0.3), nn.Linear(inputs, width), nn.ReLU())
        self.net = nn.Sequential(nn.Linear(width + joints, width), nn.ReLU(), nn.Linear(width, 2 * joints))
        self.refine = nn.Sequential(nn.LayerNorm(inputs), Drop(0.3), nn.Linear(inputs, 3 * joints))
        nn.init.zeros_(self.refine[2].weight)
        nn.init.zeros_(self.refine[2].bias)  # starts as the frame-wise model

    def inputs(self, pose, hidden):
        return pose + 50 * self.refine(hidden).view(pose.shape), self.enc(hidden)

    def step(self, pose, code, previous):
        d = pose - previous
        length = d.norm(dim=-1)
        a, s = self.net(torch.cat([code, length / 50], -1)).chunk(2, -1)
        return previous + (torch.sigmoid(a) * F.relu(1 - 20 * F.softplus(s) / (length + 1e-3)))[..., None] * d

    def forward(self, pose, hidden):
        """Whole recordings: pose [T, B, joints, 3], hidden [T, B, features] -> [T, B, joints, 3]."""
        pose, code = self.inputs(pose, hidden)
        out = [pose[0]]  # the first frame has no previous output to follow
        for t in range(1, len(pose)):
            out.append(self.step(pose[t], code[t], out[-1]))
        return torch.stack(out)


def conv_block(i, o, kernel, stride, padding):
    return nn.Sequential(nn.Conv3d(i, o, kernel, stride, padding, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True))


class PULSE(nn.Module):
    """Input: [B, K, D, range, azimuth, elevation] from ``pulse.features.spectrum``, last frame = current frame.
    Output: pelvis-centred joints [B, J, 3] in mm."""

    def __init__(self, cfg: PULSEConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or PULSEConfig()
        d, c = cfg.embed_dim, cfg.encoder_channels
        self.patches = math.prod(size // p for size, p in zip(cfg.grid, PATCH))
        self.stem = nn.Sequential(  # convolutional patch encoder f_s, total stride (4, 2, 2)
            conv_block(1, c, (5, 3, 3), 1, (2, 1, 1)),
            conv_block(c, 2 * c, 3, (2, 1, 1), 1),
            conv_block(2 * c, 4 * c, 3, (2, 2, 2), 1),
            nn.Conv3d(4 * c, d, 1),
        )
        self.pos = nn.Parameter(torch.randn(1, self.patches, d) * 0.02)
        self.prompt = DopplerPrompting(cfg) if cfg.prompting else None
        self.last = nn.Sequential(*(Layer(d, cfg.num_heads, cfg.dropout) for _ in range(cfg.depth)), nn.LayerNorm(d))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.patches * d, cfg.head_hidden),
            nn.ReLU(inplace=True),
            Drop(cfg.dropout),
            nn.Linear(cfg.head_hidden, cfg.num_joints * 3),
        )
        self.stab = None
        if cfg.stabilizer:
            self.stab = Stabilizer(cfg.head_hidden, self.patches, cfg.num_joints, cfg.stabilizer_width)
        self.register_buffer("pose_mean", torch.zeros(cfg.num_joints, 3))
        self.register_buffer("pose_scale", torch.ones(cfg.num_joints, 3))

    def set_pose_stats(self, mean, std):
        """Output = mean + std * head(...), with the statistics of the training labels."""
        self.pose_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.pose_scale.copy_(torch.as_tensor(std, dtype=torch.float32))

    def frame(self, x):
        """Frame-wise pose [B, J, 3] and, with a stabiliser, its inputs [B, head_hidden + patches]."""
        cfg = self.cfg
        tokens = self.stem(x[:, -1:].mean(2)).flatten(2).transpose(1, 2) + self.pos
        gate = None
        if self.prompt is not None:
            tokens, gate = self.prompt(tokens, x)
        hidden = self.head[:-2](self.last(tokens))
        pose = self.head[-2:](hidden).float().view(-1, cfg.num_joints, 3) * self.pose_scale + self.pose_mean
        if self.stab is None:
            return pose, None
        gate = hidden.new_zeros(len(hidden), 1, *cfg.grid) if gate is None else gate.view(-1, 1, *cfg.grid)
        return pose, torch.cat([hidden, F.avg_pool3d(gate.float(), PATCH).flatten(1)], 1).float()

    def forward(self, x, previous=None):
        """``previous``: output for the previous frame of the same recording (None for the first). Only the stabiliser uses it."""
        pose, hidden = self.frame(x)
        if self.stab is None:
            return pose
        pose, code = self.stab.inputs(pose, hidden)
        return pose if previous is None else self.stab.step(pose, code, previous)


if __name__ == "__main__":
    for name, options in (("1F", {}), ("KF", {"k_frames": 9}), ("KF + stabiliser", {"k_frames": 9, "stabilizer": True})):
        model = PULSE(PULSEConfig(**options)).eval()
        pose = model(torch.randn(1, model.cfg.k_frames, 16, 64, 8, 8))
        print(f"{name:<16} {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, output {tuple(pose.shape)}")
