# PULSE: Doppler Prompting for Stable mmWave-based Human Pose Estimation

**ICML 2026** | [Paper](https://arxiv.org/abs/2605.13233) | [OpenReview](https://openreview.net/forum?id=T4JzJ0V69W) | [Tutorial](https://dandongexpress.github.io/RadarHPE-Toolbox/) | [Colab](https://colab.research.google.com/github/DandongExpress/RadarHPE-Toolbox/blob/main/notebooks/radar_to_pose.ipynb) | [Hugging Face](https://huggingface.co/shuntian-zheng/PULSE-mmWave-HPE)

[Shuntian Zheng](https://zhengshuntian.github.io/), Jiaqi Li, Xiaoman Lu, Shuai He, Yu Guan

*Department of Computer Science, University of Warwick* &nbsp;·&nbsp; 


***Update: We have provided the complete code and weight files for Pulse, tested on the mmRadpose dataset, which includes 3D labels derived from motion capture, making it particularly well-suited for analyzing patterns in accuracy variations regarding position and velocity.***

**You can run the tests with a single click.**

**New to mmWave radar?** The [step-by-step tutorial](https://dandongexpress.github.io/RadarHPE-Toolbox/) starts with the raw radar signal and ends with a 3D pose. PULSE is one of the two models in it. It uses a small sample of real data, so you do not need to download the full dataset. You can also run it [in Colab](https://colab.research.google.com/github/DandongExpress/RadarHPE-Toolbox/blob/main/notebooks/radar_to_pose.ipynb).


---

## Overview

Millimeter-wave (mmWave) radar enables privacy-preserving, illumination-robust human pose estimation (HPE). Each mmWave frame is a range–angle–Doppler (RAD) tensor that encodes both *where* reflectors are (spatial magnitude) and *how* they move (Doppler signature). However, Doppler signatures are not human-exclusive — clutter, multipath reflections, and hardware artefacts produce spurious spectral responses that existing methods either ignore or naïvely fuse with spatial features, leading to jittery pose trajectories.

**PULSE** (Prompting Using Local Spectral Estimates) reconceptualises Doppler as a *screened motion prompt* rather than a symmetric feature channel. A confidence gate filters unreliable Doppler responses before they influence spatial reasoning, and locality-restricted cross-attention ensures that only spatially coherent motion cues condition the pose backbone.

![Pipeline overview](assets/overall_pipeline.png)

Key results across three public datasets (HuPR, XRF55, mmRadPose), single- and multi-person settings:

- **Single-frame PULSE (1F)** outperforms all single-frame baselines on MPJPE, PA-MPJPE, MPJVE, and AKV, and achieves lower MPJVE than the multi-frame baseline mmDiff on HuPR.
- **Multi-frame PULSE (KF)** sets the best numbers across every dataset and metric.
- PULSE is **lightweight**: 12M parameters, 5.1 ms per frame, 75 MFLOPs — the smallest model in the comparison.
- PULSE works as a **plug-in**: replacing the front-end fusion of mmDiff or milliMamba with PULSE prompting consistently improves both MPJPE and MPJVE without touching the backbone.

---

## Method

PULSE comprises four stages:

1. **Dual-domain feature construction** — spatial magnitude $\mathbf{S}_t$ (Doppler-averaged) and Doppler signature $\mathbf{V}_t$ are derived from the RAD tensor $\mathbf{H}_t$.

2. **Tokenization** — $\mathbf{S}_t$ is split into $P_r \times P_a$ non-overlapping patches (spatial tokens); each range–angle cell in $\mathbf{V}_t$ is embedded independently (Doppler tokens). Both token sets share the same lattice.

3. **Confidence-gated local cross-attention** — a learnable gate $g_{t,j} \in [0,1]$ scores each Doppler token for motion relevance. Spatial tokens attend to Doppler tokens only within a local neighbourhood $\mathcal{N}(i)$ (default $3{\times}3$ patch window), weighted by the gate. This suppresses cross-region spectral leakage and nuisance-driven responses.

4. **Pose regression** — motion-conditioned spatial tokens are processed by stacked transformer layers and a lightweight MLP head to produce 3D joint coordinates.

A **multi-frame extension** (PULSE-KF) replaces single-frame Doppler tokens with confidence-weighted aggregates over a short window of $K$ frames, further improving prompt reliability without modifying the spatial backbone.

---

## Results in the paper

### Single-person evaluation

| Dataset | Method | MPJPE↓ | PA-MPJPE↓ | MPJVE↓ | AKV↓ |
|---------|--------|--------|-----------|--------|------|
| HuPR | HuPRModel (SF) | 65.37 | 58.11 | 14.70 | 14.1 |
| HuPR | MvDoppler (SF) | 69.71 | 65.56 | 13.11 | 13.4 |
| HuPR | mmDiff (MF) | 65.54 | 60.02 | 13.60 | 5.7 |
| HuPR | milliMamba (MF) | 64.08 | 57.44 | 11.69 | 7.8 |
| HuPR | **PULSE 1F (SF)** | **60.57** | **54.15** | **9.78** | **5.1** |
| HuPR | **PULSE KF (MF)** | **58.64** | **53.01** | **8.16** | **5.0** |
| XRF55 | **PULSE 1F (SF)** | **70.34** | **67.51** | **15.33** | **7.1** |
| XRF55 | **PULSE KF (MF)** | **68.99** | **63.81** | **14.05** | **6.5** |
| mmRadPose | **PULSE 1F (SF)** | **68.83** | **60.80** | **12.90** | **6.5** |
| mmRadPose | **PULSE KF (MF)** | **67.56** | **59.19** | **11.70** | **5.4** |

SF = single-frame input; MF = multi-frame input (K=9). All numbers in mm or mm/frame. No post-hoc smoothing applied to any method.

### Plug-in results

| Backbone | Dataset | MPJPE orig.↓ | MPJPE +PULSE↓ | MPJVE orig.↓ | MPJVE +PULSE↓ |
|----------|---------|-------------|--------------|-------------|--------------|
| mmDiff | HuPR | 65.54 | **60.89** | 13.60 | **10.07** |
| mmDiff | XRF55 | 79.06 | **72.56** | 21.44 | **16.02** |
| milliMamba | HuPR | 68.08 | **63.43** | 11.69 | **10.47** |
| milliMamba | XRF55 | 74.35 | **68.25** | 17.76 | **14.37** |

---

## Getting Started

### Requirements

- Python >= 3.9, PyTorch >= 2.4 (tested with Python 3.11 and PyTorch 2.14)
- An NVIDIA GPU with about 6 GB of memory for training; testing also runs on the CPU, slowly
- 32 GB of RAM, or the prepared data on an SSD
- Disk space for mmRadPose: 71 GB for the download, 71 GB unpacked, 22 GB for the prepared data

```bash
git clone https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation.git PULSE
cd PULSE
pip install -r requirements.txt
```

### Quick start: mmRadPose in one command

1. Download `mmRadPose_rawdata.tar` from [Zenodo](https://zenodo.org/records/14738837) and unpack it into `data/`:

   ```bash
   tar -xf mmRadPose_rawdata.tar -C data/
   ```

   ```
   data/mmRadPose_rawdata/
   ├── radar/       # data_cube_parsed_<id>.npz
   └── skeletons/   # skeleton_<id>.npy
   ```

2. Run

   ```bash
   python run.py --data data/mmRadPose_rawdata
   ```

   This prepares the data (once, about 15 minutes), builds the models, loads the [pre-trained checkpoints](#pre-trained-checkpoints) and tests them. At the end it prints MPJPE, PA-MPJPE, MPJVE and AKV of PULSE 1F and PULSE KF on the test people.

3. To also train both models from scratch and test the result in the same way, add `--train`:

   ```bash
   python run.py --data data/mmRadPose_rawdata --train
   ```

   On an RTX 4090 this takes about 1 hour for 1F and 2 hours for KF. If it is interrupted, run the same command again; it continues after the last finished epoch.

Useful options: `--models 1f` or `--models kf` for one of the two models, `--seeds 0` to test one checkpoint per model instead of three, `--train_seeds 0 1 2` for several trainings. `python run.py --help` lists all of them.

**Split.** The split is by person: participants 1, 2 and 12 are the test set, participant 3 is the validation set, the other eight are the training set. It can be changed in `configs/pulse_*_mmradpose.yaml`.

### Step by step

`run.py` calls these scripts, which can also be used on their own:

```bash
# raw recordings -> data/mmradpose_prepared
python tools/preprocess_mmradpose.py --data data/mmRadPose_rawdata

# stage 1: the PULSE network (use pulse_kf_mmradpose.yaml for K = 9)
python train.py --config configs/pulse_1f_mmradpose.yaml --out runs/pulse_1f_seed0

# stage 2: a causal temporal stabiliser on top of the frozen network; it uses the previous output
python stabilize.py --ckpt runs/pulse_1f_seed0/last.pt --out runs/pulse_1f_seed0

# test any checkpoint
python eval.py --ckpt runs/pulse_1f_seed0/stab_akv.pt
```

Single settings can be changed without editing the file, for example `--set train.seed=1 train.batch_size=32`. The switches `model.prompting`, `model.gate`, `model.local` and `model.scale` remove one part of PULSE each, for ablations.

### Use the model in your own code

```python
import torch
from pulse.features import spectrum
from pulse.inference import load_checkpoint, open_split, predict

model, ckpt = load_checkpoint("checkpoints/<name>.pt", "cuda")
data = open_split("data/mmradpose_prepared", "test", ckpt["cfg"])

# all test frames at once: poses [N, 26, 3] in mm relative to the pelvis, and the row of every frame
poses, rows = predict(model, data, "cuda")

# or frame by frame, as in a live system
previous = None
for i in range(100):
    radar, _, row = data[[i]]
    if data.frame[row.item()] == 0:
        previous = None                                  # a new recording starts
    with torch.no_grad():
        previous = model(spectrum(radar.cuda()), previous)  # [1, 26, 3]
```

---

## Pre-trained Checkpoints

| Model | Dataset | Input | Parameters | Files |
|-------|---------|-------|------------|-------|
| PULSE 1F | mmRadPose | current frame | 12.4 M | [seed 0](checkpoints/PULSE-1F-stab-AKV6.5_mmRadPose_26j_test-p1p2p12_ep20_seed0.pt) · [seed 1](checkpoints/PULSE-1F-stab-AKV6.5_mmRadPose_26j_test-p1p2p12_ep20_seed1.pt) · [seed 2](checkpoints/PULSE-1F-stab-AKV6.5_mmRadPose_26j_test-p1p2p12_ep20_seed2.pt) |
| PULSE KF | mmRadPose | last 9 frames | 12.4 M | [seed 0](checkpoints/PULSE-KF9-stab-AKV5.4_mmRadPose_26j_test-p1p2p12_ep20_seed0.pt) · [seed 1](checkpoints/PULSE-KF9-stab-AKV5.4_mmRadPose_26j_test-p1p2p12_ep20_seed1.pt) · [seed 2](checkpoints/PULSE-KF9-stab-AKV5.4_mmRadPose_26j_test-p1p2p12_ep20_seed2.pt) |

The files are in `checkpoints/` and come with `git clone`. Each one holds the weights in half precision and the full configuration. The parameters include the temporal stabiliser of stage 2 (0.4 M).

The file name gives the model, the AKV setting of the stabiliser, the dataset, the number of joints, the test people, the epochs and the seed.

The same files are on [Hugging Face](https://huggingface.co/shuntian-zheng/PULSE-mmWave-HPE). With the [RadarHPE-Toolbox](https://github.com/DandongExpress/RadarHPE-Toolbox) you can load them in two lines, without preparing any data:

```bash
pip install huggingface_hub git+https://github.com/DandongExpress/RadarHPE-Toolbox.git
```

```python
import radarhpe

model = radarhpe.create_model('pulse_1f', pretrained='shuntian-zheng/PULSE-mmWave-HPE')
predicted, true = radarhpe.predict(model, radarhpe.load_sample())[1]     # [60 frames, 26 joints, 3] in mm
```

---

## Repository Structure

```
PULSE/
├── run.py                     # Everything in one command: data, weights, test, training
├── train.py                   # Stage 1: PULSE network
├── stabilize.py               # Stage 2: temporal stabiliser
├── eval.py                    # Test one checkpoint
├── configs/                   # Settings of PULSE 1F and PULSE KF
├── checkpoints/               # Pre-trained weights
├── weights.json               # Names and checksums of the weights
├── data/                      # Place the dataset here
├── tools/
│   └── preprocess_mmradpose.py   # Raw recordings -> prepared data
├── pulse/
│   ├── model.py               # PULSE model and stabiliser
│   ├── features.py            # Radar processing: range-Doppler cube -> network input
│   ├── data.py                # Prepared data, split by person, batches
│   ├── inference.py           # Checkpoints and predictions
│   └── metrics.py             # MPJPE, PA-MPJPE, MPJVE, AKV
├── tests/                     # Unit tests, no dataset needed
├── requirements.txt
└── README.md
```

---

## Hyperparameters

Settings of `configs/pulse_1f_mmradpose.yaml` and `configs/pulse_kf_mmradpose.yaml`:

| Parameter | Value |
|-----------|-------|
| Range × Angle resolution | 64 × 64 (8 azimuth × 8 elevation beams) |
| Doppler bins $D$ | 16 |
| Spatial patch size $P_r \times P_a$ | 4 × 4 |
| Spatial tokens $N_s$ | 256 |
| Doppler tokens $N_v$ | 4096 (cell-level) |
| Embedding dim $d$ | 32 |
| Transformer depth | 4 layers |
| Attention heads | 4 |
| Cross-attention neighbourhood | 3 × 3 patch window |
| Gate strength $\beta$ | 1.0 |
| Multi-frame window $K$ | 9 |
| Optimizer | AdamW |
| Learning rate | one-cycle, at most 1e-3 |
| Weight decay | 0.01 |
| Batch size | 64 |
| Epochs | 20 |

---

## Related Projects

- [RadarHPE-Toolbox](https://github.com/DandongExpress/RadarHPE-Toolbox): tutorial, shared data loaders, metrics and models for mmWave human pose estimation
- [VideoRadarSim](https://github.com/DandongExpress/VideoRadarSim): turns videos of people into simulated mmWave radar data with 3D poses, with one command
- [RadarSceneStudio](https://github.com/DandongExpress/RadarSceneStudio): turns a sentence or a few lines of text into a room with people who move, as input for VideoRadarSim
- [Agile mmWave HPE](https://github.com/DandongExpress/Agile-MmWave-Hpe) (ICME 2026): a small model that replaces the learned radar front end with fixed physics
- [PPPR](https://github.com/DandongExpress/PPPR) (ACM IMWUT): an input for pose networks that describes each joint as one Gaussian, with an [interactive demo](https://dandongexpress.github.io/PPPR/)

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{zheng2026doppler,
  title={Doppler Prompting for Stable mmWave-based Human Pose Estimation},
  author={Zheng, Shuntian and Li, Jiaqi and Lu, Xiaoman and He, Shuai and Guan, Yu},
  journal={arXiv preprint arXiv:2605.13233},
  year={2026}
}
```

---

## Licence

This project is released under the MIT Licence.

The mmRadPose dataset has its own licence (CC BY-SA 4.0); see its [download page](https://zenodo.org/records/14738837).
