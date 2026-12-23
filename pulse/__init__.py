"""PULSE: Prompting Using Local Spectral Estimates.

Doppler Prompting for Stable mmWave-based Human Pose Estimation (ICML 2026).

- ``PULSE`` / ``PULSEConfig``: the full pose estimator, the network of the released mmRadPose weights
- ``PULSEPrompting``: plug-in front end for other backbones, see ``examples/``
"""

from .model import PULSE, PULSEConfig
from .prompting import PULSEPrompting

__all__ = ["PULSE", "PULSEConfig", "PULSEPrompting"]
__version__ = "2.0.0"
