"""Adapt the reference FNO2d input and output layouts to U6G."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

from .reference.fno2d import FNO2d


VARIANT = "standard_fno"
MAP_CHANNELS = ("tx", "height", "beam")
INPUT_CHANNELS = {
    "full": (*MAP_CHANNELS, "x", "y"),
    "no-height": ("tx", "beam", "x", "y"),
    "no-tx": ("height", "beam", "x", "y"),
    "no-grid": MAP_CHANNELS,
}
ABLATIONS = tuple(INPUT_CHANNELS)
MODES = 12
WIDTH = 32
REFERENCE = Path(__file__).resolve().parent / "reference"


def provenance():
    return {
        "commit": "f01cf052de7899c642ba738b8a322bdd488d9d38",
        "operator_sha256": sha256((REFERENCE / "fno2d.py").read_bytes()).hexdigest(),
        "loss_sha256": sha256((REFERENCE / "lp_loss.py").read_bytes()).hexdigest(),
    }


class StandardFNO2d(FNO2d):
    def __init__(self, ablation="full"):
        if ablation not in ABLATIONS:
            raise ValueError(f"Unknown FNO2d input ablation {ablation!r}")
        super().__init__(MODES, MODES, WIDTH)
        self.ablation = ablation
        self.input_channels = INPUT_CHANNELS[ablation]
        self.map_indices = tuple(MAP_CHANNELS.index(name) for name in self.input_channels
                                 if name in MAP_CHANNELS)
        self.fc0 = nn.Linear(len(self.input_channels), WIDTH)

    def select_maps(self, condition):
        """Select the required fields from the shared U6G condition tensor."""
        if condition.ndim != 4 or condition.shape[1] < len(MAP_CHANNELS):
            raise ValueError("Expected the U6G condition tensor with TX, Height, and Beam")
        if self.map_indices == (0, 1, 2):
            return condition[:, :3].contiguous()
        return condition[:, self.map_indices].contiguous()

    def forward(self, condition):
        if condition.ndim != 4 or condition.shape[1] != len(self.map_indices):
            raise ValueError(f"{self.ablation} expects {len(self.map_indices)} channel-first maps")
        channels_last = condition.permute(0, 2, 3, 1)
        return super().forward(channels_last).permute(0, 3, 1, 2)

    def get_grid(self, shape, device):
        if self.ablation == "no-grid":
            # The reference concatenation adds no channels in this case.
            return torch.empty((*shape[:3], 0), dtype=torch.float32, device=device)
        return super().get_grid(shape, device)
