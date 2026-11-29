"""Model and source choices for the Task 3(a) controls."""

import sys
from pathlib import Path

import torch

from vendor.model.matern_source import SourceSampler, private_seed


AC = Path(__file__).resolve().parent
DEFAULT_RADIOFLOW_ROOT = AC.parent / "RadioFlow"
RADIOFLOW_FILES = (
    "config.py",
    "model/model.py",
    "model/unet/basic_unet.py",
    "model/unet/basic_unet_denose.py",
)
VARIANTS = ("AP", "B", "radioflow")
SOURCES = ("MS", "beam", "white")

if str(AC / "vendor") not in sys.path:
    sys.path.append(str(AC / "vendor"))


class _GlobalMaxPool2d(torch.nn.Module):
    """Global max with a deterministic backward and first-max tie breaking."""

    def forward(self, value):
        return value.flatten(-2).max(dim=-1, keepdim=True).values.unsqueeze(-1)


def resolve_source(variant, source, pairing):
    if variant not in VARIANTS:
        raise ValueError(f"unknown velocity network {variant}")
    source = source or ("white" if variant == "radioflow" else "MS")
    if variant == "radioflow" and source == "white" and pairing == "independent":
        return source
    if variant in ("AP", "B") and source == "MS" and pairing in ("independent", "ot"):
        return source
    if variant == "AP" and source == "beam" and pairing == "independent":
        return source
    raise ValueError(f"unsupported Task 3(a) combination: {variant}, {source}, {pairing}")


def build_model(variant, seed, radioflow_root=DEFAULT_RADIOFLOW_ROOT):
    if variant in ("AP", "B"):
        from cross_array.model import SourceObservationUNO

        torch.manual_seed(seed)
        return SourceObservationUNO("T0", variant=variant)
    if variant != "radioflow":
        raise ValueError(f"unknown velocity network {variant}")

    # Each trainer or evaluator loads one backbone per process. RadioFlow uses
    # absolute imports for its own model and config modules.
    import importlib

    root = Path(radioflow_root).resolve()
    for name in RADIOFLOW_FILES:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    sys.path.insert(0, str(root))
    module = importlib.import_module("model.model")
    if Path(module.__file__).resolve() != root / "model/model.py":
        raise RuntimeError("Load RadioFlow in a separate process to avoid model import conflicts")
    torch.manual_seed(seed)
    model = module.DiffUNet(con_channels=3, model_size="lite")
    # AdaptiveMaxPool2d(1) backward is unavailable in strict deterministic mode.
    # Keep the same per-channel maximum and the same gradient target for ties.
    for layer in model.modules():
        pool = getattr(layer, "max_pool", None)
        if isinstance(pool, torch.nn.AdaptiveMaxPool2d) and pool.output_size == 1:
            layer.max_pool = _GlobalMaxPool2d()
    return model


def model_condition(variant, condition):
    return condition[:, :3] if variant == "radioflow" else condition


class SourceField:
    """Draw reproducible fields or read the target configuration's Beam channel."""

    def __init__(self, name, seed, resolution=256):
        if name not in SOURCES:
            raise ValueError(f"unknown source field {name}")
        self.name = name
        self.seed = seed
        self.resolution = resolution
        self.matern = SourceSampler("MS", resolution=resolution, seed=seed) if name == "MS" else None

    def sample(self, condition, metadata, namespace):
        beam = condition[:, 2:3]
        if beam.shape != (len(metadata), 1, self.resolution, self.resolution):
            raise ValueError("source requires a batch with a normalized target Beam channel")
        if self.name == "beam":
            return beam
        if self.matern is not None:
            return self.matern.sample(metadata, device=beam.device, namespace=namespace)

        fields = [
            torch.randn(
                (1, self.resolution, self.resolution),
                generator=torch.Generator(device=beam.device).manual_seed(
                    private_seed(item, namespace, self.seed)
                ),
                device=beam.device, dtype=torch.float32,
            )
            for item in metadata
        ]
        return torch.stack(fields)

    def specification(self):
        if self.matern is not None:
            return self.matern.specification()
        result = {"source": self.name, "resolution": self.resolution, "seed": self.seed}
        if self.name == "beam":
            result.update(deterministic=True, input="normalized target Beam Map")
        else:
            result.update(mean=0.0, marginal_variance=1.0, spatial_correlation=False)
        return result
