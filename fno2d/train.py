"""Train the reference 2D FNO as a supervised U6G Task 3(a) baseline."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import torch

from .model import ABLATIONS, INPUT_CHANNELS, MODES, VARIANT, WIDTH, StandardFNO2d, provenance
from .reference.lp_loss import LpLoss

# The published Task 3(a) utilities also work as stand-alone scripts.
TASK3A = Path(__file__).resolve().parents[1] / "task3a"
sys.path.insert(0, str(TASK3A))
sys.path.insert(1, str(TASK3A / "vendor"))

from batching import indices_for
from checkpoint import _write_json, checkpoint_sha256, load_checkpoint_weights, record_and_select
from dataset import QueryLoader, training_targets
from evaluate import read_task3a_manifest
from training.optimization import OptimizerStepScheduler


GLOBAL_BATCH = 128
TOTAL_STEPS = 5000
WARMUP_STEPS = 500
VALIDATE_EVERY = 250
RELATIVE_L2_SUM = LpLoss(size_average=False)


def batches(records, size):
    for first in range(0, len(records), size):
        yield records[first:first + size]


def supervised_batch(model, loader, records, device):
    condition, _ = loader.inputs([row["query"] for row in records], "cpu")
    prediction = model(model.select_maps(condition).to(device))
    target, valid = training_targets(loader.root, records, "cpu")
    target, valid = target.to(device), valid.to(device)
    relative_l2 = RELATIVE_L2_SUM(prediction.masked_fill(~valid, 0), target)
    return relative_l2, prediction, target, valid


def train_update(model, optimizer, loader, records, micro_batch, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for batch in batches(records, micro_batch):
        loss, _, _, _ = supervised_batch(model, loader, batch, device)
        (loss / len(records)).backward()
        total += loss.detach()
    if not torch.isfinite(total):
        raise ValueError("Non-finite training relative L2")
    optimizer.step()
    return total.item() / len(records)


@torch.inference_mode()
def validate(model, loader, records, micro_batch, device):
    model.eval()
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    for batch in batches(records, micro_batch):
        loss, prediction, target, valid = supervised_batch(model, loader, batch, device)
        error = ((prediction - target) * 300.0).masked_fill(~valid, 0)
        pixel_count = valid.flatten(1).sum(1)
        mae = error.abs().flatten(1).sum(1) / pixel_count
        totals += torch.stack((loss.double(), mae.double().sum()))
    if not torch.isfinite(totals).all():
        raise ValueError("Non-finite Dev relative L2 or MAE")
    return (totals / len(records)).tolist()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint(out, step, identity, model, optimizer, scheduler, dev_scores):
    committed_path = out / "committed.json"
    previous = read_json(committed_path) if committed_path.is_file() else {"slot": 1}
    slot = 1 - previous["slot"]
    path = out / f"checkpoint_{slot}.pt"
    dev_loss, dev_mae, dev_count = dev_scores
    validation = dict(step=step, split="validation", checkpoint=path.name,
                      score="masked_relative_l2", prior_loss=dev_loss, mae_db=dev_mae, count=dev_count)
    payload = dict(step=step, identity=identity, model=model.state_dict(),
                   optim=optimizer.state_dict(), scheduler=scheduler.state_dict(), validation=validation)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        stage = Path(scratch) / path.name
        with stage.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(stage, path)
    digest = checkpoint_sha256(path)
    _write_json(committed_path, dict(slot=slot, step=step, path=path.name, sha256=digest))
    return record_and_select(out / "validation", dict(validation, checkpoint_sha256=digest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "manifest", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--ablation", choices=ABLATIONS, default="full",
                        help="Select the input channels included in the FNO2d model")
    parser.add_argument("--stop", type=int, default=TOTAL_STEPS,
                        help="Stop at this optimizer update, within the common 5,000-update schedule")
    args = parser.parse_args()
    if not 1 <= args.micro_batch <= GLOBAL_BATCH or not 1 <= args.stop <= TOTAL_STEPS:
        parser.error(f"micro-batch must be in 1..{GLOBAL_BATCH}, stop in 1..{TOTAL_STEPS}")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use one process per run. The trainer accumulates the full global batch.")

    train = read_task3a_manifest(args.manifest, "train")
    dev_manifest = args.manifest.with_name("dev.json")
    dev = read_task3a_manifest(dev_manifest, "dev")
    if {row["query"]["scene"] for row in train} != {row["query"]["scene"] for row in dev}:
        raise ValueError("Train and Dev must use the same 800 official Task 3(a) scenes")
    identity = dict(variant=VARIANT, pairing="none", seed=args.seed,
                    manifest_sha256=checkpoint_sha256(args.manifest),
                    dev_manifest_sha256=checkpoint_sha256(dev_manifest),
                    dataset_source_sha256=checkpoint_sha256(TASK3A / "dataset.py"),
                    fno_reference=provenance(), n_modes=MODES, width=WIDTH,
                    global_batch=GLOBAL_BATCH, micro_batch=args.micro_batch,
                    total_steps=TOTAL_STEPS, warmup_steps=WARMUP_STEPS)
    # Historical full-input checkpoints omit the ablation key.
    if args.ablation != "full":
        identity["ablation"] = args.ablation
        identity["input_channels"] = list(INPUT_CHANNELS[args.ablation])
    args.out.mkdir(parents=True, exist_ok=True)
    identity_path = args.out / "identity.json"
    if identity_path.is_file() and read_json(identity_path) != identity:
        parser.error("Resume requires the same run identity. Choose a new output for a different configuration.")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    loader = QueryLoader(args.dataset)
    model = StandardFNO2d(args.ablation).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5, foreach=False)
    scheduler = OptimizerStepScheduler(optimizer, total_steps=TOTAL_STEPS, warmup_steps=WARMUP_STEPS)
    committed_path = args.out / "committed.json"
    current = 0
    if committed_path.is_file():
        committed = read_json(committed_path)
        path = args.out / committed["path"]
        if checkpoint_sha256(path) != committed["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        current = committed["step"]
        payload = load_checkpoint_weights(path, current)
        if payload["identity"] != identity:
            raise ValueError("Checkpoint training identity mismatch")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optim"])
        scheduler.load_state_dict(payload["scheduler"])
        record_and_select(args.out / "validation",
                          dict(payload["validation"], checkpoint_sha256=committed["sha256"]))
        del payload
    if args.stop <= current:
        parser.error(f"The committed run already completed {current} updates")
    _write_json(identity_path, identity)

    for step in range(current + 1, args.stop + 1):
        started = time.perf_counter()
        records = [train[i] for i in indices_for(train, args.seed, step - 1, GLOBAL_BATCH)]
        loss = train_update(model, optimizer, loader, records, args.micro_batch, device)
        scheduler.step()
        print(json.dumps(dict(step=step, relative_l2=loss, seconds=time.perf_counter() - started)), flush=True)
        if step % VALIDATE_EVERY == 0 or step == args.stop:
            dev_loss, dev_mae = validate(model, loader, dev, args.micro_batch, device)
            chosen = save_checkpoint(args.out, step, identity, model, optimizer, scheduler,
                                     (dev_loss, dev_mae, len(dev)))
            print(json.dumps(dict(dev_relative_l2=dev_loss, dev_mae_db=dev_mae,
                                  selected_step=chosen["step"])), flush=True)


if __name__ == "__main__":
    main()
