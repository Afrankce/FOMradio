"""Preserve the weights selected by validation prior loss."""
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import torch


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint_weights(path, step):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("step") != step:
        raise ValueError(
            f"checkpoint step mismatch in {path}: expected {step}, found {blob.get('step')}"
        )
    return blob


def load_selected_checkpoint(directory):
    """Read and verify the checkpoint selected on Dev."""
    directory = Path(directory)
    path = directory / "selected_checkpoint.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("split") != "validation":
        raise ValueError("selected_checkpoint.json must be the validation choice")
    checkpoint = directory / record["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    expected = record.get("checkpoint_sha256")
    if expected is not None and checkpoint_sha256(checkpoint) != expected:
        raise ValueError(f"checkpoint checksum mismatch in {checkpoint}")
    return record, checkpoint


def select_checkpoint(records):
    if not records:
        raise ValueError("no validation records")
    chosen = None
    for record in records:
        if record.get("split") != "validation":
            raise ValueError("checkpoint selection requires validation records")
        if not math.isfinite(record["prior_loss"]):
            raise ValueError("validation prior loss must be finite")
        if chosen is None or record["prior_loss"] < chosen["prior_loss"]:
            chosen = record
    return chosen


def _write_json(path, payload):
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        with staged.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, path)


def _preserve_best(root, record):
    source = root / record["checkpoint"]
    expected = record.get("checkpoint_sha256")
    if expected and source.name.startswith("checkpoint_best_"):
        if not source.is_file():
            raise FileNotFoundError(source)
        return record

    committed = root / "committed.json"
    if expected is None and committed.is_file():
        latest = json.loads(committed.read_text(encoding="utf-8"))
        if latest["path"] == source.name and latest["step"] == record["step"]:
            expected = latest["sha256"]

    with tempfile.TemporaryDirectory(dir=root) as scratch:
        staged = Path(scratch) / "checkpoint.pt"
        with source.open("rb") as original, staged.open("wb") as copy:
            shutil.copyfileobj(original, copy)
            copy.flush()
            os.fsync(copy.fileno())
        digest = checkpoint_sha256(staged)
        if expected is None:
            # Older validation logs refer to rolling slots without checksums.
            load_checkpoint_weights(staged, record["step"])
        elif digest != expected:
            raise ValueError(f"checkpoint checksum mismatch in {source}")

        name = f"checkpoint_best_{record['step']:05d}_{digest[:16]}.pt"
        destination = root / name
        if destination.exists():
            if checkpoint_sha256(destination) != digest:
                raise ValueError(f"checkpoint checksum mismatch in {destination}")
        else:
            os.replace(staged, destination)
    return dict(record, checkpoint=name, checkpoint_sha256=digest)


def record_and_select(directory, record):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    current_path = directory / f"step_{record['step']:05d}.json"
    history = {
        path: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("step_*.json"))
        if path != current_path
    }
    history[current_path] = record
    chosen = select_checkpoint([history[path] for path in sorted(history)])
    preserved = _preserve_best(directory.parent, chosen)
    chosen_path = directory / f"step_{preserved['step']:05d}.json"
    _write_json(chosen_path, preserved)
    if current_path != chosen_path:
        _write_json(current_path, record)
    _write_json(directory.parent / "selected_checkpoint.json", preserved)
    return preserved
