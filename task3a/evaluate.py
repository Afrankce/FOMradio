"""Evaluate a Dev-selected zero-observation model using the report's Test protocol."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
import torch

from checkpoint import checkpoint_sha256, load_checkpoint_weights, load_selected_checkpoint
from dataset import QueryLoader, preprocess_target
from power_structures import aggregate_structure, structure_counts
from radiolsr_regions import native_power, native_support, protocol, score_region
from task3a import dataset_configs, geometry, task3a_split_query


HERE = Path(__file__).resolve().parent
REGIONS = ("native", "los", "nlos")
EULER_STEPS = 8


def config_key(query):
    return int(query["frequency_hz"]), *geometry(query), float(query["angle"])


def read_task3a_manifest(path, split):
    records = json.loads(path.read_bytes())
    expected = {config_key(q): 800 for q in dataset_configs() if q["split"] == split}
    queries = [record["query"] for record in records]
    if Counter(map(config_key, queries)) != expected:
        raise ValueError(f"Expected 800 scenes for each of the {len(expected)} official {split} configurations")
    if len({(q["scene"], *config_key(q)) for q in queries}) != len(queries):
        raise ValueError(f"Duplicate {split} scene/configuration pair")
    if len({q["scene"] for q in queries}) != 800 or any(task3a_split_query(q) != split for q in queries):
        raise ValueError(f"Unexpected {split} scenes or configurations")
    return records


def read_test_manifest(path):
    return read_task3a_manifest(path, "test")


def load_visibility(path, manifest, records):
    with np.load(path, allow_pickle=False) as package:
        if package["manifest_sha256"].item() != checkpoint_sha256(manifest):
            raise ValueError("LoS masks do not match the Test manifest")
        if json.loads(package["protocol"].item()) != protocol():
            raise ValueError("LoS masks do not use the report's RadioLSR protocol")
        masks = dict(zip(package["scenes"].tolist(), package["los"], strict=True))
    if set(masks) != {record["query"]["scene"] for record in records}:
        raise ValueError("LoS masks must match every Test scene")
    return masks


def predict(model, condition, initial):
    from torchdiffeq import odeint

    embedding = model.embed_model(condition)

    def velocity(t, state):
        return model(image=condition, x=state, step=t.expand(state.shape[0]), embedding=embedding)

    times = torch.linspace(0, 1, EULER_STEPS + 1, device=initial.device, dtype=initial.dtype)
    return odeint(velocity, initial, times, method="euler")[-1]


def working_metrics(prediction, target, valid):
    error = ((prediction - target) * 300).masked_fill(~valid, 0).flatten(1)
    count = valid.flatten(1).sum(1)
    if not bool((count > 0).all() and torch.isfinite(error).all()):
        raise ValueError("A Test field has non-finite error or empty valid support")
    metrics = torch.stack((error.abs().sum(1) / count, (error.square().sum(1) / count).sqrt()), dim=1)
    return count.cpu().tolist(), metrics.cpu().tolist()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    result = {"maps": len(rows)}
    for prefix in ("", "native_", "los_", "nlos_"):
        result[f"{prefix}valid_pixels"] = sum(row[f"{prefix}valid_pixels"] for row in rows)
        for metric in ("mae", "rmse"):
            key = f"{prefix}{metric}_db"
            scores = [row[key] for row in rows if row[key] is not None]
            result[key] = fmean(scores) if scores else None
    return result


def evaluate(args, records, indices, visibility, predict_batch):
    loader = QueryLoader(args.dataset)
    @lru_cache(maxsize=21)
    def beam_values(relative_path):
        return np.load(args.dataset / relative_path, allow_pickle=False).astype(np.float32, copy=False)

    selection = set()
    if args.save_examples:
        saved = json.loads((HERE / "report/selection.json").read_bytes())
        if saved["test_manifest_sha256"] != checkpoint_sha256(args.manifest):
            raise ValueError("The visual selection needs the archived ordering of the Test manifest")
        selection = set(saved["indices"]).intersection(indices)
        (args.out / "examples").mkdir()
    rows = []
    details = []
    for left in range(0, len(indices), args.batch):
        batch_indices = indices[left:left + args.batch]
        batch = [records[index] for index in batch_indices]
        queries = [item["query"] for item in batch]
        condition, _ = loader.inputs(queries, "cpu")
        condition = condition.to(args.device)
        prediction = predict_batch(condition, queries, batch_indices)

        native = np.stack([np.load(args.dataset / item["supervision"]["target"], allow_pickle=False)
                           for item in batch]).astype(np.float32, copy=False)
        target, valid = preprocess_target(torch.from_numpy(native[:, None]))
        counts, scores = working_metrics(prediction, target.to(args.device), valid.to(args.device))
        field_db = (prediction[:, 0] * 300 - 300).cpu().numpy()
        if not np.isfinite(field_db).all():
            raise ValueError("Non-finite prediction")
        for offset, (index, query, field) in enumerate(zip(batch_indices, queries, field_db)):
            f, nx, ny, angle = config_key(query)
            mae, rmse = scores[offset]
            row = dict(index=index, scene=query["scene"], frequency_hz=f, rows=nx, cols=ny,
                       angle=angle, valid_pixels=counts[offset], mae_db=mae, rmse_db=rmse)
            support = native_support(native[offset])
            los = visibility[query["scene"]]
            receiver_prediction = native_power(field)
            error = receiver_prediction - native[offset]
            for region, mask in zip(REGIONS, (support, support & los, support & ~los)):
                row[f"{region}_valid_pixels"] = int(mask.sum())
                row[f"{region}_mae_db"], row[f"{region}_rmse_db"] = score_region(error, mask)
            if args.structure:
                details.append(dict(index=index, **structure_counts(
                    receiver_prediction, native[offset], beam_values(query["beam"]), los
                )))
            if index in selection:
                np.savez_compressed(args.out / "examples" / f"{index:05d}.npz", index=index, prediction=field,
                                    gt=(target[offset, 0].numpy() * 300 - 300), valid=valid[offset, 0].numpy())
            rows.append(row)
        if len(rows) % 400 == 0:
            print(f"{len(rows)}/{len(indices)}", flush=True)
    return rows, details


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "run", "out", "manifest", "masks"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--radioflow-root", type=Path, default=HERE / "vendor/RadioFlow")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--save-examples", action="store_true")
    parser.add_argument("--structure", action="store_true", help="Score bright bands, strong shadows and sharp edges")
    parser.add_argument("--initial-fields", type=Path, help="Optional fixed FP32 Matérn draws in manifest order")
    args = parser.parse_args()
    if args.batch <= 0 or (args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir()))):
        parser.error("batch must be positive and output must be new or empty")
    records = read_test_manifest(args.manifest)
    indices = args.indices if args.indices is not None else list(range(len(records)))
    if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(records):
        parser.error("indices must be distinct and within the Test manifest")
    visibility = load_visibility(args.masks, args.manifest, records)

    selected, weights = load_selected_checkpoint(args.run)
    checkpoint = load_checkpoint_weights(weights, selected["step"])
    identity = checkpoint["identity"]
    if checkpoint_sha256(args.manifest.with_name("train.json")) != identity["manifest_sha256"]:
        raise ValueError("Checkpoint and Test manifest must belong to the same Task 3(a) split")
    variant, pairing, seed = identity["variant"], identity["pairing"], identity["seed"]
    torch.set_num_threads(2)
    if variant == "standard_fno":
        sys.path.insert(0, str(HERE.parent))
        from fno2d.model import INPUT_CHANNELS, StandardFNO2d, provenance

        if args.initial_fields:
            parser.error("Standard FNO consumes only TX, Height, and Beam maps")
        if provenance() != identity["fno_reference"]:
            raise ValueError("FNO implementation differs from the trained snapshot")
        if checkpoint_sha256(HERE / "dataset.py") != identity["dataset_source_sha256"]:
            raise ValueError("Dataset preprocessing differs from the trained snapshot")
        if checkpoint_sha256(args.manifest.with_name("dev.json")) != identity["dev_manifest_sha256"]:
            raise ValueError("Standard FNO checkpoint was selected with a different Dev manifest")
        model = StandardFNO2d(identity.get("ablation", "full"))
        saved_inputs = tuple(identity.get("input_channels", INPUT_CHANNELS["full"]))
        if saved_inputs != model.input_channels:
            raise ValueError("Checkpoint input channels differ from this FNO2d ablation")
        model = model.to(args.device).eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        source_specification = None
        euler_steps = 0

        def predict_batch(condition, _queries, _indices):
            return model(model.select_maps(condition))
    else:
        from task3a_models import RADIOFLOW_FILES, SourceField, build_model, model_condition, resolve_source

        source_name = resolve_source(variant, identity.get("source"), pairing)
        if variant == "radioflow":
            actual = {path: checkpoint_sha256(args.radioflow_root / path) for path in RADIOFLOW_FILES}
            if actual != identity["radioflow_code_sha256"]:
                raise ValueError("RadioFlow implementation differs from the trained snapshot")
        initial_fields = None
        if args.initial_fields:
            initial_fields = np.load(args.initial_fields, mmap_mode="r", allow_pickle=False)
            if source_name != "MS" or initial_fields.shape != (len(records), 1, 256, 256):
                raise ValueError("Fixed sources must be Matérn fields in full Test manifest order")
            if initial_fields.dtype != np.float32:
                raise ValueError("Fixed sources must use FP32")
        model = build_model(variant, seed, args.radioflow_root).to(args.device).eval()
        model.load_state_dict(checkpoint["ema" if variant == "radioflow" else "model"], strict=True)
        source = SourceField(source_name, seed)
        source_specification = source.specification()
        euler_steps = EULER_STEPS

        def predict_batch(condition, queries, batch_indices):
            if initial_fields is None:
                metadata = [{"scene_id": f"{q['scene']}|task3a-prior-{index}", "steering_deg": q["angle"]}
                            for index, q in zip(batch_indices, queries)]
                initial = source.sample(condition, metadata, "task3a-prior")
            else:
                initial = torch.from_numpy(initial_fields[batch_indices]).to(args.device)
            return predict(model, model_condition(variant, condition), initial)

    del checkpoint
    args.out.mkdir(parents=True, exist_ok=True)
    rows, details = evaluate(args, records, indices, visibility, predict_batch)
    by_config = defaultdict(list)
    for row in rows:
        by_config[config_key(row)].append(row)
    configs = [dict(frequency_hz=f, rows=nx, cols=ny, angle=angle, **summarize(group))
               for (f, nx, ny, angle), group in sorted(by_config.items())]
    metadata = dict(test_manifest_sha256=checkpoint_sha256(args.manifest), masks_sha256=checkpoint_sha256(args.masks),
                    checkpoint=selected, variant=variant, pairing=pairing, seed=seed, source=source_specification,
                    ot_gradient_weight=identity.get("ot_gradient_weight", 0.0),
                    target_observations=0, euler_steps=euler_steps, working_grid=256, native_grid=128,
                    region_protocol=protocol(), torch=torch.__version__, device=str(args.device))
    if variant == "standard_fno":
        metadata["fno_reference"] = identity["fno_reference"]
        metadata["ablation"] = model.ablation
        metadata["input_channels"] = list(model.input_channels)
    summary = dict(overall=summarize(rows), configurations=len(configs), protocol=metadata)
    write_csv(args.out / "per_map.csv", rows)
    write_csv(args.out / "per_config.csv", configs)
    if details:
        write_csv(args.out / "structure_per_map.csv", details)
        summary["structure"] = aggregate_structure(
            {key: value for key, value in row.items() if key != "index"} for row in details
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["overall"], allow_nan=False))


if __name__ == "__main__":
    main()
