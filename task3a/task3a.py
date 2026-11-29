"""U6G Task 3(a) configuration split.

All scenes stay in every split. A query is train, dev, or test according to
its frequency, array shape, and beam angle. Square arrays may be stored as one
integer in ``array``; rectangular arrays use ``rows`` and ``cols``.
"""

_GHZ = 1_000_000_000


def _angles(start, stop, step):
    count = int(round((stop - start) / step))
    return tuple(start + index * step for index in range(count + 1))


def _singles(frequency, shapes, angle=0.0):
    return tuple((frequency, rows, cols, (angle,)) for rows, cols in shapes)


_TRAIN = _singles(1.8 * _GHZ, ((2, 2), (2, 4), (4, 4))) + _singles(
    2.6 * _GHZ, ((4, 8), (8, 8))) + _singles(3.5 * _GHZ, ((8, 8),)) + _singles(
    4.9 * _GHZ, ((8, 8), (8, 16))) + (
    (6.7 * _GHZ, 32, 32, _angles(-32, 27, 1)),)
_DEV = (
    (6.7 * _GHZ, 32, 32, _angles(28, 31, 1)),
    (6.7 * _GHZ, 8, 16, (0.0,)),
    (6.7 * _GHZ, 16, 16, _angles(-28, -17.5, 3.5)),)
_TEST = (
    (6.7 * _GHZ, 16, 16, _angles(-14, 24.5, 3.5)),
    (6.7 * _GHZ, 16, 32, (0.0,)),
    (6.7 * _GHZ, 8, 8, _angles(-28, 21, 7)),)


def geometry(query):
    if "rows" in query and "cols" in query:
        return int(query["rows"]), int(query["cols"])
    size = int(query["array"])
    return size, size


def task3a_split(frequency_hz, rows, cols, angle):
    """Return ``train``, ``dev``, or ``test``. Unknown configurations raise."""
    for name, table in (("train", _TRAIN), ("dev", _DEV), ("test", _TEST)):
        for frequency, table_rows, table_cols, angles in table:
            if frequency == frequency_hz and (table_rows, table_cols) == (rows, cols):
                if any(abs(angle - item) < 1e-6 for item in angles):
                    return name
    raise ValueError(f"configuration is outside Task 3(a): {frequency_hz}, {rows}x{cols}, {angle}")


def task3a_split_query(query):
    rows, cols = geometry(query)
    return task3a_split(query["frequency_hz"], rows, cols, query["angle"])


_DATASET_FOLDER = {
    (1.8 * _GHZ, 2, 2): "freq_1.8GHz_4TR_1beams_pattern_tr38901",
    (1.8 * _GHZ, 2, 4): "freq_1.8GHz_8TR_1beams_pattern_tr38901",
    (1.8 * _GHZ, 4, 4): "freq_1.8GHz_16TR_1beams_pattern_tr38901",
    (2.6 * _GHZ, 4, 8): "freq_2.6GHz_32TR_1beams_pattern_tr38901",
    (2.6 * _GHZ, 8, 8): "freq_2.6GHz_64TR_1beams_pattern_tr38901",
    (3.5 * _GHZ, 8, 8): "freq_3.5GHz_64TR_1beams_pattern_tr38901",
    (4.9 * _GHZ, 8, 8): "freq_4.9GHz_64TR_1beams_pattern_tr38901",
    (4.9 * _GHZ, 8, 16): "freq_4.9GHz_128TR_1beams_pattern_tr38901",
    (6.7 * _GHZ, 8, 8): "freq_6.7GHz_64TR_8beams_pattern_tr38901",
    (6.7 * _GHZ, 8, 16): "freq_6.7GHz_128TR_1beams_pattern_tr38901",
    (6.7 * _GHZ, 16, 16): "freq_6.7GHz_256TR_16beams_pattern_tr38901",
    (6.7 * _GHZ, 16, 32): "freq_6.7GHz_512TR_1beams_pattern_tr38901",
    (6.7 * _GHZ, 32, 32): "freq_6.7GHz_1024TR_64beams_pattern_tr38901",
}


def dataset_configs():
    configs = []
    for split, table in (("train", _TRAIN), ("dev", _DEV), ("test", _TEST)):
        for frequency, rows, cols, angles in table:
            folder = _DATASET_FOLDER[(frequency, rows, cols)]
            for angle in angles:
                configs.append({
                    "split": split, "frequency_hz": frequency, "rows": rows, "cols": cols,
                    "angle": angle, "folder": folder,
                })
    return configs


def task3a_records(dataset_root):
    """One record per scene for every Task 3(a) configuration."""
    import re
    from pathlib import Path
    root = Path(dataset_root)
    scenes = sorted(
        (path.name for path in (root / "height_maps").iterdir()
         if path.is_dir() and path.name.startswith("u") and path.name[1:].isdigit()),
        key=lambda name: int(name[1:]))
    if len(scenes) != 800:
        raise RuntimeError(f"Task 3(a) requires 800 scenes, found {len(scenes)}")
    for scene in scenes:
        height = root / "height_maps" / scene / f"{scene}_height_matrix.npy"
        if not height.is_file():
            raise FileNotFoundError(height)
    pattern = re.compile(r"beam_(\d+)_angle_([+-]?\d+(?:\.\d+)?)_matrix\.npy$")
    records = {"train": [], "dev": [], "test": []}
    for config in dataset_configs():
        folder = config["folder"]
        beam = None
        for path in (root / "beam_maps" / folder / "u0").glob("beam_*_matrix.npy"):
            match = pattern.search(path.name)
            if match and abs(float(match.group(2)) - config["angle"]) < 1e-6:
                beam = int(match.group(1))
                break
        if beam is None:
            raise FileNotFoundError(f"no beam file for {config}")
        radio = root / "radiomaps" / f"{folder}_beam{beam:02d}"
        radio_scenes = {path.name.split("_", 1)[0] for path in radio.glob("u*_labeled_radiomap.npy")}
        if radio_scenes != set(scenes):
            raise RuntimeError(f"{radio} does not contain exactly the 800 scenes")
        rows, cols, angle = config["rows"], config["cols"], config["angle"]
        beam_path = f"beam_maps/{folder}/u0/beam_{beam:02d}_angle_{angle:.1f}_matrix.npy"
        if not (root / beam_path).is_file():
            raise FileNotFoundError(root / beam_path)
        query_base = {
            "rows": rows, "cols": cols, "angle": angle,
            "frequency_hz": config["frequency_hz"], "beam": beam_path,
            "beam_index": beam, "split": config["split"], "group": "task3a",
        }
        if rows == cols:
            query_base["array"] = rows
        for scene in scenes:
            query = dict(query_base)
            query["scene"] = scene
            query["height"] = f"height_maps/{scene}/{scene}_height_matrix.npy"
            if task3a_split_query(query) != config["split"]:
                raise RuntimeError(f"record split disagrees with the 3(a) table: {query}")
            records[config["split"]].append({
                "query": query,
                "supervision": {"target": f"radiomaps/{folder}_beam{beam:02d}/{scene}_labeled_radiomap.npy"},
            })
    expected = {"train": 54400, "dev": 7200, "test": 16800}
    for name, count in expected.items():
        found = {record["query"]["scene"] for record in records[name]}
        if len(records[name]) != count or found != set(scenes):
            raise RuntimeError(f"{name} has {len(records[name])} records over {len(found)} scenes")
    return records


def write_task3a_manifests(dataset_root, output_dir):
    import json
    from pathlib import Path
    records = task3a_records(dataset_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written = {}
    for name in ("train", "dev", "test"):
        path = output / f"{name}.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(records[name], handle)
        written[name] = path
    return written
