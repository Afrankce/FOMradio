"""Render the report's eleven scenes from six aligned Test evaluations."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
import numpy as np


HERE = Path(__file__).resolve().parent
METHODS = ("ap_independent", "b_independent", "ap_ot", "ap_gradient_ot", "ap_beam", "radioflow_lite")
INK, MASK_COLOR = "#182634", "#D2D9DE"
LOS_COLOR, NLOS_COLOR = "#3F87A6", "#DB964E"
VISIBILITY = ListedColormap([MASK_COLOR, LOS_COLOR, NLOS_COLOR])
POWER = ScalarMappable(norm=Normalize(-170, -70), cmap=plt.get_cmap("viridis").with_extremes(bad=MASK_COLOR))
ERROR = ScalarMappable(norm=Normalize(0, 25), cmap=plt.get_cmap("magma").with_extremes(bad=MASK_COLOR))


def load_scenes(dataset, manifest, masks, evaluations):
    content = manifest.read_bytes()
    records = json.loads(content)
    selection = json.loads((HERE / "selection.json").read_bytes())
    if sha256(content).hexdigest() != selection["test_manifest_sha256"]:
        raise ValueError("The atlas requires the archived Test manifest ordering")
    with np.load(masks, allow_pickle=False) as bundle:
        if bundle["manifest_sha256"].item() != selection["test_manifest_sha256"]:
            raise ValueError("LoS masks differ from the atlas manifest")
        visibility = dict(zip(bundle["scenes"].tolist(), bundle["los"], strict=True))
    per_map = {}
    for method in METHODS:
        with (evaluations / method / "per_map.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        per_map[method] = {int(row["index"]): row for row in rows}
        if len(per_map[method]) != len(rows):
            raise ValueError(f"Duplicate Test metrics for {method}")

    scenes = []
    for page in selection["pages"]:
        cases = []
        height = np.load(dataset / records[page["queries"][0]["index"]]["query"]["height"], allow_pickle=False)
        coverage = float((height > 0).mean() * 100)
        for query in page["queries"]:
            index = query["index"]
            record = records[index]
            actual = record["query"]
            key = (page["scene"], query["rows"], query["cols"], query["angle"])
            if key != (actual["scene"], actual["rows"], actual["cols"], actual["angle"]):
                raise ValueError(f"Scene or antenna configuration mismatch at index {index}")
            truth_native = np.load(dataset / record["supervision"]["target"], allow_pickle=False)
            support = (truth_native > -300) & (truth_native < 0)
            los = visibility[page["scene"]]
            geometry = np.where(support, 1 + (~los).astype(np.uint8), 0)
            beam = np.load(dataset / actual["beam"], allow_pickle=False)
            row = dict(index=index, scene=page["scene"], rows=query["rows"], cols=query["cols"],
                       angle=query["angle"], building_coverage_pct=coverage,
                       los_pixels=int((support & los).sum()), nlos_pixels=int((support & ~los).sum()))
            predictions = {}
            gt = valid = None
            for method in METHODS:
                scores = per_map[method][index]
                identity = (scores["scene"], int(scores["rows"]), int(scores["cols"]), float(scores["angle"]))
                if identity != key or int(scores["frequency_hz"]) != 6_700_000_000:
                    raise ValueError(f"Metrics are misaligned for {method} at {index}")
                with np.load(evaluations / method / "examples" / f"{index:05d}.npz", allow_pickle=False) as saved:
                    if int(saved["index"]) != index:
                        raise ValueError(f"Prediction file is misaligned for {method} at {index}")
                    predicted = saved["prediction"]
                    if gt is None:
                        gt, valid = saved["gt"], saved["valid"]
                    else:
                        np.testing.assert_array_equal(valid, saved["valid"])
                        np.testing.assert_allclose(gt, saved["gt"], rtol=0, atol=.0005)
                for metric in ("mae_db", "los_mae_db", "nlos_mae_db"):
                    row[f"{method}_{metric}"] = float(scores[metric])
                if predicted.shape != gt.shape or not np.isfinite(predicted).all():
                    raise ValueError(f"Invalid prediction for {method} at {index}")
                np.testing.assert_allclose(np.abs(predicted[valid] - gt[valid]).mean(),
                                           row[f"{method}_mae_db"], atol=.005, rtol=0)
                predictions[method] = predicted
            cases.append(dict(row=row, display_gt=gt, display_valid=valid,
                              geometry=geometry, beam=beam, methods=predictions))
        scenes.append((page, cases))
    return scenes


@plt.rc_context({"font.family": "DejaVu Sans"})
def draw_scene_page(scene, cases, number, *, error_page):
    """Use shared column and row geometry for each power/error page pair."""
    width, pitch, side = 16.75, 1.91, 1.60
    height = 2.14 + pitch * len(cases)
    fig = plt.figure(figsize=(width, height))
    labels = ("LoS / NLoS", "Beam", "Ground truth", "AP + Matérn", "B + independent",
              "Pixel OT", "Gradient OT", "AP + Beam", "RadioFlow-Lite")
    left = 1.12
    kind = "Absolute error" if error_page else "Received power"
    fig.text(left / width, 1 - .25 / height, f'A.{number}  {scene["scene"]} · {scene["title"]} · {kind}',
             fontsize=19, weight="bold", color=INK, va="top")
    coverage = float(cases[0]["row"]["building_coverage_pct"])
    subtitle = f"U6G Task 3(a) · 6.7 GHz · seed 42 · {coverage:.2f}% building coverage"
    fig.text(left / width, 1 - .66 / height, subtitle, fontsize=10.5, color="#465B69", va="top")
    fig.text(.974, 1 - .28 / height, "2 / 2" if error_page else "1 / 2", fontsize=10.5,
             color="#465B69", ha="right", va="top")

    def tile(x, bottom, data, *, cmap, norm=None, vmin=None, vmax=None):
        ax = fig.add_axes([x / width, bottom / height, side / width, side / height])
        ax.imshow(data, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_axis_off()

    for i, item in enumerate(cases):
        row = item["row"]
        top = height - 1.25 - pitch * i
        bottom = top - side
        angle = float(row["angle"])
        angle_label = f"{angle:+g}°" if angle else "0°"
        fig.text((left - .10) / width, (bottom + side / 2) / height,
                 f"{row['rows']} × {row['cols']}\n{angle_label}",
                 fontsize=11.5, color=INK, va="center", ha="right")
        valid = item["display_valid"]
        truth = item["display_gt"]
        x = [left + j * (side + .10) for j in range(len(labels))]
        if i == 0:
            for j, label in enumerate(labels):
                fig.text((x[j] + side / 2) / width, (top + .055) / height, label,
                         fontsize=11.2, weight="semibold", color=INK, ha="center", va="bottom")
        tile(x[0], bottom, item["geometry"], cmap=VISIBILITY, vmin=0, vmax=2)
        tile(x[1], bottom, np.ma.masked_where(item["beam"] <= -300, item["beam"]),
             cmap=POWER.cmap, norm=POWER.norm)
        tile(x[2], bottom, np.ma.masked_where(~valid, truth), cmap=POWER.cmap, norm=POWER.norm)
        fig.text((x[0] + side / 2) / width, (bottom - .043) / height,
                 f"{int(row['los_pixels']):,} LoS\n{int(row['nlos_pixels']):,} NLoS",
                 ha="center", va="top", fontsize=8.7, color="#465B69", linespacing=1.08)
        for j, method in enumerate(METHODS, start=3):
            prediction = item["methods"][method]
            field = np.abs(prediction - truth) if error_page else prediction
            scale = ERROR if error_page else POWER
            tile(x[j], bottom, np.ma.masked_where(~valid, field), cmap=scale.cmap, norm=scale.norm)
            mae = float(row[f"{method}_mae_db"])
            los = float(row[f"{method}_los_mae_db"])
            nlos = float(row[f"{method}_nlos_mae_db"])
            fig.text((x[j] + side / 2) / width, (bottom - .043) / height,
                     f"MAE {mae:.2f} dB\nLoS {los:.2f}  ·  NLoS {nlos:.2f}",
                     fontsize=9.5, color=INK, ha="center", va="top", linespacing=1.08)
    bars = [(.32, POWER, [-170, -145, -120, -95, -70], "Received power (dB)")]
    if error_page:
        bars.append((.65, ERROR, [0, 5, 10, 15, 20, 25], "Absolute error (dB)"))
    for pos, scale, ticks, name in bars:
        bar = fig.colorbar(scale, cax=fig.add_axes([pos, .62 / height, .24, .074 / height]),
                           orientation="horizontal", ticks=ticks)
        bar.ax.tick_params(labelsize=8.5, length=2)
        bar.set_label(name, fontsize=9.5, labelpad=2)
    fig.legend(handles=[Patch(color=LOS_COLOR, label="LoS"), Patch(color=NLOS_COLOR, label="NLoS"),
                        Patch(color=MASK_COLOR, label="Excluded")],
               loc="lower left", bbox_to_anchor=(left / width, .43 / height), ncol=3,
               frameon=False, fontsize=8.7)
    fig.text(left / width, .13 / height,
             "Map MAE uses the 256 grid. LoS and NLoS MAE use native receivers. All scores are in dB.",
             fontsize=9, color="#465B69")
    return fig


def draw_atlas(scenes, out):
    with PdfPages(out) as pdf:
        for number, (scene, cases) in enumerate(scenes, 1):
            for error_page in (False, True):
                fig = draw_scene_page(scene, cases, number, error_page=error_page)
                pdf.savefig(fig, dpi=170)
                plt.close(fig)
            print(f"{scene['scene']}  {len(cases)} queries  2 pages", flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "manifest", "masks", "evaluations", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"pdf.fonttype": 42, "axes.unicode_minus": True})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scenes = load_scenes(args.dataset, args.manifest, args.masks, args.evaluations)
    draw_atlas(scenes, args.out)


if __name__ == "__main__":
    main()
