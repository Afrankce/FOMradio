"""Join the report and enlarged scene pages, checking the archived scene order."""

import argparse
import json
from pathlib import Path
import re

import fitz


HERE = Path(__file__).resolve().parent
SELECTION = HERE / "selection.json"
METHOD_LABELS = ("AP + Matérn", "B + independent", "Pixel OT", "Gradient OT", "AP + Beam", "RadioFlow-Lite")
CHINESE_TITLES = {
    "Cross-array": "跨阵列",
    "Cross-angle": "跨角度",
    "Sparse building coverage": "低建筑覆盖率",
    "Medium building coverage": "中建筑覆盖率",
    "Dense building coverage": "高建筑覆盖率",
}


def read_json(path):
    return json.loads(path.read_bytes())


def verify_atlas(atlas, scenes):
    if len(atlas) != 2 * len(scenes):
        raise ValueError("Expected two enlarged pages for each scene")
    for number, scene in enumerate(scenes, 1):
        for view, expected in enumerate(("Received power", "Absolute error")):
            page = atlas[2 * (number - 1) + view]
            text = page.get_text()
            if f"A.{number}  {scene['scene']} · {scene['title']} · {expected}" not in text:
                raise ValueError(f"Unexpected scene page identity: {scene['scene']}, {expected}")
            if any(label not in text for label in (*METHOD_LABELS, "LoS / NLoS", "Ground truth")):
                raise ValueError(f"Missing method or reference panel on {scene['scene']}")
            areas = [fitz.Rect(image["bbox"]) for image in page.get_image_info()]
            tiles = [area for area in areas if area.width >= 110 and area.height >= 110]
            rows = len(scene["indices"])
            score_labels = re.findall(r"\bMAE\s+\d+\.\d{2}\s+dB", text)
            if len(tiles) != rows * 9 or len(score_labels) != rows * 6 or page.rect.width <= page.rect.height:
                raise ValueError(f"Unexpected panels or score coverage for {scene['scene']}, {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "atlas", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    data = read_json(HERE.parent / "results/report_data.json")
    old = read_json(SELECTION)
    scenes = data["visual_scenes"]
    expected = [dict(scene=page["scene"], title=page["title"],
                     indices=[query["index"] for query in page["queries"]]) for page in old["pages"]]
    if scenes != expected or sum(len(scene["indices"]) for scene in scenes) != 51:
        raise ValueError("Figure pages differ from the original selection")
    if data["visual_power_range_db"] != [-170, -70] or data["visual_error_range_db"] != [0, 25]:
        raise ValueError("The preceding PDF's color scales must be preserved")

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_suffix(".staged.pdf")
    with fitz.open(args.body) as report, fitz.open(args.atlas) as atlas:
        verify_atlas(atlas, scenes)
        page_count = len(report)
        bookmarks = report.get_toc()
        report.insert_pdf(atlas)
        bookmarks.append([1, "附录 A  场景可视化", page_count + 1])
        for number, scene in enumerate(scenes, 1):
            first = page_count + 2 * number - 1
            name = f"A.{number}  {scene['scene']}  {CHINESE_TITLES[scene['title']]}"
            bookmarks.extend(([2, name, first], [3, "预测功率", first], [3, "绝对误差", first + 1]))
        report.set_toc(bookmarks)
        for page in list(report)[:page_count]:
            targets = {tuple(rect) for query in ("附录 A", "附录A") for rect in page.search_for(query)}
            for rect in targets:
                page.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(rect), "page": page_count})
        report.save(staged, garbage=3, deflate=True)
    with fitz.open(staged) as merged:
        if len(merged) != page_count + 22 or merged[page_count].rect.width < 1100:
            raise ValueError("Wrong page count or size after assembling the report")
        if sum(title.startswith("A.") for _, title, _ in merged.get_toc()) != 11:
            raise ValueError("Missing scene bookmarks after assembling the report")
    staged.replace(out)
    print(f"{out} · {page_count} report pages + 22 enlarged scene pages")


if __name__ == "__main__":
    main()
