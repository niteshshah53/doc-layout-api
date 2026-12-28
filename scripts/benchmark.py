"""Measure accuracy and speed on human-labelled pages from DocLayNet.

    uv run --group benchmark python -m scripts.benchmark detect models/heron.onnx
    uv run --group benchmark python -m scripts.benchmark speed models/heron.onnx
    uv run --group benchmark python -m scripts.benchmark score

"detect" runs the model on every page and saves all boxes. "score" compares the
saved boxes with the human labels. The README explains where the pages come from.
"""

import argparse
import contextlib
import io
import itertools
import json
import statistics
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from app.detector import Box, Detection, Detector
from app.layout import iou, remove_duplicates

FOLDER = Path("data/benchmark")
PAGES = FOLDER / "raw/doclaynet-test-00001.parquet"
RESULTS = Path("docs/benchmark.json")

# DocLayNet has these 11 classes, numbered from 1. The model knows 6 more
# (for example "Code"). They have no labels here, so they are not counted.
CLASSES = (
    "Caption",
    "Footnote",
    "Formula",
    "List-item",
    "Page-footer",
    "Page-header",
    "Picture",
    "Section-header",
    "Table",
    "Text",
    "Title",
)
SERVICE_SCORE = 0.5  # the standard value in app/config.py


def read_pages(columns: list[str]) -> Iterator[dict[str, Any]]:
    for batch in pq.ParquetFile(PAGES).iter_batches(50, columns=columns):
        yield from batch.to_pylist()


def open_image(row: dict[str, Any]) -> Image.Image:
    return Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")


def detect(weights: Path) -> None:
    # Average precision also needs the uncertain boxes.
    detector = Detector(weights, min_score=0.01)
    pages = {
        row["metadata"]["image_id"]: [
            [item.label, round(item.score, 4), *to_xywh(item)]
            for item in detector.detect(open_image(row))
        ]
        for row in read_pages(["image", "metadata"])
    }
    (FOLDER / f"boxes-{weights.stem}.json").write_text(json.dumps(pages))


def speed(weights: Path) -> None:
    """Time for one page. Close other programs first."""
    detector = Detector(weights, min_score=SERVICE_SCORE)
    images = [open_image(row) for row in itertools.islice(read_pages(["image"]), 110)]
    times = []
    for image in images:
        start = time.perf_counter()
        detector.detect(image)
        times.append((time.perf_counter() - start) * 1000)
    result = {
        "file_mb": round(weights.stat().st_size / 1e6),
        # The first ten pages are only for warming up.
        "median_ms": round(statistics.median(times[10:])),
    }
    print(weights.stem, result)
    (FOLDER / f"speed-{weights.stem}.json").write_text(json.dumps(result))


def to_xywh(item: Detection) -> list[float]:
    box = item.box
    values = (box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1)
    return [round(value, 2) for value in values]


def score() -> None:
    truth = load_truth()
    results = {}
    for file in sorted(FOLDER.glob("boxes-*.json")):
        name = file.stem.removeprefix("boxes-")
        pages = json.loads(file.read_text())
        results[name] = {
            **average_precision(truth, pages),
            "at_service_score": precision_and_recall(truth, pages),
            **json.loads((FOLDER / f"speed-{name}.json").read_text()),
        }
    summary = {
        "dataset": "DocLayNet v1.1, test, file 2 of 2",
        "pages": len(truth.imgs),
        "regions": len(truth.anns),
        "models": results,
    }
    RESULTS.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def load_truth() -> COCO:
    images, annotations = [], []
    for row in read_pages(["bboxes", "category_id", "metadata"]):
        image_id = row["metadata"]["image_id"]
        images.append({"id": image_id, "width": 1025, "height": 1025})
        for box, category in zip(row["bboxes"], row["category_id"], strict=True):
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": category,
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
    truth = COCO()
    names = [{"id": number, "name": name} for number, name in enumerate(CLASSES, 1)]
    truth.dataset = {"images": images, "annotations": annotations, "categories": names}
    with contextlib.redirect_stdout(io.StringIO()):
        truth.createIndex()
    return truth


def average_precision(truth: COCO, pages: dict[str, list]) -> dict[str, Any]:
    """The usual COCO numbers: mAP is the mean over 10 strictness levels."""
    predictions = [
        {
            "image_id": int(image_id),
            "category_id": CLASSES.index(label) + 1,
            "bbox": box,
            "score": certainty,
        }
        for image_id, regions in pages.items()
        for label, certainty, *box in regions
        if label in CLASSES
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        evaluation = COCOeval(truth, truth.loadRes(predictions), "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    # precision[strictness, recall, class, all sizes, up to 100 regions]
    precision = evaluation.eval["precision"][:, :, :, 0, -1]
    return {
        "map": round(float(evaluation.stats[0]), 3),
        "map_50": round(float(evaluation.stats[1]), 3),
        "map_per_class": {
            name: round(float(precision[:, :, index].mean()), 3)
            for index, name in enumerate(CLASSES)
        },
    }


def precision_and_recall(truth: COCO, pages: dict[str, list]) -> dict[str, float]:
    """What a user sees: only boxes with a score of at least 0.5, no duplicates.

    A box is right if the label is correct and it overlaps a human box by half.
    """
    right = shown = 0
    for image_id, regions in pages.items():
        detections = remove_duplicates(
            [
                Detection(label, certainty, Box(x, y, x + width, y + height))
                for label, certainty, x, y, width, height in regions
                if certainty >= SERVICE_SCORE and label in CLASSES
            ]
        )
        shown += len(detections)
        open_boxes = [
            (CLASSES[item["category_id"] - 1], from_xywh(item["bbox"]))
            for item in truth.imgToAnns[int(image_id)]
        ]
        for detection in detections:
            same_label = [item for item in open_boxes if item[0] == detection.label]
            best = max(
                same_label, key=lambda item: iou(item[1], detection.box), default=None
            )
            if best and iou(best[1], detection.box) >= 0.5:
                open_boxes.remove(best)
                right += 1
    return {
        "precision": round(right / shown, 3),
        "recall": round(right / len(truth.anns), 3),
    }


def from_xywh(values: list[float]) -> Box:
    x, y, width, height = values
    return Box(x, y, x + width, y + height)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("detect", "speed"):
        commands.add_parser(name).add_argument("weights", type=Path)
    commands.add_parser("score")
    arguments = parser.parse_args()
    if arguments.command == "detect":
        detect(arguments.weights)
    elif arguments.command == "speed":
        speed(arguments.weights)
    else:
        score()
