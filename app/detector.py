"""Runs the layout model: image in, labelled boxes out."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from PIL import Image

# The model always sees a picture of this size.
INPUT_SIZE = 640

# The order is fixed by the model (docling-layout-heron).
LABELS = (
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
    "Document Index",
    "Code",
    "Checkbox-Selected",
    "Checkbox-Unselected",
    "Form",
    "Key-Value Region",
)


@dataclass(frozen=True)
class Box:
    """A rectangle in image pixels. (x1, y1) is the top left corner."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def overlap(self, other: "Box") -> float:
        """Area that both boxes cover."""
        return Box(
            max(self.x1, other.x1),
            max(self.y1, other.y1),
            min(self.x2, other.x2),
            min(self.y2, other.y2),
        ).area


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: Box


class Detector:
    def __init__(self, weights: Path, min_score: float) -> None:
        if not weights.is_file():
            raise FileNotFoundError(
                f"No model at {weights}. Create it with: "
                "uv run --group export python scripts/export_model.py"
            )
        self._session = ort.InferenceSession(
            str(weights), providers=["CPUExecutionProvider"]
        )
        self._min_score = min_score

    def detect(self, image: Image.Image) -> list[Detection]:
        logits, boxes = self._session.run(None, {"pixel_values": to_tensor(image)})
        return decode(logits[0], boxes[0], image.size, self._min_score)


def to_tensor(image: Image.Image) -> NDArray[np.float32]:
    """Resize once, directly to the size of the model, and scale to 0..1."""
    small = image.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype=np.float32) / np.float32(255)
    return pixels.transpose(2, 0, 1)[None]  # height, width, colour -> 1, c, h, w


def decode(
    logits: NDArray[np.float32],
    boxes: NDArray[np.float32],
    image_size: tuple[int, int],
    min_score: float,
) -> list[Detection]:
    """Turn the raw model output into detections in image pixels.

    logits: one row per candidate, one column per class.
    boxes:  centre x, centre y, width, height, all between 0 and 1.
    """
    scores = 1 / (1 + np.exp(-logits))
    classes = scores.argmax(axis=1)
    best = scores.max(axis=1)
    width, height = image_size

    detections = []
    for index in np.flatnonzero(best >= min_score):
        cx, cy, w, h = (float(value) for value in boxes[index])
        box = Box(
            x1=max(0.0, (cx - w / 2) * width),
            y1=max(0.0, (cy - h / 2) * height),
            x2=min(float(width), (cx + w / 2) * width),
            y2=min(float(height), (cy + h / 2) * height),
        )
        label = LABELS[int(classes[index])]
        detections.append(Detection(label, float(best[index]), box))
    return sorted(detections, key=lambda detection: -detection.score)
