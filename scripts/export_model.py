"""Convert a layout model from PyTorch to ONNX.

The service only needs the ONNX file, so its image does not contain PyTorch.
The script also checks that both versions give the same answer.

    uv run --group export python scripts/export_model.py
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForObjectDetection

# The revision is fixed, so everybody gets exactly the same weights.
MODELS = {
    "heron": (
        "docling-project/docling-layout-heron",
        "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8",
    ),
    "egret-medium": (
        "docling-project/docling-layout-egret-medium",
        "77ede7cc7bed96d853c58f319734803d6ea2ea5c",
    ),
}
INPUT_SIZE = 640
MAX_DIFFERENCE = 1e-3


class RawOutputs(torch.nn.Module):
    """Return only the two outputs that the service needs."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(pixel_values=pixel_values)
        return output.logits, output.pred_boxes


def test_page() -> np.ndarray:
    """Draw a simple page with a title and some lines of text."""
    image = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), "white")
    draw = ImageDraw.Draw(image)
    draw.text((180, 40), "Annual Report 2026", fill="black", font_size=30)
    for line in range(12):
        text = "The number of orders was higher than in the year before."
        draw.text((60, 120 + 18 * line), text, fill="black", font_size=15)
    pixels = np.asarray(image, dtype=np.float32) / 255
    return pixels.transpose(2, 0, 1)[None]


def to_scores(logits: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-logits))


def compare(name: str, expected: list[np.ndarray], actual: list[np.ndarray]) -> None:
    """Stop if a confident PyTorch detection is missing in the ONNX output.

    The model returns 300 candidates, sorted by an internal score. Rounding can
    swap two candidates, so each one is compared with its nearest partner.
    """
    scores, boxes = to_scores(expected[0]), expected[1]
    actual_scores, actual_boxes = to_scores(actual[0]), actual[1]
    confident = np.flatnonzero(scores.max(axis=1) > 0.5)
    if len(confident) == 0:
        raise SystemExit("The test page has no detections, so nothing was compared")
    difference = 0.0
    for index in confident:
        score_gap = np.abs(actual_scores - scores[index]).max(axis=1)
        box_gap = np.abs(actual_boxes - boxes[index]).max(axis=1)
        difference = max(difference, float(np.maximum(score_gap, box_gap).min()))
    print(f"{name}: {len(confident)} detections, largest difference {difference:.6f}")
    if difference > MAX_DIFFERENCE:
        raise SystemExit("ONNX and PyTorch give different answers")


def export(name: str, folder: Path) -> Path:
    repository, revision = MODELS[name]
    model = AutoModelForObjectDetection.from_pretrained(repository, revision=revision)
    wrapped = RawOutputs(model.eval())
    path = folder / f"{name}.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE)
    page = test_page()
    with torch.inference_mode():
        # First the PyTorch answer: the export changes the model in memory.
        expected = [output.numpy()[0] for output in wrapped(torch.from_numpy(page))]
        torch.onnx.export(
            wrapped,
            (example,),
            str(path),
            input_names=["pixel_values"],
            output_names=["logits", "boxes"],
            opset_version=17,
            dynamo=False,
        )

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = [output[0] for output in session.run(None, {"pixel_values": page})]
    compare(name, expected, actual)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="heron", choices=MODELS)
    parser.add_argument("--output", type=Path, default=Path("models"))
    arguments = parser.parse_args()
    print(export(arguments.name, arguments.output))
