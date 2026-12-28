from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.detector import LABELS, Box, Detector, decode, to_tensor


def test_missing_model_stops_the_start_with_a_helpful_message() -> None:
    with pytest.raises(FileNotFoundError, match=r"export_model\.py"):
        Detector(Path("nothing.onnx"), min_score=0.5)


def test_tensor_has_the_shape_and_range_the_model_expects() -> None:
    tensor = to_tensor(Image.new("RGB", (3000, 1), (255, 0, 0)))
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor[0, 0].min() == 1  # red
    assert tensor[0, 1:].max() == 0  # no green and no blue


def test_decode_returns_pixels_of_the_original_image() -> None:
    logits = np.full((2, len(LABELS)), -5, dtype=np.float32)
    logits[0, LABELS.index("Table")] = 3
    boxes = np.array([[0.5, 0.25, 0.4, 0.1], [0.5, 0.5, 1, 1]], dtype=np.float32)
    (found,) = decode(logits, boxes, (1000, 2000), min_score=0.5)
    assert found.label == "Table"
    assert found.score == pytest.approx(0.9526, abs=1e-4)
    box = found.box
    assert (box.x1, box.y1, box.x2, box.y2) == pytest.approx((300, 400, 700, 600))


def test_boxes_never_leave_the_page() -> None:
    logits = np.full((1, len(LABELS)), 5, dtype=np.float32)
    boxes = np.array([[0.0, 1.0, 0.5, 0.5]], dtype=np.float32)
    (found,) = decode(logits, boxes, (100, 100), min_score=0.5)
    assert found.box == Box(0, 75, 25, 100)
