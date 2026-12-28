"""Uses the real model. Skipped if it was not exported yet."""

from pathlib import Path

import pytest

from app.analyzer import Analyzer
from app.config import Settings
from app.detector import Detector

WEIGHTS = Path("models/heron.onnx")
SAMPLE = Path("frontend/public/sample.pdf")


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="run scripts/export_model.py first")
def test_sample_report() -> None:
    analyzer = Analyzer(Detector(WEIGHTS, min_score=0.5), Settings())
    result = analyzer.analyze(SAMPLE.read_bytes(), with_images=False)
    labels = {block.label for page in result.pages for block in page.blocks}
    assert {"Section-header", "Text", "List-item", "Table", "Picture"} <= labels
