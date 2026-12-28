"""The complete way of one document: open, detect, clean, sort, add text."""

import base64
import io
import threading
import time
from typing import Protocol

from PIL import Image

from app.config import Settings
from app.detector import Detection
from app.documents import Page, open_document
from app.layout import reading_order, remove_duplicates
from app.markdown import to_markdown
from app.schemas import Block, BlockBox, DocumentResult, PageResult


class Busy(Exception):
    """Another document is being analysed and the waiting time is over."""


class LayoutModel(Protocol):
    def detect(self, image: Image.Image) -> list[Detection]: ...


class Analyzer:
    def __init__(self, model: LayoutModel, settings: Settings) -> None:
        self._model = model
        self._settings = settings
        # One document at a time: PDFium must not be used by two threads, and the
        # model already uses all processor cores for a single page.
        self._lock = threading.Lock()

    def analyze(self, data: bytes, with_images: bool) -> DocumentResult:
        if not self._lock.acquire(timeout=self._settings.max_wait_seconds):
            raise Busy
        try:
            document = open_document(data, self._settings.max_megapixels)
            try:
                pages = [
                    self._analyze_page(page, number, with_images)
                    for number, page in enumerate(
                        document.pages(self._settings.max_pages), start=1
                    )
                ]
            finally:
                document.close()
        finally:
            self._lock.release()
        return DocumentResult(
            page_count=document.page_count, pages=pages, markdown=to_markdown(pages)
        )

    def _analyze_page(self, page: Page, number: int, with_images: bool) -> PageResult:
        image = page.image
        start = time.perf_counter()
        detections = self._model.detect(image)
        detection_ms = (time.perf_counter() - start) * 1000

        blocks = [
            to_block(item, page.text(item.box))
            for item in reading_order(remove_duplicates(detections), image.width)
        ]
        return PageResult(
            number=number,
            width=image.width,
            height=image.height,
            has_text=any(block.text for block in blocks),
            detection_ms=round(detection_ms, 1),
            image=to_data_url(image) if with_images else None,
            blocks=blocks,
        )


def to_block(item: Detection, text: str | None) -> Block:
    box = item.box
    return Block(
        label=item.label,
        score=round(item.score, 4),
        box=BlockBox(
            x1=round(box.x1, 1),
            y1=round(box.y1, 1),
            x2=round(box.x2, 1),
            y2=round(box.y2, 1),
        ),
        text=None if item.label == "Picture" else text or None,
    )


def to_data_url(image: Image.Image) -> str:
    """The browser shows exactly the picture that the model saw."""
    buffer = io.BytesIO()
    image.save(buffer, "WEBP", quality=80, method=2)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()
