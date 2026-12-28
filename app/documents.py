"""Opens an upload (PDF or image) and returns its pages as pictures."""

import io
import re
from collections.abc import Iterator
from typing import Protocol

import pypdfium2 as pdfium
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

from app.detector import Box

IMAGE_FORMATS = ("PNG", "JPEG", "TIFF", "BMP", "WEBP")

# Pillow reports a damaged image with one of these.
DAMAGED = (OSError, SyntaxError, ValueError)

# 150 dots per inch is enough for the model and still sharp on the screen.
PDF_DPI = 150
PDF_MAX_EDGE = 2400

# PDFium writes one of these characters where a word is split at the end of a line.
PDF_HYPHENS = "\ufffe\x02"


class UnsupportedFile(Exception):
    """The file is not a PDF and not one of the image formats."""


class UnreadableFile(Exception):
    """The type is right, but the file is damaged, locked or too large to open."""


class Page(Protocol):
    @property
    def image(self) -> Image.Image: ...

    def text(self, box: Box) -> str | None:
        """Text inside a box, or None if the page has no text (a photo or scan)."""


class Document(Protocol):
    page_count: int

    def pages(self, limit: int) -> Iterator[Page]: ...

    def close(self) -> None: ...


def open_document(data: bytes, max_megapixels: int) -> Document:
    """The content decides, not the file name: names can be wrong."""
    if b"%PDF-" in data[:1024]:
        return PdfDocument(data)
    return ImageDocument(data, max_megapixels)


# ── Images ───────────────────────────────────────────────────────────────────


class ImagePage:
    def __init__(self, image: Image.Image) -> None:
        self.image = image

    def text(self, box: Box) -> str | None:  # noqa: ARG002
        return None


class ImageDocument:
    def __init__(self, data: bytes, max_megapixels: int) -> None:
        try:
            self._file = Image.open(io.BytesIO(data), formats=IMAGE_FORMATS)
        except UnidentifiedImageError as error:
            raise UnsupportedFile(
                f"This is not a PDF and not an image ({', '.join(IMAGE_FORMATS)})."
            ) from error
        except (*DAMAGED, Image.DecompressionBombError) as error:
            raise UnreadableFile("The image is damaged or far too large.") from error
        self._max_pixels = max_megapixels * 1_000_000
        # A TIFF file can contain several pages.
        self.page_count = (
            getattr(self._file, "n_frames", 1) if self._file.format == "TIFF" else 1
        )

    def pages(self, limit: int) -> Iterator[Page]:
        frames = ImageSequence.Iterator(self._file)
        for _, frame in zip(range(min(limit, self.page_count)), frames, strict=False):
            # The size is known before the pixels are unpacked. A tiny file can
            # contain a huge picture and fill the memory.
            if frame.width * frame.height > self._max_pixels:
                raise UnreadableFile(
                    f"The image has {frame.width} x {frame.height} pixels. The limit "
                    f"is {self._max_pixels // 1_000_000} megapixels."
                )
            try:
                yield ImagePage(clean_image(frame))
            except DAMAGED as error:
                raise UnreadableFile("The image is damaged.") from error

    def close(self) -> None:
        self._file.close()


def clean_image(image: Image.Image) -> Image.Image:
    """Make the picture look like it does in an image viewer, as plain RGB."""
    # Phones save photos sideways and write the rotation next to the pixels.
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I;16"):
        # 16-bit scans: 0..65535 becomes 0..255.
        image = image.convert("I").point(lambda value: value / 257).convert("L")
    if image.has_transparency_data:
        # Without a white sheet behind it, a transparent page becomes black.
        image = image.convert("RGBA")
        sheet = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(sheet, image)
    return image.convert("RGB")


# ── PDF ──────────────────────────────────────────────────────────────────────


class PdfPage:
    def __init__(self, page: pdfium.PdfPage) -> None:
        width, height = page.get_size()
        scale = min(PDF_DPI / 72, PDF_MAX_EDGE / max(width, height))
        bitmap = page.render(scale=scale)
        self.image = bitmap.to_pil().convert("RGB")
        self._position = bitmap.get_posconv(page)
        self._text = page.get_textpage()

    def text(self, box: Box) -> str | None:
        if self._text.count_chars() == 0:
            return None
        # PDF points start at the bottom left, and the page can be rotated.
        ax, ay = self._position.to_page(round(box.x1), round(box.y1))
        bx, by = self._position.to_page(round(box.x2), round(box.y2))
        found: str = self._text.get_text_bounded(
            left=min(ax, bx), bottom=min(ay, by), right=max(ax, bx), top=max(ay, by)
        )
        return clean_text(found)


def clean_text(text: str) -> str:
    # "posi-" at the end of a line and "tive" on the next become "positive".
    # At the end of the box the rest of the word is missing, so the "-" stays.
    text = re.sub(f"[{PDF_HYPHENS}]\\s*$", "-", text)
    text = re.sub(f"[{PDF_HYPHENS}][\\r\\n]*", "", text)
    # Word saves its bullet as a character that only its own font can show.
    text = text.replace("\uf0b7", "\u2022")
    # PDFs often end each line with a space.
    return "\n".join(line.strip() for line in text.splitlines()).strip()


class PdfDocument:
    def __init__(self, data: bytes) -> None:
        try:
            self._pdf = pdfium.PdfDocument(data)
            self.page_count = len(self._pdf)
        except pdfium.PdfiumError as error:
            if "password" in str(error).lower():
                raise UnreadableFile("The PDF is protected with a password.") from error
            raise UnreadableFile("The PDF is damaged.") from error
        if self.page_count == 0:
            raise UnreadableFile("The PDF has no pages.")

    def pages(self, limit: int) -> Iterator[Page]:
        for number in range(min(limit, self.page_count)):
            try:
                yield PdfPage(self._pdf[number])
            except pdfium.PdfiumError as error:
                raise UnreadableFile(f"Page {number + 1} is damaged.") from error

    def close(self) -> None:
        self._pdf.close()
