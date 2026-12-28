import pytest
from PIL import Image

from app.detector import Box
from app.documents import UnreadableFile, UnsupportedFile, clean_text, open_document
from tests.conftest import image_bytes, pdf_bytes


def only_page(data: bytes) -> Image.Image:
    document = open_document(data, max_megapixels=50)
    return next(iter(document.pages(limit=1))).image


def test_photo_is_turned_the_way_the_phone_was_held() -> None:
    # Stored sideways: the red top of the picture is on the left.
    stored = Image.new("RGB", (200, 100), "white")
    stored.paste("red", (0, 0, 50, 100))
    exif = Image.Exif()
    exif[274] = 6  # "turn 90 degrees clockwise"
    image = only_page(image_bytes(stored, "PNG", exif=exif))
    assert image.size == (100, 200)
    assert image.getpixel((50, 10)) == (255, 0, 0)
    assert image.getpixel((50, 190)) == (255, 255, 255)


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_transparent_page_gets_a_white_background(mode: str) -> None:
    image = Image.new("RGBA", (20, 20), (0, 0, 0, 0)).convert(mode)
    options = {"transparency": image.getpixel((0, 0))} if mode == "P" else {}
    assert only_page(image_bytes(image, **options)).getpixel((5, 5)) == (255,) * 3


def test_16_bit_scan_keeps_its_grey_values() -> None:
    scan = Image.new("I;16", (10, 10), 32768)
    value = only_page(image_bytes(scan)).getpixel((5, 5))
    assert value == pytest.approx((127, 127, 127), abs=1)


def test_every_page_of_a_tiff_is_read() -> None:
    pages = [Image.new("RGB", (30, 40), colour) for colour in ("red", "blue")]
    data = image_bytes(pages[0], "TIFF", save_all=True, append_images=pages[1:])
    document = open_document(data, max_megapixels=50)
    colours = [page.image.getpixel((1, 1)) for page in document.pages(limit=9)]
    assert document.page_count == 2
    assert colours == [(255, 0, 0), (0, 0, 255)]


def test_huge_picture_is_refused_before_it_fills_the_memory() -> None:
    data = image_bytes(Image.new("1", (8000, 8000)))
    assert len(data) < 20_000
    with pytest.raises(UnreadableFile, match="50 megapixels"):
        only_page(data)


def test_half_uploaded_image_is_reported() -> None:
    data = image_bytes(Image.effect_noise((300, 300), 50), "JPEG")
    with pytest.raises(UnreadableFile, match="damaged"):
        only_page(data[: len(data) // 2])


def test_other_files_are_refused() -> None:
    for data in (b"", b"hello", b"PK\x03\x04 a zip file"):
        with pytest.raises(UnsupportedFile):
            open_document(data, max_megapixels=50)


def test_damaged_pdf_is_reported() -> None:
    with pytest.raises(UnreadableFile, match="damaged"):
        open_document(b"%PDF-1.7 and nothing else", max_megapixels=50)


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_pdf_text_is_found_where_the_picture_shows_it(rotate: int) -> None:
    document = open_document(pdf_bytes(["Hello"], rotate), max_megapixels=50)
    page = next(iter(document.pages(limit=1)))
    # The dark pixels show where the word is on the picture.
    dark = page.image.convert("L").point(lambda value: 255 * (value < 128)).getbbox()
    assert dark is not None
    x1, y1, x2, y2 = dark
    assert page.text(Box(x1 - 5, y1 - 5, x2 + 5, y2 + 5)) == "Hello"
    opposite = Box(
        page.image.width - x2,
        page.image.height - y2,
        page.image.width - x1,
        page.image.height - y1,
    )
    assert page.text(opposite) == ""


def test_split_words_are_joined() -> None:
    assert clean_text("a posi\x02tive \r\nand nega\ufffe\r\ntive \uf0b7 infra\x02") == (
        "a positive\nand negative \u2022 infra-"
    )
