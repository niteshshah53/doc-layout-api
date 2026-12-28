import threading

import pypdfium2 as pdfium
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.config import Settings
from tests.conftest import image_bytes, pdf_bytes

URL = "/api/v1/analyze"


def test_health(client: TestClient) -> None:
    assert client.get("/api/v1/health").json() == {
        "status": "ok",
        "version": "2.0.0",
        "max_file_mb": 1,
        "max_pages": 2,
    }


def test_pdf_is_analysed_with_text(client: TestClient) -> None:
    files = {"file": ("report.pdf", pdf_bytes(["First page", "Second page"]))}
    result = client.post(URL, files=files).json()
    assert result["page_count"] == 2
    assert [page["number"] for page in result["pages"]] == [1, 2]
    assert result["pages"][0]["blocks"][0]["text"] == "First page"
    assert result["pages"][0]["image"].startswith("data:image/webp;base64,")
    assert result["markdown"] == "First page\n\nSecond page\n"


def test_long_pdf_says_how_many_pages_were_left_out(client: TestClient) -> None:
    files = {"file": ("long.pdf", pdf_bytes(["a", "b", "c"]))}
    result = client.post(URL, files=files).json()
    assert (result["page_count"], len(result["pages"])) == (3, 2)


def test_photo_has_no_text_and_images_are_optional(client: TestClient) -> None:
    files = {"file": ("photo.jpg", image_bytes(Image.new("RGB", (60, 80)), "JPEG"))}
    result = client.post(URL, files=files, params={"images": False}).json()
    (page,) = result["pages"]
    assert (page["width"], page["height"], page["image"]) == (60, 80, None)
    assert page["has_text"] is False
    assert page["blocks"][0]["text"] is None


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"hello", 415),
        (b"%PDF-1.7 nothing", 422),
        (bytes(1024 * 1024 + 1), 413),
    ],
)
def test_bad_files_get_a_clear_answer(
    client: TestClient, data: bytes, status: int
) -> None:
    # The name says PNG. Only the content counts.
    response = client.post(URL, files={"file": ("a.png", data, "image/png")})
    assert response.status_code == status
    assert response.json()["detail"]


def test_locked_pdf_is_explained(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(_: bytes) -> None:
        raise pdfium.PdfiumError(
            "Failed to load document (PDFium: Incorrect password error)."
        )

    monkeypatch.setattr(pdfium, "PdfDocument", locked)
    response = client.post(URL, files={"file": ("a.pdf", pdf_bytes(["x"]))})
    assert response.status_code == 422
    assert "password" in response.json()["detail"]


def test_health_answers_while_a_document_is_analysed(client: TestClient) -> None:
    analyzer = client.app.state.analyzer  # type: ignore[attr-defined]
    started, finish = threading.Event(), threading.Event()
    detect = analyzer._model.detect

    def slow(image: Image.Image) -> object:
        started.set()
        finish.wait(5)
        return detect(image)

    analyzer._model.detect = slow
    files = {"file": ("a.pdf", pdf_bytes(["x"]))}
    answers = []
    first = threading.Thread(
        target=lambda: answers.append(client.post(URL, files=files).status_code)
    )
    first.start()
    assert started.wait(5)
    try:
        assert client.get("/api/v1/health").status_code == 200
        # A second document waits a moment and is then told to come back.
        second = client.post(URL, files=files)
        assert second.status_code == 503
        assert second.headers["Retry-After"] == "10"
    finally:
        finish.set()
        first.join()
    assert answers == [200]
    # The lock is free again, also after an error.
    assert client.post(URL, files={"file": ("b", b"%PDF-bad")}).status_code == 422
    assert client.post(URL, files=files).status_code == 200


def test_app_does_not_start_without_a_model(tmp_path: object) -> None:
    app = main.create_app(Settings(weights=f"{tmp_path}/no.onnx"))
    with pytest.raises(FileNotFoundError), TestClient(app):
        pass
