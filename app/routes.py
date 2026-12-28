"""The HTTP side: read the upload, call the analyzer, translate the errors."""

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from app import VERSION
from app.analyzer import Analyzer, Busy
from app.documents import UnreadableFile, UnsupportedFile
from app.schemas import DocumentResult, Health, Problem

router = APIRouter(prefix="/api/v1")


@router.get("/health")
async def health(request: Request) -> Health:
    """The app only starts with a working model, so an answer means "ready"."""
    settings = request.app.state.settings
    return Health(
        status="ok",
        version=VERSION,
        max_file_mb=settings.max_file_mb,
        max_pages=settings.max_pages,
    )


# "def" and not "async def": FastAPI then runs the slow work in a second thread,
# and the server can answer other requests at the same time.
@router.post(
    "/analyze",
    responses={
        413: {"model": Problem, "description": "The file is too large"},
        415: {"model": Problem, "description": "Not a PDF and not an image"},
        422: {"model": Problem, "description": "The file is damaged or locked"},
        503: {"model": Problem, "description": "Busy, try again"},
    },
)
def analyze(
    request: Request,
    file: Annotated[UploadFile, File(description="PDF, PNG, JPEG, TIFF, BMP or WebP")],
    images: Annotated[bool, Query(description="Send the page pictures too")] = True,
) -> DocumentResult:
    """Find the parts of every page and return them in reading order."""
    analyzer: Analyzer = request.app.state.analyzer
    limit: int = request.app.state.settings.max_file_mb
    if (file.size or 0) > limit * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {limit} MB.")
    try:
        return analyzer.analyze(file.file.read(), with_images=images)
    except UnsupportedFile as error:
        raise HTTPException(415, str(error)) from error
    except UnreadableFile as error:
        raise HTTPException(422, str(error)) from error
    except Busy as error:
        raise HTTPException(
            503,
            "The server is busy with another document. Please try again.",
            headers={"Retry-After": "10"},
        ) from error
