"""The shape of the answers. FastAPI also builds the page /docs from it."""

from pydantic import BaseModel, Field


class BlockBox(BaseModel):
    """Pixels in the page image. (x1, y1) is the top left corner."""

    x1: float
    y1: float
    x2: float
    y2: float


class Block(BaseModel):
    label: str = Field(examples=["Title", "Text", "Table"])
    score: float = Field(ge=0, le=1, description="How sure the model is")
    box: BlockBox
    text: str | None = Field(description="Text from the PDF. Empty for pictures.")


class PageResult(BaseModel):
    number: int = Field(description="Page number, starting at 1")
    width: int
    height: int
    has_text: bool = Field(description="False for photos and scans")
    detection_ms: float = Field(description="Time in the model, without the rest")
    image: str | None = Field(description="The page as a data URL (WebP)")
    blocks: list[Block] = Field(description="In reading order")


class DocumentResult(BaseModel):
    page_count: int = Field(description="Pages in the file")
    pages: list[PageResult] = Field(description="Analysed pages")
    markdown: str


class Health(BaseModel):
    status: str
    version: str
    max_file_mb: int
    max_pages: int


class Problem(BaseModel):
    detail: str
