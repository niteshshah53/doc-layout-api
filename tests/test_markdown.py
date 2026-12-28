from app.markdown import to_markdown
from app.schemas import Block, BlockBox, PageResult


def page(*blocks: tuple[str, str | None], has_text: bool = True) -> PageResult:
    box = BlockBox(x1=0, y1=0, x2=1, y2=1)
    return PageResult(
        number=1,
        width=10,
        height=10,
        has_text=has_text,
        detection_ms=1,
        image=None,
        blocks=[Block(label=a, score=0.9, box=box, text=b) for a, b in blocks],
    )


def test_every_label_becomes_the_matching_markdown() -> None:
    result = to_markdown(
        [
            page(
                ("Page-header", "Report 2026"),
                ("Title", "Annual\nReport"),
                ("Section-header", "1. Money"),
                ("Text", "Two lines\nbecome one."),
                ("List-item", "\u2022 first"),
                ("List-item", "\u25aa second"),
                ("Table", "a 1\nb 2"),
                ("Picture", None),
                ("Caption", "Figure 1"),
                ("Page-footer", "7"),
            )
        ]
    )
    assert result == (
        "# Annual Report\n\n## 1. Money\n\nTwo lines become one.\n\n"
        "- first\n- second\n\n```text\na 1\nb 2\n```\n\n*[Picture]*\n\n*Figure 1*\n"
    )


def test_numbered_list_keeps_its_numbers() -> None:
    result = to_markdown([page(("List-item", "1. first"), ("List-item", "2. second"))])
    assert result == "1. first\n2. second\n"


def test_scan_is_named_instead_of_silently_missing() -> None:
    result = to_markdown([page(("Text", None), has_text=False)])
    assert result == "*Page 1 is a picture without text.*\n"
