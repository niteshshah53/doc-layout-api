from app.detector import Box, Detection
from app.layout import iou, reading_order, remove_duplicates


def item(name: str, x1: float, y1: float, x2: float, y2: float) -> Detection:
    return Detection(name, 0.9, Box(x1, y1, x2, y2))


def order(*items: Detection) -> str:
    # Start from the wrong end, so the input order cannot help.
    return " ".join(found.label for found in reading_order(list(items)[::-1], 1000))


def test_single_column() -> None:
    page = [item("a", 0, 0, 900, 90), item("b", 0, 100, 900, 200)]
    assert order(*page) == "a b"


def test_left_column_is_finished_before_the_right_one() -> None:
    page = [
        item("title", 200, 0, 800, 90),
        item("left1", 0, 100, 480, 300),
        item("left2", 0, 320, 480, 600),
        item("right1", 520, 100, 1000, 300),
        item("right2", 520, 320, 1000, 600),
        item("footer", 450, 900, 550, 950),
    ]
    assert order(*page) == "title left1 left2 right1 right2 footer"


def test_wide_table_in_the_middle_separates_the_columns() -> None:
    page = [
        item("left1", 0, 0, 480, 300),
        item("right1", 520, 0, 1000, 300),
        item("table", 0, 320, 1000, 500),
        item("left2", 0, 520, 480, 800),
        item("right2", 520, 520, 1000, 800),
    ]
    assert order(*page) == "left1 right1 table left2 right2"


def test_columns_that_touch_are_still_columns() -> None:
    page = [
        item("left1", 0, 0, 503, 300),
        item("left2", 0, 310, 503, 600),
        item("right", 500, 5, 1000, 600),
    ]
    assert order(*page) == "left1 left2 right"


def test_short_line_below_a_picture_is_not_a_column() -> None:
    page = [
        item("picture", 300, 0, 900, 400),
        item("heading", 100, 420, 290, 450),
        item("text", 100, 460, 900, 800),
    ]
    assert order(*page) == "picture heading text"


def test_headings_left_of_indented_text_are_not_a_column() -> None:
    page = [
        item("text1", 200, 0, 900, 100),
        item("heading", 50, 110, 195, 140),
        item("text2", 200, 150, 900, 300),
    ]
    assert order(*page) == "text1 heading text2"


def test_page_number_between_two_columns_comes_last() -> None:
    page = [
        item("Page-footer", 495, 950, 505, 970),
        item("left", 0, 100, 490, 900),
        item("right", 510, 100, 1000, 900),
        item("Page-header", 600, 10, 1000, 30),
    ]
    assert order(*page) == "Page-header left right Page-footer"


def test_boxes_that_overlap_everywhere_are_read_from_the_top() -> None:
    page = [item("a", 0, 0, 600, 500), item("b", 400, 300, 1000, 900)]
    assert order(*page) == "a b"


def test_empty_page() -> None:
    assert reading_order([], 1000) == []


def test_best_label_wins_when_a_region_is_marked_twice() -> None:
    weak = Detection("Form", 0.55, Box(0, 0, 100, 100))
    strong = Detection("Table", 0.92, Box(1, 1, 100, 100))
    inside = Detection("Text", 0.8, Box(10, 10, 40, 20))
    assert remove_duplicates([weak, inside, strong]) == [strong, inside]


def test_iou() -> None:
    assert iou(Box(0, 0, 10, 10), Box(0, 0, 10, 10)) == 1
    assert iou(Box(0, 0, 10, 10), Box(5, 0, 15, 10)) == 50 / 150
    assert iou(Box(0, 0, 10, 10), Box(20, 20, 30, 30)) == 0
    assert iou(Box(0, 0, 0, 0), Box(0, 0, 0, 0)) == 0
