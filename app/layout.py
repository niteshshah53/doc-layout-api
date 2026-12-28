"""Cleans the detections and sorts them the way a person reads the page."""

from collections.abc import Callable

from app.detector import Box, Detection

# Two boxes with the same content almost completely cover each other.
SAME_REGION = 0.8

# Boxes of neighbouring columns can touch by a few pixels.
TOLERANCE = 0.01


def remove_duplicates(detections: list[Detection]) -> list[Detection]:
    """Keep only the best label when the model marks one region twice.

    Overlap is measured as "intersection over union": 1 means the same box.
    """
    kept: list[Detection] = []
    for item in sorted(detections, key=lambda detection: -detection.score):
        if all(iou(item.box, other.box) < SAME_REGION for other in kept):
            kept.append(item)
    return kept


def iou(first: Box, second: Box) -> float:
    shared = first.overlap(second)
    together = first.area + second.area - shared
    return shared / together if together > 0 else 0.0


def reading_order(detections: list[Detection], page_width: int) -> list[Detection]:
    """Page header first, page footer last, and the content in between."""
    headers = [item for item in detections if item.label == "Page-header"]
    footers = [item for item in detections if item.label == "Page-footer"]
    content = [item for item in detections if item not in headers + footers]
    slack = page_width * TOLERANCE
    return top_down(headers) + sort_content(content, slack) + top_down(footers)


def sort_content(detections: list[Detection], slack: float) -> list[Detection]:
    """Sort from top to bottom, but finish one column before the next one.

    1. If the boxes form columns, read the left column completely, then the next.
    2. If not, cut the page into horizontal strips. Strips that have the same
       columns belong together, so they are joined and handled by step 1.
    """
    columns = find_columns(detections, slack)
    if len(columns) > 1:
        return [item for column in columns for item in sort_content(column, slack)]

    strips = split(detections, vertical, slack)
    if len(strips) < 2:
        return top_down(detections)

    ordered: list[Detection] = []
    start = 0
    while start < len(strips):
        end = last_strip_with_columns(strips, start, slack)
        ordered += sort_content(join(strips[start : end + 1]), slack)
        start = end + 1
    return ordered


def last_strip_with_columns(
    strips: list[list[Detection]], start: int, slack: float
) -> int:
    """Join as many strips as possible while together they still form columns."""
    for end in range(len(strips) - 1, start, -1):
        if len(find_columns(join(strips[start : end + 1]), slack)) > 1:
            return end
    return start


def find_columns(detections: list[Detection], slack: float) -> list[list[Detection]]:
    """Columns have an empty space between them and stand next to each other."""
    columns: list[list[Detection]] = []
    for group in split(detections, horizontal, slack):
        if columns and not side_by_side(columns[-1], group):
            # Only short lines between the others, not a column.
            columns[-1] += group
        else:
            columns.append(group)
    return columns


def side_by_side(left: list[Detection], right: list[Detection]) -> bool:
    """True if any two boxes have the same height on the page."""
    return any(a.box.y1 < b.box.y2 and b.box.y1 < a.box.y2 for a in left for b in right)


def split(
    detections: list[Detection],
    edges: Callable[[Box], tuple[float, float]],
    slack: float,
) -> list[list[Detection]]:
    """Cut into groups wherever no box covers the space between them."""
    groups: list[list[Detection]] = []
    reached = float("-inf")
    for item in sorted(detections, key=lambda detection: edges(detection.box)):
        start, end = edges(item.box)
        if start >= reached - slack:
            groups.append([])
        groups[-1].append(item)
        reached = max(reached, end)
    return groups


def horizontal(box: Box) -> tuple[float, float]:
    return box.x1, box.x2


def vertical(box: Box) -> tuple[float, float]:
    return box.y1, box.y2


def join(groups: list[list[Detection]]) -> list[Detection]:
    return [item for group in groups for item in group]


def top_down(detections: list[Detection]) -> list[Detection]:
    return sorted(detections, key=lambda item: (item.box.y1, item.box.x1))
