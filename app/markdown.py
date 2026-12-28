"""Writes the analysed pages as Markdown, for example for a search index."""

import re

from app.schemas import Block, PageResult

# Repeated on every page, so they would only disturb the text.
SKIPPED = {"Page-header", "Page-footer"}
BULLET = re.compile(r"^[\u2022\u25cf\u25aa\u2023\uf0a7o*\-\u2013]\s+")
NUMBER = re.compile(r"^\d+\.\s")


def to_markdown(pages: list[PageResult]) -> str:
    parts = []
    for page in pages:
        if not page.has_text:
            parts.append(f"*Page {page.number} is a picture without text.*")
            continue
        blocks = [block for block in page.blocks if block.label not in SKIPPED]
        parts += [text for block in blocks if (text := block_to_markdown(block))]
    # List items stay together, everything else gets an empty line.
    item = r"(?:-|\d+\.) "
    return re.sub(rf"(?m)^({item}.*)\n\n(?={item})", r"\1\n", "\n\n".join(parts)) + "\n"


def block_to_markdown(block: Block) -> str:
    if block.label == "Picture":
        return "*[Picture]*"
    if not block.text:
        return ""
    if block.label in {"Table", "Code", "Form"}:
        # The columns of a table are not known, so its lines stay as they are.
        return f"```text\n{block.text}\n```"
    line = " ".join(block.text.split())
    match block.label:
        case "Title":
            return f"# {line}"
        case "Section-header":
            return f"## {line}"
        case "List-item":
            # "1. First" is already a Markdown list.
            return line if NUMBER.match(line) else f"- {BULLET.sub('', line)}"
        case "Caption":
            return f"*{line}*"
        case _:
            return line
