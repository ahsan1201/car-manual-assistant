"""Step 1 of preparing the manual: read a PDF into clean blocks of text.

A PDF stores letters at positions, not paragraphs under headings. This module
uses each line's position, font and size to work out what the line is, and
throws away headers, footers, page numbers, contents pages and the index.

The size and position rules were measured on one publisher's manuals. A manual from
another publisher would need different numbers, but the later steps stay the same.
"""

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import pymupdf

# Skipping images makes reading the file many times faster.
TEXT_FLAGS = (
    pymupdf.TEXTFLAGS_DICT
    & ~pymupdf.TEXT_PRESERVE_IMAGES
    & ~pymupdf.TEXT_PRESERVE_LIGATURES
)

HEADER_ZONE = 0.075  # small text in the top 7.5% of the page is the running header
FOOTER_ZONE = 0.94   # anything in the bottom 6% is the footer
POINTER = re.compile(r"\.{4,}\s*\d+|\(P ?\d+")  # "Tires ...... 577" or "Horn (P 140)"
MODEL_LABEL = re.compile(r"\bmodels\b", re.IGNORECASE)  # "1.5 L engine models"
WHITE = 0xFFFFFF

# Some fonts draw icons for ordinary letters, so the raw text would be misleading.
ICONS = {
    "HONDACommon": {"u": "- ", "2": "see "},
    "HONDAHazard": {},
    "Wingdings": {"\uf0e0": "see "},
    "Circles": {letter: f"{n}. " for n, letter in enumerate("abcdefghijkl", start=1)},
}


@dataclass(frozen=True)
class Block:
    """One paragraph, list item, table row or note, and where it came from."""

    text: str
    kind: str                 # "text", "note" or "warning"
    section: tuple[str, ...]  # for example ("Maintenance", "Tires", "Checking Tires")
    topic: str                # the minor heading it sits under, or ""
    page: int                 # number printed on the page, used for citations
    pdf_page: int             # position in the file, counting from 1


@dataclass
class Line:
    """One printed line, before we know what it belongs to."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    font: str
    level: int = 0            # 1 to 4 for a heading, 0 for anything else
    side_title: bool = False  # the title of a note in the sidebar
    alert: bool = False       # the word WARNING, CAUTION, NOTICE or DANGER
    label: bool = False       # white-on-dark text saying which models this is for


@dataclass
class Zone:
    """Everything under one heading on one page: its text, then its notes."""

    title: str
    top: float
    section: tuple[str, ...]
    topic: str
    texts: list[Block] = field(default_factory=list)
    notes: list[Block] = field(default_factory=list)


def extract_blocks(pdf_path: Path) -> list[Block]:
    blocks: list[Block] = []
    with pymupdf.open(pdf_path) as pdf:
        pages = [_read_lines(page) for page in pdf]
        offset = _page_number_offset([number for _, _, number in pages])

        headings = Headings()
        for index, (lines, tab, _) in enumerate(pages):
            if tab:
                headings.enter_chapter(tab)
            if _is_contents_or_index(lines):
                continue
            for zone in _read_page(pdf[index], lines, headings, index + 1 - offset, index + 1):
                blocks.extend(zone.texts + zone.notes)
    return blocks


# --- Lines: what is printed on the page? ------------------------------------


def _read_lines(page) -> tuple[list[Line], str, int | None]:
    """Return the page's useful lines, its chapter tab and its printed number."""
    lines: list[Line] = []
    tab, printed_number = "", None
    height = page.rect.height
    for block in page.get_text("dict", flags=TEXT_FLAGS)["blocks"]:
        for raw in block.get("lines", []):
            spans = raw["spans"]
            text = _clean("".join(_span_text(span) for span in spans))
            if not text:
                continue
            if abs(raw["dir"][0]) < 0.5:  # sideways text is the chapter tab
                tab = text
                continue
            x0, y0, x1, y1 = raw["bbox"]
            size = max(span["size"] for span in spans)
            if y0 > height * FOOTER_ZONE:
                if text.isdigit():
                    printed_number = int(text)
            elif y0 >= height * HEADER_ZONE or size >= 9:
                line = Line(text, x0, y0, x1, y1, size, spans[-1]["font"])
                lines.append(_classify(line, spans))
    return lines, tab, printed_number


def _span_text(span: dict) -> str:
    text, font = span["text"], span["font"]
    if font == "TextItems":  # "(P" draws the letter P inside a circle
        return text.replace("(", "")
    if font in ICONS:
        return "".join(ICONS[font].get(char, "") for char in text)
    return text


def _clean(text: str) -> str:
    text = text.replace("●", "•").replace("❚", "").replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip()


def _classify(line: Line, spans: list[dict]) -> Line:
    """Decide whether a line is a heading, a sidebar title or an alert."""
    bold = any("bold" in span["font"].lower() for span in spans)
    square = line.text.startswith("■")
    line.text = line.text.lstrip("■ ")

    if line.size < 9 and all(span["color"] == WHITE for span in spans if span["text"].strip()):
        line.label = bool(MODEL_LABEL.search(line.text))
    if line.text in ("WARNING", "CAUTION", "NOTICE", "DANGER"):
        line.alert = True
    elif spans[0]["font"] == "HONDACommon" and spans[0]["text"].startswith("1"):
        line.side_title = True
    elif line.size >= 13.9:
        line.level = 1
    elif bold and line.size >= 12.6:
        line.level = 2
    elif bold and 10.5 <= line.size <= 11.3:
        line.level = 3
    elif bold and square:
        line.level = 4
    return line


def _page_number_offset(printed: list[int | None]) -> int:
    """How far the printed page numbers lag behind the PDF's own page count."""
    gaps = Counter(i + 1 - number for i, number in enumerate(printed) if number is not None)
    return gaps.most_common(1)[0][0] if gaps else 0


def _is_contents_or_index(lines: list[Line]) -> bool:
    """Pages that mostly point to other pages would only add noise to search."""
    return sum(bool(POINTER.search(line.text)) for line in lines) >= 5


# --- Headings: which section are we in? -------------------------------------


class Headings:
    """Remembers the current headings, because sections continue across pages."""

    def __init__(self) -> None:
        self.chapter = ""
        self.names = ["", "", "", ""]
        self.models = ""          # "1.5 L engine models", when it covers a whole section
        self.topic_models = ""    # the same, but only until the next heading or page
        self.next_models = ""     # a label printed just above a main heading

    def enter_chapter(self, chapter: str) -> None:
        if chapter != self.chapter:
            self.chapter = chapter
            self.names = ["", "", "", ""]
            self.models = self.topic_models = self.next_models = ""

    def enter(self, level: int, text: str) -> None:
        self.topic_models = ""
        if level <= 2:
            self.models, self.next_models = self.next_models, ""
        self.names[level - 1] = text
        for deeper in range(level, 4):
            self.names[deeper] = ""

    def enter_models(self, label: str, next_level: int) -> None:
        """Note which models the next text is for, so figures are never mixed up.

        next_level is the level of the heading right below the label, or 0 if it
        sits above ordinary text.
        """
        label = "" if label == "All models" else label
        if 1 <= next_level <= 2:
            self.next_models = label
        elif next_level:
            self.models, self.topic_models = label, ""
            self.names[2:] = ["", ""]
        else:
            self.topic_models = label

    @property
    def section(self) -> tuple[str, ...]:
        """Chapter, main headings and models, without blanks or repeats."""
        names = (self.chapter, *self.names[:2], self.models)
        return tuple(dict.fromkeys(name for name in names if name))

    @property
    def topic(self) -> str:
        return " > ".join(n for n in (*self.names[2:], self.topic_models) if n)


# --- Pages: put the lines in reading order ----------------------------------


def _read_page(page, lines: list[Line], headings: Headings, number: int, pdf_page: int):
    """Group one page into zones, attaching each sidebar note to its heading."""

    def make(text: str, kind: str) -> Block:
        return Block(text, kind, headings.section, headings.topic, number, pdf_page)

    rows, lines = _read_table(page, lines)
    zones: list[Zone] = []
    side_notes: list[tuple[str, float, list[Block]]] = []

    headings.topic_models = ""
    for column in _split_columns(lines, page.rect.width):
        groups = _split_at_titles(column)
        in_sidebar = bool(zones) and _is_sidebar(column, page.rect.width)
        note_title = ""
        for position, (title, group) in enumerate(groups):
            # A sidebar title that repeats a main heading is a note about that heading.
            if in_sidebar and title and any(title.text == zone.title for zone in zones):
                title.side_title = True
            if title and title.side_title:
                note_title = title.text
                side_notes.append((title.text, title.y0, _to_blocks(group, "note", make)))
            elif in_sidebar and (title is None or title.label):
                notes = _to_blocks(group, "note", make)
                if title:
                    notes = [replace(n, text=f"({title.text}) {n.text}") for n in notes]
                side_notes.append((note_title, title.y0 if title else 0.0, notes))
            else:
                if title and title.label:
                    following = groups[position + 1][0] if position + 1 < len(groups) else None
                    is_above_heading = (
                        not group and following is not None and following.y0 - title.y1 < 25
                    )
                    headings.enter_models(title.text, following.level if is_above_heading else 0)
                elif title:
                    headings.enter(title.level, title.text)
                zones.append(
                    Zone(
                        title=title.text if title else "",
                        top=title.y0 if title else 0.0,
                        section=headings.section,
                        topic=headings.topic,
                        texts=_to_blocks(group, "text", make),
                    )
                )

    if rows or not zones:
        table = [make(row, "text") for row in rows]
        zones.append(Zone("", 0.0, headings.section, headings.topic, table))

    for title, top, notes in side_notes:
        zone = _zone_for_note(zones, title, top)
        zone.notes += [replace(n, section=zone.section, topic=zone.topic) for n in notes]
    return zones


def _zone_for_note(zones: list[Zone], title: str, top: float) -> Zone:
    """Match a note by its title, or else use the heading level with it."""
    for zone in zones:
        if title and zone.title == title:
            return zone
    above = [zone for zone in zones if zone.top <= top + 5]
    return max(above, key=lambda zone: zone.top) if above else zones[0]


def _split_columns(lines: list[Line], width: float) -> list[list[Line]]:
    """Cut the page at empty vertical strips that separate real columns."""
    ordered = sorted(lines, key=lambda line: line.x0)
    cuts, reach = [], 0.0
    for line in ordered:
        if reach and line.x0 - reach >= 8:
            starts_heading = any(
                (other.level or other.side_title) and line.x0 - 1 <= other.x0 <= line.x0 + 12
                for other in lines
            )
            if starts_heading or 0.58 <= line.x0 / width <= 0.65:
                cuts.append(line.x0 - 1)
        reach = max(reach, line.x1)
    edges = [0.0, *cuts, float("inf")]
    # Keep the file's own order inside a column: it follows table cells correctly.
    columns = [[ln for ln in lines if a <= ln.x0 < b] for a, b in zip(edges, edges[1:])]
    return [column for column in columns if column]


def _is_sidebar(column: list[Line], width: float) -> bool:
    return min(line.x0 for line in column) >= 0.58 * width


def _split_at_titles(column: list[Line]) -> list[tuple[Line | None, list[Line]]]:
    """Give every line in a column to the nearest title above it."""
    titles: list[Line] = []
    used: set[int] = set()
    for line in sorted(column, key=lambda line: line.y0):
        previous = titles[-1] if titles else None
        is_item = STARTS_ITEM.match(line.text)
        close = previous is not None and 0 < line.y0 - previous.y1 + line.size < line.size * 1.3
        wraps_heading = close and (
            (line.level and line.level == previous.level)
            or (line.label and previous.label)
            or (previous.level == 4 and line.font == previous.font and not is_item)
        )
        wraps_side_title = (
            close and previous.side_title and line.font == previous.font and not is_item
        )
        if wraps_heading or wraps_side_title:
            previous.text += " " + line.text
            previous.y1 = line.y1
        elif line.level or line.side_title or line.label:
            titles.append(line)
        else:
            continue
        used.add(id(line))

    groups: list[tuple[Line | None, list[Line]]] = [(None, [])]
    groups += [(title, []) for title in titles]
    for line in column:
        if id(line) not in used:
            position = sum(title.y0 <= line.y0 + 2 for title in titles)
            # A model label printed on a photo does not cover the steps beside it.
            while position and titles[position - 1].label and (
                abs(line.x0 - titles[position - 1].x0) > 30
            ):
                position -= 1
            groups[position][1].append(line)
    return [group for group in groups if group[0] or group[1]]


# --- Paragraphs, alerts and tables ------------------------------------------

STARTS_ITEM = re.compile(r"^(•|-|\*\d|\d{1,2}\.(?!\d))\s?")


def _paragraphs(lines: list[Line]) -> list[Line]:
    """Join printed lines back into paragraphs and list items."""
    result: list[Line] = []
    for line in lines:
        if result and not (line.alert or result[-1].alert):
            last = result[-1]
            drop = line.y0 - last.y0
            same_style = abs(line.size - last.size) < 1.1
            next_line = 0 < drop < line.size * 1.5 and abs(line.x0 - last.x0) < 15
            same_row = abs(drop) < 2 and 0 <= line.x0 - last.x1 < 15
            if same_style and (same_row or next_line) and not STARTS_ITEM.match(line.text):
                last.text += " " + line.text
                last.y0, last.x1 = line.y0, line.x1
                continue
        result.append(replace(line))
    return result


def _to_blocks(lines: list[Line], kind: str, make) -> list[Block]:
    """Make blocks, turning an alert box and its text into one warning block."""
    blocks: list[Block] = []
    waiting = _paragraphs(lines)
    while waiting:
        first = waiting.pop(0)
        if not first.alert:
            blocks.append(make(first.text, kind))
            continue
        body = []
        while waiting and not waiting[0].alert and (
            not body or (waiting[0].size, waiting[0].font) == (body[0].size, body[0].font)
        ):
            body.append(waiting.pop(0))
        blocks.append(make(f"{first.text}: " + " ".join(p.text for p in body), "warning"))
    return blocks


def _read_table(page, lines: list[Line]) -> tuple[list[str], list[Line]]:
    """Read the wide indicator and message tables one row at a time.

    These tables draw every cell as a shaded box, so the boxes tell us which
    row and column each line belongs to. Returns the rows and the other lines.
    """
    header = next((line for line in lines if line.text == "Explanation"), None)
    if header is None:
        return [], lines
    boxes = {
        tuple(round(v) for v in shape["rect"])
        for shape in page.get_drawings()
        if "f" in shape["type"] and shape["rect"].width > 30 and shape["rect"].height > 10
    }
    names = {}  # left edge of each column -> its name
    bottom = 0
    for box in sorted(boxes):
        if box[1] <= header.y0 + 5 <= box[3] and box[3] - box[1] < 30:
            names[box[0]] = " ".join(line.text for line in lines if _inside(line, box))
            bottom = box[3]
    if not names:
        return [], lines

    rows: dict[int, list[str]] = {}
    used = {id(line) for line in lines if line.y1 <= bottom + 2 and line.y0 >= header.y0 - 5}
    for box in sorted(boxes, key=lambda box: (box[1], box[0])):
        if box[1] < bottom - 2 or box[0] not in names:
            continue
        cell = [line for line in lines if _inside(line, box) and id(line) not in used]
        if cell:
            used.update(id(line) for line in cell)
            text = " ".join(paragraph.text for paragraph in _paragraphs(cell))
            if text not in ("—", "-"):
                rows.setdefault(box[1], []).append(f"{names[box[0]]}: {text}")
    return ["\n".join(cells) for cells in rows.values()], [
        line for line in lines if id(line) not in used
    ]


def _inside(line: Line, box: tuple[int, ...]) -> bool:
    x, y = (line.x0 + line.x1) / 2, (line.y0 + line.y1) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]
