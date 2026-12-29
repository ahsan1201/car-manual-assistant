"""Step 2 of preparing the manual: group blocks into chunks for searching.

Rules, in order of importance:
1. A chunk covers one topic: it never mixes two headings, or two different engines.
2. A chunk holds at most about chunk_tokens tokens. Short topics make short chunks.
3. If a passage with a warning has to be split, every piece keeps the warning.
4. A chunk covers at most two pages, so a citation points somewhere useful.
5. The next chunk on the same topic repeats the last overlap_tokens or so.
"""

import hashlib
import re
from dataclasses import dataclass, replace
from itertools import groupby

from car_manual.extract import Block

MAX_PAGES = 2        # keeps citations precise when pages hold little text
CHARS_PER_TOKEN = 4  # a common estimate for English, close enough for sizing chunks
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    section: str
    page_start: int  # printed page numbers, for citations
    page_end: int
    pdf_page: int    # position in the PDF file, for opening it at the right place

    @property
    def id(self) -> str:
        """A fingerprint: the same content, page and section always give the same ID."""
        key = f"{self.text}|{self.page_start}-{self.page_end}|{self.section}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]

    @property
    def text_to_embed(self) -> str:
        """Include the section, so a bare table still says what it is about."""
        return f"{self.section}\n{self.text}"


def count_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def make_chunks(blocks: list[Block], chunk_tokens: int, overlap_tokens: int) -> list[Chunk]:
    chunks: dict[str, Chunk] = {}  # keyed by ID, which also drops exact repeats
    for _, section_blocks in groupby(blocks, key=lambda block: block.section):
        for group in _pack_section(list(section_blocks), chunk_tokens, overlap_tokens):
            chunk = _render(group)
            chunks[chunk.id] = chunk
    return list(chunks.values())


def _pack_section(blocks: list[Block], limit: int, overlap: int) -> list[list[Block]]:
    """Fill chunks one passage at a time. A passage is one minor heading on one page."""
    finished: list[list[Block]] = []
    current: list[Block] = []
    is_new = False  # does `current` hold anything besides the overlap?

    def finish() -> None:
        nonlocal current, is_new
        if is_new:
            finished.append(current)
            current, is_new = _tail(current, overlap), False

    for (topic, page), group in groupby(blocks, key=lambda block: (block.topic, block.page)):
        passage = [piece for block in group for piece in _split_long(block, limit)]
        too_many_pages = bool(current) and page - current[0].page >= MAX_PAGES
        if current and current[-1].topic != topic:
            finish()
            current = []  # a new topic starts clean, without overlap from the last one
        elif too_many_pages or _size(current) + _size(passage) > limit:
            finish()

        if _size(current) + _size(passage) <= limit:
            current, is_new = current + passage, True
            continue

        # The passage is too long for one chunk, so repeat its warnings in each piece.
        warnings = [block for block in passage if block.kind == "warning"]
        if _size(warnings) > limit / 2:
            warnings = []
        for block in (block for block in passage if block not in warnings):
            if is_new and _size(current) + _size([block]) > limit:
                finish()
            if not is_new:
                current = current + warnings
            current, is_new = current + [block], True
    finish()
    return finished


def _size(blocks: list[Block]) -> int:
    return sum(count_tokens(block.text) for block in blocks)


def _split_long(block: Block, limit: int) -> list[Block]:
    """Split a block that is over the limit by itself, between sentences."""
    if count_tokens(block.text) <= limit:
        return [block]
    pieces = [""]
    for sentence in SENTENCE_END.split(block.text):
        if pieces[-1] and count_tokens(f"{pieces[-1]} {sentence}") > limit:
            pieces.append("")
        pieces[-1] = f"{pieces[-1]} {sentence}".strip()
    return [replace(block, text=piece) for piece in pieces]


def _tail(blocks: list[Block], overlap: int) -> list[Block]:
    """Return whole sentences from the end of a chunk, up to the overlap size."""
    tail: list[Block] = []
    room = overlap
    for block in reversed([block for block in blocks if block.kind != "warning"]):
        kept: list[str] = []
        sentences = SENTENCE_END.split(block.text)
        for sentence in reversed(sentences):
            if count_tokens(sentence) > room:
                break
            kept.insert(0, sentence)
            room -= count_tokens(sentence)
        if kept:
            tail.insert(0, replace(block, text=" ".join(kept)))
        if len(kept) < len(sentences):
            break
    return tail


def _render(blocks: list[Block]) -> Chunk:
    """Write the blocks out as text, naming each minor heading as it starts."""
    lines: list[str] = []
    topic = ""
    for block in blocks:
        if block.topic != topic:
            topic = block.topic
            if topic:
                lines.append(f"[{topic}]")
        lines.append(f"Note: {block.text}" if block.kind == "note" else block.text)
    first = min(blocks, key=lambda block: block.pdf_page)
    return Chunk(
        text="\n".join(lines),
        section=" > ".join(blocks[0].section),
        page_start=first.page,
        page_end=max(block.page for block in blocks),
        pdf_page=first.pdf_page,
    )
