"""Milestone 7: draft short tips from the manual. A person approves them on the page."""

import random
import re
from collections.abc import Callable
from itertools import chain, zip_longest
from pathlib import Path

from car_manual.config import Config
from car_manual.db import Profile, add_draft, used_chunks
from car_manual.llm import LocalLLM
from car_manual.scoring import numbers_in
from car_manual.search import Passage

SKIP = "SKIP"
MIN_CHARS, MAX_WORDS = 120, 60

# Things that can differ between versions of a car, such as gasoline and hybrid.
# With the wrong version's manual, passages that mention any of these are left out.
VERSION_SPECIFIC = re.compile(
    r"\b(engines?|oil|coolant|radiator|fuel|gasoline|refuel\w*|octane|spark|turbo\w*|"
    r"transmission|cvt|gears?|idle|battery|jump|tow\w*|trailer|fuses?|exhaust|models?|"
    r"psi|kpa|lbs?|lbf|qt|gal|watts?|volts?|rpm|specifications?)\b",
    re.IGNORECASE,
)
WINTER = re.compile(r"\b(snow\w*|ice|icy|winter|freez\w*|frozen|frost)\b", re.IGNORECASE)
STEP = re.compile(r"^\d+\.\s", re.MULTILINE)
CHILDREN = re.compile(r"\b(child\w*|infants?|bab(y|ies)|booster)\b", re.IGNORECASE)

RULES = f"""You turn a passage from a car owner's manual into one short tip for the owner.

Rules:
1. Use only facts stated in the passage. Never add advice of your own.
2. Write one or two plain sentences, at most 40 words, speaking to "you".
3. The tip must be useful and make sense on its own, without the passage or its pictures.
4. Copy numbers and units exactly.
5. If the passage holds no useful tip like that, reply with only {SKIP}.
Reply with the tip and nothing else."""


def fits(text: str, profile: Profile) -> bool:
    """Is this passage (section and text) right for this car and its owner?"""
    if "*" in text:  # the manual marks features that not every car has
        return False
    if profile.different_version and VERSION_SPECIFIC.search(text):
        return False
    if not profile.snowy_winters and WINTER.search(text):
        return False
    return profile.carries_children or not CHILDREN.search(text)


def candidates(
    collection, profile: Profile, chapters: list[str], used: set[str], rng: random.Random
) -> list[tuple[str, Passage]]:
    """Unused passages that fit, shuffled and mixed so tips cover different sections."""
    rows = collection.get(include=["documents", "metadatas"])
    by_section: dict[str, list[tuple[str, Passage]]] = {}
    for chunk_id, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"]):
        chapter, *deeper = meta["section"].split(" > ")
        if chunk_id in used or chapter not in chapters or len(text) < MIN_CHARS:
            continue
        if len(STEP.findall(text)) >= 2:  # half a procedure would be a dangerous tip
            continue
        if fits(f"{meta['section']}\n{text}", profile):
            passage = Passage(text=text, score=0.0, **meta)
            by_section.setdefault(deeper[0] if deeper else chapter, []).append((chunk_id, passage))

    groups = list(by_section.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    # Take one from each section, then a second from each, and so on.
    return [item for item in chain.from_iterable(zip_longest(*groups)) if item]


def problem(tip: str, passage: Passage, profile: Profile) -> str:
    """Why a draft is unusable, or "" if it can go to a person for review."""
    if SKIP in tip or not tip:
        return "nothing useful in the passage"
    if len(tip.split()) > MAX_WORDS:
        return "too long"
    if numbers_in(tip) - numbers_in(passage.text):
        return "contains a number that is not in the passage"
    if re.search(r"\b(passage|pages?|steps? \d+)\b", tip, re.IGNORECASE):
        return "points to text the reader cannot see"
    if not fits(tip, profile):
        return "does not fit this car"
    return ""


def draft_tips(
    collection,
    llm: LocalLLM,
    config: Config,
    profile: Profile,
    db_path: Path,
    manual: str,
    on_progress: Callable[[int, int], None] = lambda done, total: None,
    rng: random.Random | None = None,
) -> int:
    """Save up to one batch of drafts and return how many there are."""
    wanted = config.drafts_per_batch
    waiting = candidates(
        collection, profile, config.tip_chapters, used_chunks(db_path, manual), rng or random.Random()
    )
    saved = 0
    for chunk_id, passage in waiting[: wanted * 3]:  # stop if the model skips too many
        if saved == wanted:
            break
        prompt = f"Section: {passage.section}\n\nPassage:\n{passage.text}"
        tip = " ".join(llm.chat(prompt, system=RULES).text.split())
        if problem(tip, passage, profile):
            continue
        add_draft(
            db_path,
            manual=manual,
            chunk_id=chunk_id,
            text=tip,
            pages=passage.pages,
            section=passage.section,
            passage=passage.text,
        )
        saved += 1
        on_progress(saved, wanted)
    return saved
