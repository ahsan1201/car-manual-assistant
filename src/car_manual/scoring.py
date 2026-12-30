"""Milestone 6: score one answer against what the manual says. No model is involved."""

import re
from dataclasses import dataclass

from car_manual.answer import Answer
from car_manual.search import Passage

NUMBER = re.compile(r"\d+(?:[.,/]\d+)*")
CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
STEP_NUMBER = re.compile(r"^\s*\d+\.\s", re.MULTILINE)
WORDS = "zero one two three four five six seven eight nine ten".split()


@dataclass(frozen=True)
class Question:
    text: str
    kind: str  # "ordinary", "exact" or "not_in_manual"
    pages: tuple[int, ...] = ()
    expect: tuple[str, ...] = ()


@dataclass(frozen=True)
class Score:
    declined: bool
    found: bool = False         # a correct page is among the passages
    correct: bool = False       # every expected fact is in the answer
    cited_right: bool = False   # the answer cites a correct page
    stray_numbers: tuple[str, ...] = ()  # numbers in the answer but not in the passages


def score(question: Question, passages: list[Passage], answer: Answer, covers: str) -> Score:
    """`passages` is what search returns, even if the assistant declined before searching."""
    found = any(passage.covers(list(question.pages)) for passage in passages)
    if answer.declined:
        return Score(declined=True, found=found)
    return Score(
        declined=False,
        found=found,
        correct=bool(question.expect)
        and all(re.search(p, answer.text, re.IGNORECASE) for p in question.expect),
        cited_right=any(
            answer.passages[number - 1].covers(list(question.pages)) for number in answer.cited
        ),
        stray_numbers=stray_numbers(question.text, answer, covers),
    )


def stray_numbers(question: str, answer: Answer, covers: str) -> tuple[str, ...]:
    """Numbers the model did not get from the passages, the question or its instructions."""
    given = [question, covers, *(f"{p.section}\n{p.text}" for p in answer.passages)]
    allowed = numbers_in("\n".join(given))
    text = STEP_NUMBER.sub("", CITATION.sub("", answer.text))
    return tuple(sorted(numbers_in(text) - allowed))


def numbers_in(text: str) -> set[str]:
    """Every number, so that "two" equals "2" and "1,000" equals "1000"."""
    words = {str(WORDS.index(w)) for w in re.findall(r"[a-z]+", text.lower()) if w in WORDS}
    return words | {number.replace(",", "") for number in NUMBER.findall(text)}
