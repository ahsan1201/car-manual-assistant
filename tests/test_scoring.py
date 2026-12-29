import re
import tomllib

import pytest

from car_manual.answer import Answer
from car_manual.config import PROJECT_ROOT
from car_manual.scoring import Question, score, stray_numbers
from car_manual.search import Passage

RIGHT = Passage("Use up to 1,000 lbs. Wait two minutes.", "Towing", 9, 9, 11, 0.8)
WRONG = Passage("Check tires every 30 days.", "Tires", 4, 4, 6, 0.7)
QUESTION = Question("How much can the 2.0 L tow?", "ordinary", (9,), ("1,?000", "lbs|pounds"))


def score_text(text, cited, passages=(RIGHT, WRONG)):
    passages = list(passages)
    return score(QUESTION, passages, Answer(text, passages, cited), covers="Example 1.5 L")


def test_good_answer_passes_everything():
    result = score_text("Up to 1000 LBS [1].", [1])
    assert (result.found, result.correct, result.cited_right) == (True, True, True)
    assert result.stray_numbers == ()


def test_each_problem_is_reported_separately():
    assert not score_text("Up to 500 lbs [1].", [1]).correct
    assert not score_text("Up to 1,000 lbs [2].", [2]).cited_right
    assert not score_text("Up to 1,000 lbs [1].", [1], [WRONG]).found


def test_declining_is_not_a_correct_answer_even_if_the_page_was_found():
    result = score(QUESTION, [RIGHT], Answer("No idea", declined="low score"), "")
    assert (result.declined, result.found, result.correct) == (True, True, False)


@pytest.mark.parametrize(
    "text, stray",
    [
        ("Up to 1,000 lbs [1].", ()),
        ("Wait 2 minutes [1].", ()),  # the passage says "two"
        ("1. Park.\n2. Wait.\n3. Go [1, 2].", ()),  # step numbers and citations
        ("The 2.0 L and 1.5 L [1].", ()),  # from the question and the instructions
        ("Up to 1,500 lbs [1].", ("1500",)),
        ("Wait seven minutes [1].", ("7",)),
    ],
)
def test_numbers_must_come_from_what_the_model_was_given(text, stray):
    answer = Answer(text, [RIGHT, WRONG], [1])
    assert stray_numbers(QUESTION.text, answer, "Example 1.5 L") == stray


def test_question_file_has_the_planned_mix():
    path = PROJECT_ROOT / "evals" / "questions.toml"
    rows = tomllib.loads(path.read_text(encoding="utf-8"))["question"]
    kinds = [row["kind"] for row in rows]
    assert [kinds.count(k) for k in ("ordinary", "exact", "not_in_manual")] == [20, 5, 5]
    for row in rows:
        assert (row["kind"] == "not_in_manual") != bool(row.get("pages") and row.get("expect"))
        for pattern in row.get("expect", []):
            re.compile(pattern)
