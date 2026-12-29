from types import SimpleNamespace

import pytest

from car_manual import answer as answer_module
from car_manual.answer import NOT_FOUND, answer_question, build_prompt, cited_numbers, with_pages
from car_manual.config import load_config
from car_manual.llm import LocalLLM
from car_manual.manual_info import SAMPLE_INFO, ManualInfo, load_manual_info
from car_manual.prepare import prepare
from car_manual.sample import make_sample_manual
from car_manual.search import Passage
from car_manual.store import open_collection

INFO = ManualInfo("the Example gasoline models", ("hybrid", "EV", "high voltage"))
PASSAGES = [
    Passage("Check tires monthly.", "Tires", 4, 4, 6, 0.8),
    Passage("Use 32 psi.", "Specifications > 1.5 L", 6, 7, 8, 0.7),
]


class FakeLLM:
    """Returns a fixed reply and records what it was sent."""

    def __init__(self, text=""):
        self.text = text
        self.calls = []

    def embed_question(self, question):
        return [1.0]

    def chat(self, question, system=""):
        self.calls.append((system, question))
        return SimpleNamespace(text=self.text)


@pytest.fixture
def ask(monkeypatch):
    """Ask a question with fixed search results and a fixed LLM reply."""

    def run(question, reply="", passages=PASSAGES):
        monkeypatch.setattr(answer_module, "search", lambda *args: passages)
        llm = FakeLLM(reply)
        return answer_question(question, None, llm, load_config(), INFO), llm

    return run


def test_answer_shows_pages_and_keeps_only_cited_passages(ask):
    answer, _ = ask("How much air?", "Use 32 psi [2].")
    assert not answer.declined
    assert answer.cited == [2]
    assert with_pages(answer) == "Use 32 psi (pp. 6-7)."


def test_round_brackets_count_as_citations(ask):
    answer, _ = ask("How much air?", "Use 32 psi. (2)")
    assert answer.cited == [2]


@pytest.mark.parametrize(
    "question", ["Is the Hybrid quiet?", "Do hybrids need oil?", "EV mode?", "high-voltage battery"]
)
def test_uncovered_car_is_declined_without_the_llm(ask, question):
    answer, llm = ask(question, "Yes [1].")
    assert answer.declined
    assert "gasoline" in answer.text
    assert llm.calls == []


@pytest.mark.parametrize("question", ["How do I check every tire?", "What is the voltage?"])
def test_similar_words_are_not_blocked(question):
    assert INFO.uncovered_word(question) is None


def test_low_score_is_declined_without_the_llm(ask):
    answer, llm = ask("Capital of France?", "Paris [1].", [Passage("x", "y", 1, 1, 3, 0.5)])
    assert answer.declined
    assert llm.calls == []


@pytest.mark.parametrize("reply", [NOT_FOUND, f"{NOT_FOUND}. Sorry.", "Use 32 psi.", "32 psi [9]."])
def test_unsupported_replies_are_declined(ask, reply):
    answer, _ = ask("How much air?", reply)
    assert answer.declined
    assert "32" not in answer.text


def test_llm_reads_passages_in_manual_order_not_score_order(ask):
    first = Passage("Check the coolant.", "Overheating", 8, 8, 10, 0.7, position=20)
    last = Passage("Restart the engine.", "Overheating", 8, 8, 10, 0.8, position=21)
    answer, llm = ask("Engine too hot?", "Check the coolant [1].", [last, first])
    assert answer.passages == [first, last]
    prompt = llm.calls[0][1]
    assert prompt.index("Check the coolant") < prompt.index("Restart the engine")


def test_prompt_holds_the_rules_sections_passages_and_question():
    system, user = build_prompt("How much air?", PASSAGES, INFO)
    assert INFO.covers in system
    assert "[2] Specifications > 1.5 L\nUse 32 psi." in user
    assert user.endswith("Question: How much air?")


def test_citations_are_found_once_each():
    assert cited_numbers("A [2]. B [1, 3]. C [2].") == [2, 1, 3]


def test_manual_info_is_read_from_file_or_explains_what_is_missing(tmp_path):
    path = tmp_path / "manual.toml"
    with pytest.raises(FileNotFoundError, match="covers ="):
        load_manual_info(path=path)
    path.write_text('covers = "Example"\nnot_covered = ["hybrid"]', encoding="utf-8")
    assert load_manual_info(path=path) == ManualInfo("Example", ("hybrid",))


@pytest.mark.ollama
def test_real_model_answers_and_declines_on_the_sample(tmp_path):
    config = load_config()
    llm = LocalLLM(config)
    pdf = make_sample_manual(tmp_path / "sample.pdf")
    prepare(pdf, "sample-test", config, llm.embed_chunks, data_dir=tmp_path)
    collection = open_collection(tmp_path / "chroma", "sample-test")

    def ask_sample(question):
        return answer_question(question, collection, llm, config, SAMPLE_INFO)

    rotate = ask_sample("How often should I rotate the tires?")
    assert "6,000" in rotate.text
    assert 4 in [rotate.passages[number - 1].page_start for number in rotate.cited]
    assert ask_sample("What is the capital of France?").declined
    assert ask_sample("How much diesel does it hold?").declined
