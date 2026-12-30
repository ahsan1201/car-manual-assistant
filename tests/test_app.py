"""Run the real page without a browser, with fixed answers instead of a model."""

import sqlite3
from contextlib import closing

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from car_manual import answer, config, manual_info, store
from car_manual.answer import Answer
from car_manual.config import PROJECT_ROOT
from car_manual.llm import OllamaError
from car_manual.manual_info import SAMPLE_INFO
from car_manual.search import Passage

PASSAGE = Passage("Front: 35 psi*1", "Specifications", 6, 6, 6, 0.8)
ANSWER = Answer("Use 35 psi [1].", [PASSAGE], [1])
DECLINED = Answer("I could not find this in the manual.", [PASSAGE], declined="score too low")


@pytest.fixture
def page(monkeypatch, tmp_path):
    st.cache_resource.clear()
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(manual_info, "load_manual_info", lambda sample: SAMPLE_INFO)
    monkeypatch.setattr(store, "open_collection", lambda *args: None)
    return AppTest.from_file(str(PROJECT_ROOT / "views" / "chat.py"), default_timeout=20)


def reply_with(monkeypatch, result):
    def fake(*args):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(answer, "answer_question", fake)


def logged(tmp_path):
    with closing(sqlite3.connect(tmp_path / "car_manual.db")) as db:
        return db.execute("SELECT question, answer, declined, best_score FROM question_log").fetchall()


def test_answer_shows_page_source_and_is_logged_once(page, monkeypatch, tmp_path):
    reply_with(monkeypatch, ANSWER)
    page.run().chat_input[0].set_value("Tire pressure?").run()
    assert not page.exception
    assert "Use 35 psi (p. 6)." in [item.value for item in page.markdown]
    assert "Front: 35 psi*1" in [item.value for item in page.text]

    page.run()  # a rerun redraws the chat, but must not ask or log again
    assert len(page.chat_message) == 2
    assert logged(tmp_path) == [("Tire pressure?", "Use 35 psi (p. 6).", "", 0.8)]


def test_refusal_is_shown_and_logged_with_its_reason(page, monkeypatch, tmp_path):
    reply_with(monkeypatch, DECLINED)
    page.run().chat_input[0].set_value("Capital of France?").run()
    assert page.info[0].value == DECLINED.text
    assert not page.expander
    assert logged(tmp_path)[0][2] == "score too low"


def test_stopped_ollama_shows_a_message_not_a_crash(page, monkeypatch):
    reply_with(monkeypatch, OllamaError("Start the Ollama app and try again."))
    page.run().chat_input[0].set_value("Tire pressure?").run()
    assert "Start the Ollama app" in page.error[0].value
    assert not page.exception


def test_each_manual_has_its_own_chat_and_clear_empties_it(page, monkeypatch):
    reply_with(monkeypatch, ANSWER)
    page.run().chat_input[0].set_value("Tire pressure?").run()
    page.sidebar.radio[0].set_value("Sample manual").run()
    assert len(page.chat_message) == 0
    page.sidebar.radio[0].set_value("My manual").run()
    assert len(page.chat_message) == 2
    page.sidebar.button[0].click().run()
    assert len(page.chat_message) == 0
