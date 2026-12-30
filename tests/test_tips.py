import random
from types import SimpleNamespace

import pytest

from car_manual import config as config_module
from car_manual import manual_info
from car_manual.chunk import Chunk
from car_manual.config import PROJECT_ROOT, load_config
from car_manual.db import Profile, decide_tip, get_tips, load_profile, save_profile
from car_manual.manual_info import SAMPLE_INFO
from car_manual.prepare import collection_name
from car_manual.search import Passage
from car_manual.store import open_collection, sync_chunks
from car_manual.tips import candidates, draft_tips, fits, problem

EVERYONE = Profile("Test car")
HYBRID = Profile("Test car", different_version=True)
PASSAGE = Passage("Check the wiper blades every six months for wear." + " More." * 20, "Maintenance > Wipers", 5, 5, 7, 0.0)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, question, system=""):
        return SimpleNamespace(text=self.reply(question) if callable(self.reply) else self.reply)


@pytest.fixture
def collection(tmp_path):
    """Six good passages, then an engine one, a procedure and one from an unused chapter."""
    collection = open_collection(tmp_path / "chroma", "test-manual")
    filler = " Keep the glass clean so that you can always see the road well." * 2
    chunks = [Chunk(f"Wiper fact {n}.{filler}", "Maintenance > Wipers", n, n, n) for n in range(1, 7)]
    chunks.append(Chunk(f"Check the engine oil.{filler}", "Maintenance > Oil", 8, 8, 8))
    chunks.append(Chunk(f"1. Lift the arm.\n2. Pull the blade.{filler}", "Maintenance > Wipers", 7, 7, 7))
    chunks.append(Chunk(f"Company addresses.{filler}", "Information > Contacts", 9, 9, 9))
    sync_chunks(collection, chunks, lambda texts: [[1.0, 0.0]] * len(texts))
    return collection


@pytest.mark.parametrize(
    "text, profile, expected",
    [
        ("Check the engine oil.", EVERYONE, True),
        ("Check the engine oil.", HYBRID, False),
        ("Inflate to 32 psi.", HYBRID, False),
        ("Clean the mirrors.", HYBRID, True),
        ("Open the moonroof*.", EVERYONE, False),  # not every car has one
        ("Clear the snow first.", Profile(snowy_winters=False), False),
        ("Use the child seat anchors.", Profile(carries_children=False), False),
    ],
)
def test_profile_decides_which_passages_fit(text, profile, expected):
    assert fits(text, profile) is expected


@pytest.mark.parametrize(
    "tip, usable",
    [
        ("Check your wiper blades every 6 months.", True),
        ("Check your wiper blades every 12 months.", False),
        ("SKIP", False),
        ("", False),
        ("The passage says to check your blades.", False),
        ("Check your blades. See page 12.", False),
        ("Check the engine too.", False),
        ("word " * 61, False),
    ],
)
def test_bad_drafts_never_reach_the_reviewer(tip, usable):
    assert (problem(tip, PASSAGE, HYBRID) == "") is usable


def test_only_fitting_unused_passages_from_chosen_chapters(collection):
    found = candidates(collection, HYBRID, ["Maintenance"], set(), random.Random(1))
    assert len(found) == 6
    used = {found[0][0]}
    assert len(candidates(collection, HYBRID, ["Maintenance"], used, random.Random(1))) == 5


def test_drafts_carry_the_passage_page_and_rejected_ones_stay_away(collection, tmp_path):
    db = tmp_path / "test.db"
    config = load_config()
    llm = FakeLLM("Keep the glass clean.")

    assert draft_tips(collection, llm, config, HYBRID, db, "m") == 6
    drafts = get_tips(db, "m", "draft")
    assert {tip["pages"] for tip in drafts} == {f"p. {n}" for n in range(1, 7)}

    decide_tip(db, drafts[0]["id"], "rejected")
    assert draft_tips(collection, llm, config, HYBRID, db, "m") == 0
    assert len(get_tips(db, "m", "draft")) == 5


def test_a_person_cannot_mark_a_tip_as_sent(tmp_path):
    with pytest.raises(ValueError):
        decide_tip(tmp_path / "test.db", 1, "sent")


def test_profile_is_saved_and_replaced(tmp_path):
    db = tmp_path / "test.db"
    assert load_profile(db) is None
    save_profile(db, EVERYONE)
    save_profile(db, HYBRID)
    assert load_profile(db) == HYBRID


def test_page_saves_profile_then_reviews_a_tip(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from car_manual.db import add_draft

    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(manual_info, "load_manual_info", lambda: SAMPLE_INFO)
    db, manual = tmp_path / "car_manual.db", collection_name(load_config(), sample=False)
    page = AppTest.from_file(str(PROJECT_ROOT / "views" / "tips.py"), default_timeout=20).run()
    assert not page.exception
    assert "profile first" in page.info[0].value

    page.button[0].click().run()
    assert load_profile(db) is not None

    for n in (1, 2):
        add_draft(db, manual=manual, chunk_id=str(n), text=f"Tip {n}", pages="p. 4", section="Tires", passage="x")
    page.run()
    page.button(key="approved-1").click().run()
    page.button(key="rejected-2").click().run()
    assert not page.exception
    assert [tip["text"] for tip in get_tips(db, manual, "approved")] == ["Tip 1"]
    assert "Tip 1" in page.code[0].value  # the preview of the next email
