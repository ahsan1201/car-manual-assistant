import hashlib
from contextlib import closing

import pytest

from car_manual.chunk import Chunk
from car_manual.config import load_config
from car_manual.db import connect
from car_manual.prepare import find_manual, prepare
from car_manual.sample import make_sample_manual
from car_manual.store import open_collection, sync_chunks


class FakeEmbedder:
    """Makes a small vector from each text's hash, and remembers what it was sent."""

    def __init__(self):
        self.seen = []

    def __call__(self, texts):
        self.seen += texts
        return [[b / 255 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]


def chunk(text, page=1):
    return Chunk(text, "Tires", page, page, page)


@pytest.fixture
def collection(tmp_path):
    return open_collection(tmp_path / "chroma", "test-manual")


def test_second_run_adds_nothing(tmp_path):
    pdf = make_sample_manual(tmp_path / "sample.pdf")
    embed = FakeEmbedder()
    first = prepare(pdf, "sample-test", load_config(), embed, data_dir=tmp_path)
    embedded = len(embed.seen)
    second = prepare(pdf, "sample-test", load_config(), embed, data_dir=tmp_path)

    assert first.added == embedded > 0
    assert (second.added, second.unchanged, second.deleted) == (0, first.added, 0)
    assert len(embed.seen) == embedded  # the model was not called again
    with closing(connect(tmp_path / "car_manual.db")) as db:
        rows = db.execute("SELECT * FROM manuals").fetchall()
    assert [(row["name"], row["chunk_count"]) for row in rows] == [("sample-test", first.added)]


def test_changed_chunk_is_replaced_and_the_rest_is_kept(collection):
    embed = FakeEmbedder()
    sync_chunks(collection, [chunk("a"), chunk("b")], embed)
    result = sync_chunks(collection, [chunk("a"), chunk("b, edited")], embed)
    assert (result.added, result.unchanged, result.deleted) == (1, 1, 1)
    assert sorted(collection.get()["documents"]) == ["a", "b, edited"]


def test_moved_chunk_gets_its_new_position_without_embedding(collection):
    embed = FakeEmbedder()
    sync_chunks(collection, [chunk("b")], embed)
    result = sync_chunks(collection, [chunk("a"), chunk("b")], embed)
    assert result.unchanged == 1
    assert embed.seen == ["Tires\nb", "Tires\na"]
    rows = collection.get()
    positions = dict(zip(rows["documents"], (meta["position"] for meta in rows["metadatas"])))
    assert positions == {"a": 0, "b": 1}


def test_page_and_section_are_stored(collection):
    sync_chunks(collection, [chunk("a", page=7)], FakeEmbedder())
    metadata = collection.get()["metadatas"][0]
    assert (metadata["page_start"], metadata["section"]) == (7, "Tires")


def test_an_empty_manual_never_wipes_the_collection(collection):
    sync_chunks(collection, [chunk("a")], FakeEmbedder())
    with pytest.raises(ValueError, match="Refusing"):
        sync_chunks(collection, [], FakeEmbedder())
    assert collection.count() == 1


def test_find_manual_wants_exactly_one_pdf(tmp_path):
    with pytest.raises(FileNotFoundError, match="found 0"):
        find_manual(tmp_path)
