from dataclasses import replace

import chromadb
import pytest
from chromadb.config import Settings

from car_manual.chunk import Chunk
from car_manual.config import load_config
from car_manual.llm import LocalLLM
from car_manual.prepare import prepare
from car_manual.sample import make_sample_manual
from car_manual.search import Passage, search
from car_manual.store import SEARCH_CANDIDATES, open_collection, sync_chunks

# Hand-made vectors, so we know exactly which text should win.
VECTORS = {
    "Tires\nCheck the tires.": [1.0, 0.0],
    "Tires\nRotate the tires.": [0.8, 0.6],
    "Tires\nPair a phone.": [0.0, 1.0],
}


@pytest.fixture
def collection(tmp_path):
    collection = open_collection(tmp_path / "chroma", "test-manual")
    chunks = [
        Chunk(key.split("\n")[1], "Tires", page, page, page + 2)
        for page, key in enumerate(VECTORS, start=1)
    ]
    sync_chunks(collection, chunks, lambda texts: [VECTORS[text] for text in texts])
    return collection


def test_closest_passage_comes_first_with_its_page_and_score(collection):
    found = search("tires?", collection, lambda question: [1.0, 0.0], top_k=2)
    assert [passage.text for passage in found] == ["Check the tires.", "Rotate the tires."]
    assert [passage.score for passage in found] == pytest.approx([1.0, 0.8], abs=1e-5)
    assert (found[0].page_start, found[0].pdf_page) == (1, 3)


def test_unprepared_manual_gives_helpful_error(tmp_path):
    empty = open_collection(tmp_path / "chroma", "empty-manual")
    with pytest.raises(ValueError, match="car_manual.prepare"):
        search("tires?", empty, lambda question: [1.0, 0.0], top_k=2)


def test_older_collection_gets_the_thorough_search_setting(tmp_path):
    client = chromadb.PersistentClient(str(tmp_path), Settings(anonymized_telemetry=False))
    client.create_collection("old", configuration={"hnsw": {"space": "cosine"}})
    open_collection(tmp_path, "old")
    settings = open_collection(tmp_path, "old").configuration["hnsw"]
    assert (settings["ef_search"], settings["space"]) == (SEARCH_CANDIDATES, "cosine")


def test_page_ranges():
    passage = Passage("", "", page_start=4, page_end=5, pdf_page=6, score=1.0)
    assert passage.pages == "pp. 4-5"
    assert passage.covers([5, 90])
    assert not passage.covers([6])
    assert replace(passage, page_start=0).pages == "front cover"


@pytest.mark.ollama
def test_real_model_finds_the_right_sample_page(tmp_path):
    config = load_config()
    llm = LocalLLM(config)
    pdf = make_sample_manual(tmp_path / "sample.pdf")
    prepare(pdf, "sample-test", config, llm.embed_chunks, data_dir=tmp_path)
    collection = open_collection(tmp_path / "chroma", "sample-test")
    best = search("How do I change a flat?", collection, llm.embed_question, top_k=3)[0]
    assert best.page_start == 5
