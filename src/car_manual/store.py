"""Step 3 of preparing the manual: keep Chroma in step with the chunks."""

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings

from car_manual.chunk import Chunk

BATCH_SIZE = 32

# Chroma's index (HNSW) is a shortcut that can miss good matches: with the default of
# 100 it skipped the spark plug table. Considering more candidates than we have chunks
# makes the search thorough, and it still takes about a millisecond.
SEARCH_CANDIDATES = 2000


@dataclass(frozen=True)
class SyncResult:
    added: int
    unchanged: int
    deleted: int


def open_collection(folder: Path, name: str):
    """Open one manual's collection, which is like a table that stores vectors."""
    client = chromadb.PersistentClient(str(folder), Settings(anonymized_telemetry=False))
    # Cosine compares the direction of two vectors, which is what carries the meaning.
    collection = client.get_or_create_collection(
        name,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine", "ef_search": SEARCH_CANDIDATES}},
    )
    # A collection made with an older setting keeps it, so update it here.
    if collection.configuration["hnsw"]["ef_search"] != SEARCH_CANDIDATES:
        collection.modify(configuration={"hnsw": {"ef_search": SEARCH_CANDIDATES}})
    return collection


def _metadata(chunk: Chunk, position: int) -> dict:
    return {
        "section": chunk.section,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "pdf_page": chunk.pdf_page,
        "position": position,
    }


def sync_chunks(collection, chunks: list[Chunk], embed, on_progress=None) -> SyncResult:
    """Add new chunks, skip unchanged ones and delete ones no longer in the manual.

    IDs are fingerprints of the content, so comparing IDs is enough to know
    what changed. `embed` turns a list of texts into a list of vectors.
    """
    if not chunks:
        raise ValueError("No chunks to store. Refusing to empty the collection.")

    rows = collection.get(include=["metadatas"])
    stored = dict(zip(rows["ids"], rows["metadatas"]))
    metadata = {chunk.id: _metadata(chunk, position) for position, chunk in enumerate(chunks)}
    new = [chunk for chunk in chunks if chunk.id not in stored]
    stale = list(stored.keys() - metadata.keys())

    # An edit elsewhere can shift a chunk's position. That needs no new vector.
    moved = [id for id in metadata.keys() & stored.keys() if metadata[id] != stored[id]]
    for start in range(0, len(moved), 1000):
        ids = moved[start : start + 1000]
        collection.update(ids=ids, metadatas=[metadata[id] for id in ids])

    for start in range(0, len(new), BATCH_SIZE):
        batch = new[start : start + BATCH_SIZE]
        collection.add(
            ids=[chunk.id for chunk in batch],
            embeddings=embed([chunk.text_to_embed for chunk in batch]),
            documents=[chunk.text for chunk in batch],
            metadatas=[metadata[chunk.id] for chunk in batch],
        )
        if on_progress:
            on_progress(start + len(batch), len(new))

    # Delete last, so a failure halfway never leaves us with less than before.
    for start in range(0, len(stale), 1000):
        collection.delete(ids=stale[start : start + 1000])
    return SyncResult(added=len(new), unchanged=len(chunks) - len(new), deleted=len(stale))
