"""Step 3 of preparing the manual: keep Chroma in step with the chunks."""

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings

from car_manual.chunk import Chunk

BATCH_SIZE = 32


@dataclass(frozen=True)
class SyncResult:
    added: int
    unchanged: int
    deleted: int


def open_collection(folder: Path, name: str):
    """Open one manual's collection, which is like a table that stores vectors."""
    client = chromadb.PersistentClient(str(folder), Settings(anonymized_telemetry=False))
    # Cosine compares the direction of two vectors, which is what carries the meaning.
    return client.get_or_create_collection(
        name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )


def sync_chunks(collection, chunks: list[Chunk], embed, on_progress=None) -> SyncResult:
    """Add new chunks, skip unchanged ones and delete ones no longer in the manual.

    IDs are fingerprints of the content, so comparing IDs is enough to know
    what changed. `embed` turns a list of texts into a list of vectors.
    """
    if not chunks:
        raise ValueError("No chunks to store. Refusing to empty the collection.")

    stored = set(collection.get(include=[])["ids"])
    new = [chunk for chunk in chunks if chunk.id not in stored]
    stale = list(stored - {chunk.id for chunk in chunks})

    for start in range(0, len(new), BATCH_SIZE):
        batch = new[start : start + BATCH_SIZE]
        collection.add(
            ids=[chunk.id for chunk in batch],
            embeddings=embed([chunk.text_to_embed for chunk in batch]),
            documents=[chunk.text for chunk in batch],
            metadatas=[
                {
                    "section": chunk.section,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "pdf_page": chunk.pdf_page,
                }
                for chunk in batch
            ],
        )
        if on_progress:
            on_progress(start + len(batch), len(new))

    # Delete last, so a failure halfway never leaves us with less than before.
    for start in range(0, len(stale), 1000):
        collection.delete(ids=stale[start : start + 1000])
    return SyncResult(added=len(new), unchanged=len(chunks) - len(new), deleted=len(stale))
