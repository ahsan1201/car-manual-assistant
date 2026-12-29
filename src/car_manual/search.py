"""Milestone 3: find the passages closest in meaning to a question. No LLM here.

Run with: python -m car_manual.search "How do I jump start the car?"
     add: --sample to search the invented sample manual instead
"""

import argparse
import sys
from dataclasses import dataclass

from car_manual.config import DATA_DIR, load_config
from car_manual.llm import LocalLLM, OllamaError
from car_manual.prepare import collection_name
from car_manual.store import open_collection


@dataclass(frozen=True)
class Passage:
    text: str
    section: str
    page_start: int
    page_end: int
    pdf_page: int
    score: float  # cosine similarity: 1 means the same direction, 0 means unrelated
    position: int = 0  # place in the manual, counting chunks from the start

    @property
    def pages(self) -> str:
        if self.page_start < 1:  # printed page numbers begin after the cover
            return "front cover"
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"

    def covers(self, pages: list[int]) -> bool:
        return any(self.page_start <= page <= self.page_end for page in pages)


def search(question: str, collection, embed_question, top_k: int) -> list[Passage]:
    """Return the top_k closest passages, best first."""
    if collection.count() == 0:
        raise ValueError("The manual is not prepared yet. Run: python -m car_manual.prepare")
    found = collection.query(
        query_embeddings=[embed_question(question)],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    # Chroma returns one list per question, and we asked one question.
    rows = zip(found["documents"][0], found["metadatas"][0], found["distances"][0])
    # Chroma gives a distance (0 = same), so flip it into a similarity score.
    return [Passage(text=text, score=1 - distance, **meta) for text, meta, distance in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the manual without an LLM.")
    parser.add_argument("question")
    parser.add_argument("--sample", action="store_true", help="use the invented sample manual")
    args = parser.parse_args()

    config = load_config()
    collection = open_collection(DATA_DIR / "chroma", collection_name(config, args.sample))
    try:
        passages = search(
            args.question, collection, LocalLLM(config).embed_question, config.top_k
        )
    except (ValueError, OllamaError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    for rank, passage in enumerate(passages, start=1):
        print(f"{rank}. score {passage.score:.3f} | {passage.pages} | {passage.section}")
        preview = passage.text.replace("\n", " ")
        print(f"   {preview[:200]}{'...' if len(preview) > 200 else ''}\n")
    if passages[0].score < config.min_score:
        print(f"Best score is below {config.min_score}, so the assistant would decline.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
