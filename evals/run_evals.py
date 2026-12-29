"""Milestone 6: score the assistant on 30 questions, for one or more chunk sizes.

Run with: python evals/run_evals.py                          (the size in config.toml)
      or: python evals/run_evals.py --chunk-tokens 400 200   (compare sizes)

Full answers are saved in data/evals/, which Git ignores because they quote the manual.
"""

import argparse
import json
import sys
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

from car_manual.answer import answer_question, with_pages
from car_manual.chunk import make_chunks
from car_manual.config import DATA_DIR, Config, load_config
from car_manual.extract import extract_blocks
from car_manual.llm import LocalLLM
from car_manual.manual_info import load_manual_info
from car_manual.prepare import collection_name, find_manual
from car_manual.scoring import Question, Score, score
from car_manual.search import search
from car_manual.store import open_collection, sync_chunks

QUESTIONS = Path(__file__).with_name("questions.toml")


class RememberingLLM(LocalLLM):
    """Reuses a reply when a prompt is identical, so a comparison costs less time."""

    replies: dict = {}

    def chat(self, question: str, system: str = ""):
        key = (system, question)
        if key not in self.replies:
            self.replies[key] = super().chat(question, system)
        return self.replies[key]


def load_questions() -> list[Question]:
    rows = tomllib.loads(QUESTIONS.read_text(encoding="utf-8"))["question"]
    return [
        Question(r["text"], r["kind"], tuple(r.get("pages", [])), tuple(r.get("expect", [])))
        for r in rows
    ]


def prepare_collection(config: Config, name: str, llm: LocalLLM):
    """Chunk the manual with this config into its own collection."""
    blocks = extract_blocks(find_manual(DATA_DIR / "raw"))
    chunks = make_chunks(blocks, config.chunk_tokens, config.overlap_tokens)
    collection = open_collection(DATA_DIR / "chroma", name)
    sync_chunks(collection, chunks, llm.embed_chunks)
    return collection


def run(config: Config, collection, llm: LocalLLM) -> list[tuple[Question, Score]]:
    info = load_manual_info()
    results, details = [], []
    print(f"\n=== {config.chunk_tokens}-token chunks, {collection.count()} in total ===")
    for question in load_questions():
        passages = search(question.text, collection, llm.embed_question, config.top_k)
        answer = answer_question(question.text, collection, llm, config, info)
        result = score(question, passages, answer, info.covers)
        results.append((question, result))
        details.append(
            {
                "question": question.text,
                "kind": question.kind,
                **asdict(result),
                "declined": answer.declined,
                "answer": with_pages(answer),
                "correct_pages": question.pages,
                "found_pages": [passage.pages for passage in passages],
            }
        )
        print(f"{verdict(question, result):32} {question.text}")

    path = DATA_DIR / "evals" / f"chunks-{config.chunk_tokens}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def verdict(question: Question, result: Score) -> str:
    if question.kind == "not_in_manual":
        return "ok, declined" if result.declined else "FAIL: should decline"
    if result.declined:
        return "FAIL: declined" + ("" if result.found else ", not found")
    problems = [
        name
        for name, bad in [
            ("not found", not result.found),
            ("wrong", not result.correct),
            ("citation", not result.cited_right),
            ("numbers", bool(result.stray_numbers)),
        ]
        if bad
    ]
    return "FAIL: " + ", ".join(problems) if problems else "ok"


def summarize(results: list[tuple[Question, Score]]) -> dict[str, str]:
    def rate(scores: list[Score], passed) -> str:
        return f"{sum(map(passed, scores))}/{len(scores)}"

    ordinary = [s for q, s in results if q.kind == "ordinary"]
    exact = [s for q, s in results if q.kind == "exact"]
    absent = [s for q, s in results if q.kind == "not_in_manual"]
    answerable = ordinary + exact
    answered = [s for s in answerable if not s.declined]
    return {
        "Right page in top 5": rate(answerable, lambda s: s.found),
        "Correct answers": rate(answerable, lambda s: s.correct),
        "  ordinary questions": rate(ordinary, lambda s: s.correct),
        "  exact terms": rate(exact, lambda s: s.correct),
        "Cites a correct page*": rate(answered, lambda s: s.cited_right),
        "All numbers in passages*": rate(answered, lambda s: not s.stray_numbers),
        "Declined when it should": rate(absent, lambda s: s.declined),
        "Declined when it should not": rate(answerable, lambda s: s.declined),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the assistant.")
    parser.add_argument("--chunk-tokens", type=int, nargs="+", metavar="N")
    args = parser.parse_args()
    base = load_config()
    llm = RememberingLLM(base)

    columns = {}
    for size in args.chunk_tokens or [base.chunk_tokens]:
        if size == base.chunk_tokens:
            config, name = base, collection_name(base, sample=False)
            collection = open_collection(DATA_DIR / "chroma", name)
        else:  # keep the overlap in proportion
            overlap = base.overlap_tokens * size // base.chunk_tokens
            config = replace(base, chunk_tokens=size, overlap_tokens=overlap)
            name = f"eval-{size}-{collection_name(base, sample=False)}"
            collection = prepare_collection(config, name, llm)
        columns[size] = summarize(run(config, collection, llm))

    print(f"\n{'':28}" + "".join(f"{f'{size} tokens':>12}" for size in columns))
    for label in next(iter(columns.values())):
        print(f"{label:28}" + "".join(f"{column[label]:>12}" for column in columns.values()))
    print("* of the questions it answered")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    main()
