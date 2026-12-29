"""Check search on its own: do the right pages come back, and with what scores?

Run with: python evals/check_search.py
"""

import sys
import tomllib
from pathlib import Path

from car_manual.config import DATA_DIR, load_config
from car_manual.llm import LocalLLM
from car_manual.prepare import collection_name
from car_manual.search import search
from car_manual.store import open_collection

QUESTIONS = Path(__file__).with_name("search_questions.toml")


def main() -> None:
    config = load_config()
    llm = LocalLLM(config)
    collection = open_collection(DATA_DIR / "chroma", collection_name(config, sample=False))
    questions = tomllib.loads(QUESTIONS.read_text(encoding="utf-8"))

    print("IN THE MANUAL\nrank  best score  question -> top pages")
    hits, first, lowest = 0, 0, 1.0
    for item in questions["in_manual"]:
        found = search(item["question"], collection, llm.embed_question, config.top_k)
        ranks = [
            rank
            for rank, passage in enumerate(found, start=1)
            if passage.covers(item["pages"]) and item.get("contains", "") in passage.text
        ]
        hits += bool(ranks)
        first += ranks[:1] == [1]
        lowest = min(lowest, found[0].score)
        pages = ", ".join(passage.pages for passage in found)
        print(f"{ranks[0] if ranks else 'MISS':>4}  {found[0].score:.3f}       {item['question']}")
        print(f"{'':18}-> {pages} (correct: {item['pages']})")

    print("\nNOT IN THE MANUAL\n      best score  question -> top page")
    highest = 0.0
    for item in questions["not_in_manual"]:
        best = search(item["question"], collection, llm.embed_question, config.top_k)[0]
        highest = max(highest, best.score)
        print(f"      {best.score:.3f}       {item['question']}")
        print(f"{'':18}-> {best.pages} {best.section}")

    total = len(questions["in_manual"])
    print(f"\nCorrect passage in top {config.top_k}: {hits}/{total}, in first place: {first}/{total}")
    print(f"Lowest best score, in the manual     : {lowest:.3f}")
    print(f"Highest best score, not in the manual: {highest:.3f}")
    print(f"Threshold in config.toml             : {config.min_score}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
