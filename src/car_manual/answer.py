"""Milestone 4: answer a question from the manual, with page numbers, or decline.

Run with: python -m car_manual.answer "How do I jump start the car?"
     add: --sample to use the invented sample manual
          --show-prompt to see exactly what the LLM is sent
"""

import argparse
import re
import sys
from dataclasses import dataclass, field

from car_manual.config import DATA_DIR, Config, load_config
from car_manual.llm import LocalLLM, OllamaError
from car_manual.manual_info import ManualInfo, load_manual_info
from car_manual.prepare import collection_name
from car_manual.search import Passage, search
from car_manual.store import open_collection

NOT_FOUND = "NOT_IN_MANUAL"

RULES = """You answer questions about a car using passages from its owner's manual.
This manual covers only: {covers}.

Rules:
1. Use only facts stated in the passages. Never use your own knowledge.
2. End every sentence and every step with the number of the passage it came from, like [2].
3. Copy numbers and units exactly as written. If figures differ by model, engine or wheel \
size, say which one each figure is for.
4. For a procedure, use numbered steps. Keep every step, in the order given in the passages.
5. Include any WARNING in the passages that matters for the question.
6. If the passages do not answer the question, reply with only {not_found}. Do the same for \
a yes or no question when the passages do not state the answer. Example: asked "Does it have a \
heated steering wheel?" with no passage about one, reply {not_found}, not "No".
7. If the passages answer only part of the question, give that part and say which part or \
model it covers. You see only a few passages, so never say what the manual lacks.
8. Keep it short and plain."""


@dataclass(frozen=True)
class Answer:
    text: str
    passages: list[Passage] = field(default_factory=list)  # everything search found
    cited: list[int] = field(default_factory=list)  # which of them the answer cites, from 1
    declined: str = ""  # why there is no answer; empty when there is one

    @property
    def best_score(self) -> float | None:
        return max((passage.score for passage in self.passages), default=None)


def build_prompt(question: str, passages: list[Passage], info: ManualInfo) -> tuple[str, str]:
    """Return the system message (the rules) and the user message (passages + question)."""
    parts = [
        f"[{number}] {passage.section}\n{passage.text}"
        for number, passage in enumerate(passages, start=1)
    ]
    system = RULES.format(covers=info.covers, not_found=NOT_FOUND)
    return system, "Passages:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"


def cited_numbers(text: str) -> list[int]:
    """Find citations such as [2] or [1, 3], in order, without repeats."""
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
    return list(dict.fromkeys(int(number) for group in groups for number in group.split(",")))


def answer_question(
    question: str, collection, llm: LocalLLM, config: Config, info: ManualInfo
) -> Answer:
    # Check 1: words we know this manual does not cover. No model is involved.
    if word := info.uncovered_word(question):
        return Answer(
            f'This manual has no information about "{word}". It covers only {info.covers}.',
            declined="not covered by this manual",
        )

    # Check 2: nothing in the manual is close enough to the question.
    passages = search(question, collection, llm.embed_question, config.top_k)
    if passages[0].score < config.min_score:
        return Answer(
            "I could not find this in the manual.",
            passages,
            declined=f"best score {passages[0].score:.3f} is below {config.min_score}",
        )

    # Search orders passages by score. Put them back in manual order, or the LLM can
    # tell someone to restart an overheated engine before checking the coolant.
    passages = sorted(passages, key=lambda passage: passage.position)
    system, prompt = build_prompt(question, passages, info)
    text = llm.chat(prompt, system=system).text

    # Check 3: the LLM read the passages and says they do not answer the question.
    if NOT_FOUND in text:
        return Answer(
            "I found related pages, but they do not answer this question.",
            passages,
            declined="the LLM found no answer in the passages",
        )

    # The model sometimes writes (2) when asked for [2].
    if not cited_numbers(text):
        text = re.sub(r"\((\d)\)", r"[\1]", text)

    # Check 4: an answer must point to passages it was really given.
    cited = cited_numbers(text)
    if not cited or not all(1 <= number <= len(passages) for number in cited):
        return Answer(
            "I could not back up an answer with pages from the manual.",
            passages,
            declined="the LLM's answer had missing or invalid citations",
        )
    return Answer(text, passages, cited)


def with_pages(answer: Answer) -> str:
    """Replace passage numbers with page numbers: "[2]" becomes "(p. 577)"."""

    def pages(match: re.Match) -> str:
        found = [answer.passages[n - 1].pages for n in cited_numbers(match.group())]
        return f"({', '.join(dict.fromkeys(found))})"

    return re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", pages, answer.text)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the manual a question.")
    parser.add_argument("question")
    parser.add_argument("--sample", action="store_true", help="use the invented sample manual")
    parser.add_argument("--show-prompt", action="store_true", help="show what the LLM is sent")
    args = parser.parse_args()

    config = load_config()
    llm = LocalLLM(config)
    try:
        info = load_manual_info(args.sample)
        collection = open_collection(DATA_DIR / "chroma", collection_name(config, args.sample))
        answer = answer_question(args.question, collection, llm, config, info)
    except (FileNotFoundError, ValueError, OllamaError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.show_prompt and answer.passages:
        print("\n\n".join(build_prompt(args.question, answer.passages, info)))
        print("\n" + "=" * 70 + "\n")

    if answer.declined:
        print(f"{answer.text}\n\n(Declined: {answer.declined})")
        return 0

    print(with_pages(answer))
    print(f"\nThis manual covers only: {info.covers}")
    print("\nSource passages:")
    for number in answer.cited:
        passage = answer.passages[number - 1]
        print(f"\n--- {passage.pages} | {passage.section} | score {passage.score:.3f}")
        print(passage.text)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
