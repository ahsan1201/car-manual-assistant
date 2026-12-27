"""Milestone 1 check: can Python get a reply and a vector from Ollama?

Run with: python -m car_manual.hello
"""

import sys

from car_manual.config import load_config
from car_manual.llm import LocalLLM, OllamaError


def main() -> int:
    config = load_config()
    llm = LocalLLM(config)
    question = "In one sentence, what is a car owner's manual for?"
    text = "Check the tire pressure monthly."

    try:
        reply = llm.chat(question)
        vector = llm.embed([text])[0]
    except OllamaError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Chat model : {config.chat_model}")
    print(f"Question   : {question}")
    print(f"Reply      : {reply.text}")
    print(f"Tokens     : {reply.prompt_tokens} in, {reply.answer_tokens} out")
    print(f"Speed      : {reply.tokens_per_second:.1f} tokens per second")
    print()
    print(f"Embed model: {config.embed_model}")
    print(f"Text       : {text}")
    print(f"Vector     : {len(vector)} numbers, starting {[round(n, 4) for n in vector[:5]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
