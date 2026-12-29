"""The only module that talks to Ollama."""

from dataclasses import dataclass

import ollama

from car_manual.config import Config


class OllamaError(RuntimeError):
    """Ollama failed, with a message that says how to fix it."""


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    answer_tokens: int
    tokens_per_second: float


class LocalLLM:
    def __init__(self, config: Config, client=None):
        self.config = config
        # Tests pass in a fake client, so they run without Ollama.
        self.client = client or ollama.Client(host=config.host)

    def chat(self, question: str, system: str = "") -> Reply:
        """Send one question to the chat model and return its reply."""
        messages = [{"role": "user", "content": question}]
        if system:
            messages.insert(0, {"role": "system", "content": system})

        response = self._call(
            self.client.chat,
            model=self.config.chat_model,
            messages=messages,
            options={
                "temperature": self.config.temperature,
                "num_ctx": self.config.context_tokens,
            },
        )
        answer_tokens = response["eval_count"]
        seconds = response["eval_duration"] / 1e9  # Ollama reports nanoseconds
        return Reply(
            text=response["message"]["content"].strip(),
            prompt_tokens=response["prompt_eval_count"],
            answer_tokens=answer_tokens,
            tokens_per_second=answer_tokens / seconds if seconds else 0.0,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Turn each text into a vector: a list of numbers for its meaning."""
        response = self._call(self.client.embed, model=self.config.embed_model, input=texts)
        return [list(vector) for vector in response["embeddings"]]

    # nomic-embed-text was trained with these prefixes and needs them to work well.
    def embed_chunks(self, texts: list[str]) -> list[list[float]]:
        return self.embed([f"search_document: {text}" for text in texts])

    def embed_question(self, question: str) -> list[float]:
        return self.embed([f"search_query: {question}"])[0]

    def _call(self, method, **kwargs):
        """Call Ollama, turning the two common failures into helpful messages."""
        try:
            return method(**kwargs)
        except ConnectionError as error:
            raise OllamaError(
                f"Cannot reach Ollama at {self.config.host}. Start the Ollama app and try again."
            ) from error
        except ollama.ResponseError as error:
            if error.status_code == 404:
                model = kwargs["model"]
                raise OllamaError(
                    f"Model {model!r} is not downloaded. Run: ollama pull {model}"
                ) from error
            raise OllamaError(f"Ollama returned an error: {error.error}") from error
