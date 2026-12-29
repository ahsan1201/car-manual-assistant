import ollama
import pytest

from car_manual.config import load_config
from car_manual.llm import LocalLLM, OllamaError


class FakeClient:
    """Stands in for Ollama: records each request and returns a fixed response."""

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.request = None

    def _respond(self, **kwargs):
        self.request = kwargs
        if self.error:
            raise self.error
        return self.response

    chat = embed = _respond


CHAT_RESPONSE = {
    "message": {"content": "  Hello.  "},
    "prompt_eval_count": 12,
    "eval_count": 40,
    "eval_duration": 2_000_000_000,  # 2 seconds in nanoseconds
}


def test_chat_returns_clean_text_and_speed():
    reply = LocalLLM(load_config(), FakeClient(CHAT_RESPONSE)).chat("Hi")
    assert reply.text == "Hello."
    assert reply.tokens_per_second == 20.0


def test_chat_sends_config_and_puts_system_message_first():
    config = load_config()
    client = FakeClient(CHAT_RESPONSE)
    LocalLLM(config, client).chat("Hi", system="Be brief")
    assert client.request["model"] == config.chat_model
    assert client.request["options"]["temperature"] == config.temperature
    assert client.request["options"]["num_ctx"] == config.context_tokens
    assert [m["role"] for m in client.request["messages"]] == ["system", "user"]


def test_embed_returns_one_vector_per_text():
    client = FakeClient({"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
    assert LocalLLM(load_config(), client).embed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]


def test_stopped_server_gives_helpful_error():
    client = FakeClient(error=ConnectionError())
    with pytest.raises(OllamaError, match="Start the Ollama app"):
        LocalLLM(load_config(), client).chat("Hi")


def test_missing_model_says_what_to_pull():
    client = FakeClient(error=ollama.ResponseError("not found", 404))
    with pytest.raises(OllamaError, match="ollama pull nomic-embed-text"):
        LocalLLM(load_config(), client).embed(["a"])


@pytest.mark.ollama
def test_real_ollama_replies_and_embeds():
    llm = LocalLLM(load_config())
    assert llm.chat("Reply with the single word: ready").text
    assert len(llm.embed(["tire pressure"])[0]) == 768


def test_chunks_and_questions_get_different_prefixes():
    client = FakeClient({"embeddings": [[0.1]]})
    llm = LocalLLM(load_config(), client)
    llm.embed_chunks(["Check the tires."])
    assert client.request["input"] == ["search_document: Check the tires."]
    llm.embed_question("How often?")
    assert client.request["input"] == ["search_query: How often?"]
