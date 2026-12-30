"""Load config.toml into one typed, read-only object."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.toml"
DATA_DIR = PROJECT_ROOT / "data"  # ignored by Git


@dataclass(frozen=True)
class Config:
    host: str
    chat_model: str
    embed_model: str
    temperature: float
    context_tokens: int
    chunk_tokens: int
    overlap_tokens: int
    top_k: int
    min_score: float
    drafts_per_batch: int
    tip_chapters: list[str]

    def __post_init__(self) -> None:
        # An overlap as big as the chunk would never move forward through the text.
        if not 0 <= self.overlap_tokens < self.chunk_tokens:
            raise ValueError("overlap_tokens must be at least 0 and less than chunk_tokens")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")


def load_config(path: Path = CONFIG_PATH) -> Config:
    with open(path, "rb") as f:
        sections = tomllib.load(f)
    return Config(
        **sections["ollama"], **sections["chunking"], **sections["search"], **sections["tips"]
    )
