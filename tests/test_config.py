from dataclasses import replace

import pytest

from car_manual.config import load_config


def test_project_config_loads():
    config = load_config()
    assert config.chat_model
    assert config.embed_model
    assert config.chunk_tokens > config.overlap_tokens


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError, match="overlap_tokens"):
        replace(load_config(), chunk_tokens=50, overlap_tokens=50)


def test_top_k_must_be_positive():
    with pytest.raises(ValueError, match="top_k"):
        replace(load_config(), top_k=0)
