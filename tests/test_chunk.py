from dataclasses import replace

from car_manual.chunk import count_tokens, make_chunks
from car_manual.extract import Block


def block(text, kind="text", section=("Tires",), topic="", page=1):
    return Block(text, kind, section, topic, page, page + 2)


def sentences(count, word="word"):
    """Each sentence is 40 characters, which we count as about 10 tokens."""
    return [f"{word}{n:03d} ".ljust(39, "x") + "." for n in range(count)]


def test_chunks_never_mix_sections():
    chunks = make_chunks([block("35 psi", section=("City",)), block("38 psi", section=("Touring",))], 400, 50)
    assert [(c.section, c.text) for c in chunks] == [("City", "35 psi"), ("Touring", "38 psi")]


def test_long_text_is_split_near_the_limit():
    chunks = make_chunks([block(s) for s in sentences(100)], 400, 50)
    assert len(chunks) == 3
    assert all(count_tokens(c.text) <= 450 for c in chunks)


def test_next_chunk_repeats_the_end_of_the_last_one():
    chunks = make_chunks([block(s) for s in sentences(60)], 400, 50)
    assert chunks[0].text.splitlines()[-5:] == chunks[1].text.splitlines()[:5]


def test_a_warning_is_repeated_when_its_steps_are_split():
    steps = [block(s) for s in sentences(60)]
    chunks = make_chunks([*steps, block("WARNING: Hot!", kind="warning")], 400, 50)
    assert len(chunks) == 2
    assert all("WARNING: Hot!" in c.text for c in chunks)


def test_a_chunk_covers_at_most_two_pages():
    chunks = make_chunks([block(f"Page {n}", page=n) for n in range(1, 6)], 400, 0)
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 2), (3, 4), (5, 5)]


def test_id_changes_with_content_page_or_section():
    chunk = make_chunks([block("Check the tires.")], 400, 50)[0]
    assert chunk.id == replace(chunk).id
    others = [
        replace(chunk, text="Check the oil."),
        replace(chunk, page_start=9),
        replace(chunk, section="Oil"),
    ]
    assert len({chunk.id, *(other.id for other in others)}) == 4


def test_a_new_topic_starts_clean():
    blocks = [block("Back-up light: 16 W", topic="Light Bulbs"), block("Front: 32 psi", topic="Tire")]
    chunks = make_chunks(blocks, 400, 50)
    assert [c.text for c in chunks] == ["[Light Bulbs]\nBack-up light: 16 W", "[Tire]\nFront: 32 psi"]
