import pytest

from car_manual.extract import extract_blocks
from car_manual.sample import make_sample_manual


@pytest.fixture(scope="module")
def blocks(tmp_path_factory):
    return extract_blocks(make_sample_manual(tmp_path_factory.mktemp("sample") / "sample.pdf"))


def find(blocks, text):
    matches = [block for block in blocks if text in block.text]
    assert len(matches) == 1, f"{text!r} found {len(matches)} times"
    return matches[0]


def test_text_keeps_its_page_and_section(blocks):
    step = find(blocks, "Push the latch plate")
    assert step.page == 2
    assert step.section == ("Safe Driving", "Seat Belts", "Fastening a Seat Belt")


def test_headers_page_numbers_and_contents_are_removed(blocks):
    texts = [block.text for block in blocks]
    assert not any(" > " in text for text in texts)  # the running header
    assert not any(text.isdigit() for text in texts)
    assert min(block.page for block in blocks) == 2  # page 1 is the contents page


def test_warning_box_joins_the_section_it_is_about(blocks):
    warning = find(blocks, "A loose seat belt")
    assert warning.kind == "warning"
    assert warning.text.startswith("WARNING: ")
    assert warning.section[-1] == "Fastening a Seat Belt"
    assert warning.topic == ""


def test_sidebar_notes_are_marked_as_notes(blocks):
    note = find(blocks, "press the red button")
    assert (note.kind, note.section[-1]) == ("note", "Fastening a Seat Belt")


def test_figures_stay_with_the_right_model(blocks):
    assert find(blocks, "35 psi").section[-1] == "City models"
    assert find(blocks, "38 psi").section[-1] == "Touring models"
    assert find(blocks, "3.6 US qt").section[-1] == "City models"


def test_label_above_a_main_heading_covers_that_section(blocks):
    assert find(blocks, "cannot tow").topic == "City models"
    assert find(blocks, "1,500 lbs").section[-2:] == ("Towing a Trailer", "Touring models")
