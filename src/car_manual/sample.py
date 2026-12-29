"""An invented manual, so tests and other people can run this without a real one.

The "Lumo Breeze" does not exist, and every figure is made up. The pages copy the
layout features our extractor looks for: a running header, page numbers, a chapter
tab, a sidebar of notes, warning boxes, and model labels.
"""

from pathlib import Path

import pymupdf

WIDTH, HEIGHT = 595, 420
MAIN, SIDE = 36, 366  # left edges of the main column and the sidebar
REGULAR, BOLD = "helv", "hebo"

# Each page is (chapter, running header, items). Each item is (style, text).
PAGES = [
    ("Contents", "Contents", [
        ("title", "Contents"),
        *[("body", f"{name} {'.' * 30} {page}") for name, page in [
            ("Seat Belts", 2), ("Starting the Vehicle", 3), ("Checking Tires", 4),
            ("If a Tire Goes Flat", 5), ("Specifications", 6), ("Towing", 8)]],
    ]),
    ("Safe Driving", "Seat Belts > Fastening a Seat Belt", [
        ("title", "Seat Belts"),
        ("heading", "Fastening a Seat Belt"),
        ("body", "1. Pull the belt out slowly."),
        ("body", "2. Push the latch plate into the buckle until it clicks."),
        ("body", "3. Pull up on the belt to remove any slack."),
        ("side", "Fastening a Seat Belt"),
        ("alert", "WARNING"),
        ("alert body", "A loose seat belt can cause serious injury"),
        ("alert body", "in a crash. Check every belt before driving."),
        ("note", "To release the belt, press the red button."),
    ]),
    ("Driving", "Starting > Starting the Vehicle", [
        ("title", "Starting"),
        ("heading", "Starting the Vehicle"),
        ("body", "1. Press and hold the brake pedal."),
        ("body", "2. Press the POWER button once."),
        ("body", "The green READY light comes on when the vehicle can be driven."),
        ("minor", "If the key battery is weak"),
        ("body", "Hold the key against the POWER button, then press the button."),
        ("side", "Starting the Vehicle"),
        ("note", "The engine may stay silent at first. This is normal."),
    ]),
    ("Maintenance", "Tires > Checking Tires", [
        ("title", "Tires"),
        ("heading", "Checking Tires"),
        ("body", "Check the pressure of all four tires once a month."),
        ("minor", "When to check"),
        ("body", "Check when the tires are cold. Wait three hours after driving."),
        ("minor", "Rotating the tires"),
        ("body", "Rotate the tires every 6,000 miles to help them wear evenly."),
        ("side", "Checking Tires"),
        ("alert", "WARNING"),
        ("alert body", "Worn or underinflated tires can fail"),
        ("alert body", "and cause a crash."),
        ("note", "Check the spare tire at the same time."),
    ]),
    ("Handling the Unexpected", "Flat Tire > If a Tire Goes Flat", [
        ("title", "Flat Tire"),
        ("heading", "If a Tire Goes Flat"),
        ("body", "1. Park on firm, level ground and turn on the hazard lights."),
        ("body", "2. Loosen each wheel nut by one turn."),
        ("body", "3. Raise the vehicle with the jack and change the wheel."),
        ("body", "4. Tighten the wheel nuts to 80 lbf-ft."),
        ("side", "If a Tire Goes Flat"),
        ("alert", "WARNING"),
        ("alert body", "Never get under a vehicle that is"),
        ("alert body", "supported only by a jack."),
    ]),
    ("Information", "Specifications", [
        ("title", "Specifications"),
        ("label", "City models"),
        ("minor", "Tire Pressure"),
        ("body", "Front: 35 psi. Rear: 33 psi."),
        ("minor", "Engine Oil"),
        ("body", "Type: 0W-16. Capacity with filter: 3.6 US qt."),
    ]),
    ("Information", "Specifications", [
        ("label", "Touring models"),
        ("minor", "Tire Pressure"),
        ("body", "Front: 38 psi. Rear: 36 psi."),
        ("minor", "Engine Oil"),
        ("body", "Type: 0W-20. Capacity with filter: 4.4 US qt."),
    ]),
    ("Towing", "Towing > Towing a Trailer", [
        ("title", "Towing"),
        ("label", "City models"),
        ("body", "This vehicle cannot tow a trailer."),
        ("label", "Touring models"),
        ("heading", "Towing a Trailer"),
        ("body", "The trailer and its load must weigh less than 1,500 lbs."),
    ]),
]

# style: (font, size, gap above the line, whether it goes in the sidebar)
STYLES = {
    "title": (REGULAR, 14, 24, False),
    "heading": (BOLD, 13, 24, False),
    "minor": (BOLD, 11, 22, False),
    "body": (REGULAR, 9, 12, False),
    "label": (REGULAR, 7, 14, False),
    "side": (BOLD, 11, 24, True),
    "alert": (BOLD, 14, 22, True),
    "alert body": (REGULAR, 9, 12, True),
    "note": (REGULAR, 8, 16, True),
}
WHITE_ON_BLACK = {"alert", "label"}


def make_sample_manual(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as pdf:
        for number, (chapter, header, items) in enumerate(PAGES, start=1):
            page = pdf.new_page(width=WIDTH, height=HEIGHT)
            page.insert_text((MAIN, 20), header, fontname=REGULAR, fontsize=7.5)
            page.insert_text((570, 407), str(number), fontname=REGULAR, fontsize=10)
            page.insert_text((582, 200), chapter, fontname=REGULAR, fontsize=8, rotate=90)
            _draw_items(page, items)
        # Leave out the creation time and random ID, so the file is always identical.
        pdf.set_metadata({})
        pdf.save(path, no_new_id=True)
    return path


def _draw_items(page, items: list[tuple[str, str]]) -> None:
    y = {False: 34, True: 50}  # how far down each column we are
    for style, text in items:
        font, size, gap, in_sidebar = STYLES[style]
        y[in_sidebar] += gap
        point = (SIDE if in_sidebar else MAIN, y[in_sidebar])
        color = (0, 0, 0)
        if style in WHITE_ON_BLACK:
            color = (1, 1, 1)
            width = pymupdf.get_text_length(text, font, size)
            box = (point[0] - 2, point[1] - size, point[0] + width + 2, point[1] + 3)
            page.draw_rect(box, fill=(0, 0, 0))
        page.insert_text(point, text, fontname=font, fontsize=size, color=color)
