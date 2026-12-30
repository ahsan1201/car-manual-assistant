"""Milestone 7: email one approved tip. Safe to run again: it sends at most once a day.

See the next email without sending it: python -m car_manual.daily_tip --preview
Send it now, if none went out today  : python -m car_manual.daily_tip
"""

import argparse
import logging
import smtplib
import ssl
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from email.message import EmailMessage
from pathlib import Path

from car_manual.config import DATA_DIR, PROJECT_ROOT, load_config
from car_manual.db import (
    Profile,
    claim_day,
    confirm_sent,
    get_tips,
    load_profile,
    release_day,
    sent_on,
)
from car_manual.manual_info import load_manual_info
from car_manual.prepare import collection_name
from car_manual.tips import fits

log = logging.getLogger("daily_tip")

# The server answered and said no, so nothing was delivered and trying again is safe.
REFUSED = (smtplib.SMTPResponseException, smtplib.SMTPRecipientsRefused)


@dataclass(frozen=True)
class EmailSettings:
    host: str
    port: int
    sender: str
    recipient: str
    password: str = field(repr=False)  # so it can never be printed by accident


def load_email_settings(path: Path = PROJECT_ROOT / ".env") -> EmailSettings:
    if not path.exists():
        raise ValueError("There is no .env file. Copy .env.example to .env and fill it in.")
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    names = ("SMTP_HOST", "SMTP_PORT", "EMAIL_FROM", "EMAIL_TO", "EMAIL_PASSWORD")
    if missing := [name for name in names if not values.get(name)]:
        raise ValueError(f"Fill in {', '.join(missing)} in .env.")
    host, port, sender, recipient, password = (values[name] for name in names)
    return EmailSettings(host, int(port), sender, recipient, password)


def next_tip(db_path: Path, manual: str, profile: Profile):
    """The tip approved longest ago that still fits the profile, or None."""
    for tip in get_tips(db_path, manual, "approved"):
        if fits(f"{tip['section']}\n{tip['passage']}", profile):
            return tip
    return None


def make_email(tip, profile: Profile, covers: str) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = f"Car tip: {tip['section'].split(' > ')[-1]}"
    message.set_content(
        f"Today's tip for {profile.name}:\n\n"
        f"{tip['text']}\n\n"
        f"Source: owner's manual, {tip['pages']} ({tip['section']})\n"
        f"The manual covers: {covers}\n"
    )
    return message


def connect_smtp(settings: EmailSettings) -> smtplib.SMTP_SSL:
    server = smtplib.SMTP_SSL(
        settings.host, settings.port, timeout=30, context=ssl.create_default_context()
    )
    try:
        server.login(settings.sender, settings.password)
    except Exception:
        server.close()
        raise
    return server


def send_daily_tip(
    db_path: Path,
    manual: str,
    covers: str,
    settings: EmailSettings,
    today: date,
    connect: Callable = connect_smtp,
) -> str:
    """Send at most one tip for `today` and say what happened."""
    day = today.isoformat()
    if sent_on(db_path, day):
        return "already sent today"
    profile = load_profile(db_path) or Profile()
    tip = next_tip(db_path, manual, profile)
    if tip is None:
        return "no approved tips left"

    message = make_email(tip, profile, covers)
    message["From"], message["To"] = settings.sender, settings.recipient

    server = connect(settings)  # if this fails, nothing was claimed and a rerun can try again
    try:
        # Claim the day first. If we crash after sending, a rerun must not send again.
        if not claim_day(db_path, day, tip["id"]):
            return "already sent today"
        try:
            server.send_message(message)
        except REFUSED:
            release_day(db_path, day, tip["id"])
            raise
        # Any other error leaves the day claimed: the email may have gone out.
        confirm_sent(db_path, day)
    finally:
        server.close()
    return f"sent tip {tip['id']}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Email today's tip.")
    parser.add_argument("--preview", action="store_true", help="show the next email, send nothing")
    args = parser.parse_args()

    # The scheduled job has no window, so it writes what happened to a file.
    DATA_DIR.mkdir(exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.FileHandler(DATA_DIR / "daily_tip.log", encoding="utf-8")
    ]
    if sys.stderr:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)

    db_path = DATA_DIR / "car_manual.db"
    try:
        manual = collection_name(load_config(), sample=False)
        covers = load_manual_info().covers
        if args.preview:
            profile = load_profile(db_path) or Profile()
            tip = next_tip(db_path, manual, profile)
            print(make_email(tip, profile, covers) if tip else "No approved tips yet.")
            return 0
        log.info(send_daily_tip(db_path, manual, covers, load_email_settings(), date.today()))
    except smtplib.SMTPAuthenticationError:
        log.error("not sent: the mail server refused the sign-in. Check .env.")
        return 1
    except (OSError, smtplib.SMTPException) as error:
        # The error's own text can hold an email address, so log only its type.
        log.error("not confirmed: %s", type(error).__name__)
        return 1
    except ValueError as error:
        log.error("not sent: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
