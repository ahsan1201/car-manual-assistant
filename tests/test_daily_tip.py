"""The email job, with a fake mail server. No test can send a real email."""

import smtplib
from datetime import date

import pytest

from car_manual.daily_tip import EmailSettings, load_email_settings, send_daily_tip
from car_manual.db import Profile, add_draft, claim_day, decide_tip, get_tips, save_profile

SETTINGS = EmailSettings("smtp.example.com", 465, "me@example.com", "you@example.com", "secret")
MONDAY, TUESDAY = date(2026, 1, 5), date(2026, 1, 6)


class FakeServer:
    def __init__(self, error=None):
        self.error = error
        self.sent = []

    def __call__(self, settings):  # stands in for connect_smtp
        return self

    def send_message(self, message):
        if self.error:
            raise self.error
        self.sent.append(message)

    def close(self):
        pass


@pytest.fixture
def db(tmp_path):
    """Three tips: two approved, one still a draft."""
    path = tmp_path / "test.db"
    save_profile(path, Profile("Test car"))
    for n in (1, 2, 3):
        add_draft(path, manual="m", chunk_id=str(n), text=f"Tip {n}", pages=f"p. {n}", section="Tires", passage="x")
    decide_tip(path, 1, "approved")
    decide_tip(path, 2, "approved")
    return path


def send(db, server, day=MONDAY):
    return send_daily_tip(db, "m", "Example models", SETTINGS, day, connect=server)


def test_one_email_a_day_however_often_the_job_runs(db):
    server = FakeServer()
    assert send(db, server) == "sent tip 1"
    assert send(db, server) == "already sent today"
    assert send(db, server) == "already sent today"
    assert len(server.sent) == 1
    assert send(db, server, TUESDAY) == "sent tip 2"
    assert send(db, server, date(2026, 1, 7)) == "no approved tips left"  # tip 3 is a draft
    assert len(server.sent) == 2


def test_email_holds_the_tip_and_its_page(db):
    server = FakeServer()
    send(db, server)
    message = server.sent[0]
    assert (message["To"], message["Subject"]) == ("you@example.com", "Car tip: Tires")
    assert "Tip 1" in message.get_content() and "p. 1" in message.get_content()


def test_refused_email_can_be_tried_again_the_same_day(db):
    refused = FakeServer(smtplib.SMTPRecipientsRefused({}))
    with pytest.raises(smtplib.SMTPRecipientsRefused):
        send(db, refused)
    assert send(db, FakeServer()) == "sent tip 1"


def test_unclear_failure_is_not_repeated_that_day(db):
    """The connection dropped while sending, so the email may have arrived."""
    with pytest.raises(smtplib.SMTPServerDisconnected):
        send(db, FakeServer(smtplib.SMTPServerDisconnected()))
    again = FakeServer()
    assert send(db, again) == "already sent today"
    assert again.sent == []


def test_failed_sign_in_uses_up_neither_the_day_nor_the_tip(db):
    def refuse(settings):
        raise smtplib.SMTPAuthenticationError(535, b"no")

    with pytest.raises(smtplib.SMTPAuthenticationError):
        send(db, refuse)
    assert len(get_tips(db, "m", "approved")) == 2
    assert send(db, FakeServer()) == "sent tip 1"


def test_two_jobs_at_the_same_moment_cannot_both_claim_the_day(db):
    assert claim_day(db, "2026-01-05", 1)
    assert not claim_day(db, "2026-01-05", 2)
    assert [tip["id"] for tip in get_tips(db, "m", "approved")] == [2]


def test_tip_rejected_just_before_sending_is_not_sent(db):
    decide_tip(db, 1, "rejected")
    assert not claim_day(db, "2026-01-05", 1)
    assert send(db, FakeServer()) == "sent tip 2"


def test_settings_name_what_is_missing_and_never_show_the_password(tmp_path):
    env = tmp_path / ".env"
    with pytest.raises(ValueError, match=".env.example"):
        load_email_settings(env)
    env.write_text("SMTP_HOST=h\nSMTP_PORT=465\nEMAIL_FROM=a@b.c\nEMAIL_TO=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="EMAIL_TO, EMAIL_PASSWORD"):
        load_email_settings(env)
    env.write_text(
        "SMTP_HOST=h\nSMTP_PORT=465\nEMAIL_FROM=a@b.c\nEMAIL_TO=a@b.c\nEMAIL_PASSWORD='ab cd'\n",
        encoding="utf-8",
    )
    settings = load_email_settings(env)
    assert settings.password == "ab cd"
    assert "ab cd" not in repr(settings)
