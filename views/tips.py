"""Milestone 7: the daily tip page. Set the car profile, then draft and review tips.

This page never sends email. Only car_manual/daily_tip.py does, and only approved tips.
"""

import streamlit as st

from car_manual.config import DATA_DIR, load_config
from car_manual.daily_tip import make_email, next_tip
from car_manual.db import Profile, decide_tip, get_tips, load_profile, save_profile
from car_manual.llm import LocalLLM, OllamaError
from car_manual.manual_info import load_manual_info
from car_manual.prepare import collection_name
from car_manual.store import open_collection
from car_manual.tips import draft_tips

DB = DATA_DIR / "car_manual.db"


def show_tip(tip, *decisions: tuple[str, str]) -> None:
    """Show one tip with its source, and a button for each (label, new status)."""
    with st.container(border=True):
        st.markdown(tip["text"].replace("$", r"\$"))
        st.caption(f"{tip['pages']} · {tip['section']}")
        with st.expander("Source passage", expanded=tip["status"] == "draft"):
            st.text(tip["passage"])
        for column, (label, status) in zip(st.columns(4), decisions):
            column.button(
                label,
                key=f"{status}-{tip['id']}",
                on_click=decide_tip,
                args=(DB, tip["id"], status),
            )


st.title("Daily tip")
config = load_config()
name = collection_name(config, sample=False)
try:
    info = load_manual_info()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

saved = load_profile(DB)
profile = saved or Profile()
with st.expander("Car profile", expanded=saved is None):
    st.caption(f"Saved only on this computer. The manual covers: {info.covers}")
    with st.form("profile"):
        car = st.text_input("What should the email call your car?", profile.name, max_chars=40)
        different = st.checkbox(
            "My car is a different version from the manual (for example, a hybrid)",
            profile.different_version,
            help="Leaves out tips about the engine, fuel, battery, towing and printed figures.",
        )
        winters = st.checkbox("I drive in snow or freezing weather", profile.snowy_winters)
        children = st.checkbox("I carry children", profile.carries_children)
        if st.form_submit_button("Save profile"):
            save_profile(DB, Profile(car.strip() or "My car", different, winters, children))
            st.rerun()
if saved is None:
    st.info("Save your car profile first. It decides which tips suit your car.")
    st.stop()

drafts = get_tips(DB, name, "draft")
approved = get_tips(DB, name, "approved")
sent = get_tips(DB, name, "sent")
for column, (label, tips) in zip(
    st.columns(3), [("To review", drafts), ("Approved", approved), ("Sent", sent)]
):
    column.metric(label, len(tips))

if st.button(f"Draft up to {config.drafts_per_batch} tips", disabled=bool(drafts)):
    bar = st.progress(0.0, "Writing tips. This takes a minute or two...")
    try:
        count = draft_tips(
            open_collection(DATA_DIR / "chroma", name),
            LocalLLM(config),
            config,
            profile,
            DB,
            name,
            on_progress=lambda done, total: bar.progress(done / total, f"{done} of {total} tips"),
        )
    except OllamaError as error:
        st.error(str(error))
        st.stop()
    if count:
        st.rerun()
    bar.empty()
    st.warning("No new tips found. Has the manual been prepared?")
if drafts:
    st.caption("Review the tips below before drafting more.")

review, ready, history = st.tabs(["Review", "Approved", "Sent"])
with review:
    for tip in drafts:
        show_tip(tip, ("Approve", "approved"), ("Reject", "rejected"))
with ready:
    if upcoming := next_tip(DB, name, profile):
        email = make_email(upcoming, profile, info.covers)
        st.markdown("**Next email**")
        st.code(f"Subject: {email['Subject']}\n\n{email.get_content()}", language=None, wrap_lines=True)
    for tip in approved:
        show_tip(tip, ("Remove", "rejected"))
with history:
    for tip in sent:
        show_tip(tip)
