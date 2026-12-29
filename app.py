"""Milestone 5: a chat page for asking the manual questions.

Run with: .venv\\Scripts\\streamlit run app.py

Streamlit runs this whole file again after every message or click. Anything that must
survive a rerun lives in the cache (Chroma) or in session state (the chat so far).
"""

import time

import streamlit as st

from car_manual.answer import Answer, answer_question, with_pages
from car_manual.config import DATA_DIR, load_config
from car_manual.db import log_question
from car_manual.llm import LocalLLM, OllamaError
from car_manual.manual_info import load_manual_info
from car_manual.prepare import collection_name
from car_manual.store import open_collection


@st.cache_resource  # restart the app after preparing a manual again
def get_collection(name: str):
    return open_collection(DATA_DIR / "chroma", name)


def show_answer(answer: Answer, seconds: float) -> None:
    if answer.declined:
        st.info(answer.text)
        st.caption(f"Declined: {answer.declined} · {seconds:.1f} s")
        return
    st.markdown(with_pages(answer).replace("$", r"\$"))  # $ would start a formula
    st.caption(f"{seconds:.1f} s · Check important figures against the source below.")
    with st.expander(f"Source passages ({len(answer.cited)})"):
        for number in answer.cited:
            passage = answer.passages[number - 1]
            st.markdown(f"**{passage.pages}** · {passage.section}")
            st.caption(f"Similarity score {passage.score:.3f}")
            st.text(passage.text)  # plain text, so *1 and [2.2] show exactly as printed


st.set_page_config(page_title="Car manual assistant", page_icon="🚗")
st.title("Car manual assistant")

config = load_config()
sample = st.sidebar.radio("Manual", ["My manual", "Sample manual"]) == "Sample manual"
name = collection_name(config, sample)
try:
    info = load_manual_info(sample)
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

st.caption(f"Covers only: {info.covers}")
st.sidebar.caption(
    "Each question is answered on its own, so include the details every time, "
    "such as the engine size."
)

# One chat per manual, so answers about two cars never sit side by side.
history = st.session_state.setdefault(f"chat-{name}", [])
if st.sidebar.button("Clear chat"):
    history.clear()

for past in history:
    st.chat_message("user").text(past["question"])
    with st.chat_message("assistant"):
        show_answer(past["answer"], past["seconds"])

if question := (st.chat_input("Ask about your car", max_chars=500) or "").strip():
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        started = time.perf_counter()
        try:
            with st.spinner("Reading the manual..."):
                answer = answer_question(
                    question, get_collection(name), LocalLLM(config), config, info
                )
        except (ValueError, OllamaError) as error:
            st.error(str(error))
            st.stop()
        seconds = time.perf_counter() - started
        show_answer(answer, seconds)
    history.append({"question": question, "answer": answer, "seconds": seconds})
    log_question(
        DATA_DIR / "car_manual.db",
        manual=name,
        question=question,
        answer=with_pages(answer),
        declined=answer.declined,
        best_score=answer.best_score,
        seconds=seconds,
    )
