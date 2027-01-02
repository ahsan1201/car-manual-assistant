# Car manual assistant

Ask your car's owner's manual a question and get an answer with page numbers, or a clear
"I could not find this". It runs entirely on your own laptop: no paid APIs, no cloud, $0.

This is a retrieval-augmented generation (RAG) project written in plain Python, without
LangChain or LlamaIndex, so every step is visible in the code.

- **Ask the manual:** a chat page that cites pages and shows the passages it used.
- **Daily tip:** a local LLM drafts tips from the manual, a person approves each one, and one
  approved tip a day can be emailed. Nothing is emailed without approval.

![Demo: a flat tire question answered with page numbers and its source, then a sunroof question declined](docs/demo.gif)

*Recorded with the invented sample manual. Typing and waiting are sped up; the times under each
answer are real.*

## How it works

```mermaid
flowchart TB
    subgraph prepare["1. Prepare the manual (once)"]
        pdf[Manual PDF] --> extract[Extract text, drop headers and footers]
        extract --> chunk[Split by heading, about 400 tokens]
        chunk --> embed1[nomic-embed-text: chunk to vector]
        embed1 --> chroma[(Chroma: vector, text, page, section)]
    end
    subgraph ask["2. Ask a question (every time)"]
        question[Question] --> covered{Covered by this manual?}
        covered -- yes --> embed2[nomic-embed-text: question to vector]
        embed2 --> search[Find the 5 closest chunks]
        search --> score{Best score at least 0.6?}
        score -- yes --> llm[llama3.1:8b answers from those chunks only]
        llm --> cited{Answered, with valid citations?}
        cited -- yes --> answer[Answer with page numbers and sources]
        covered -- no --> decline[Decline]
        score -- no --> decline
        cited -- no --> decline
    end
    chroma --> search
```

| Part | Tool |
|---|---|
| Read the PDF | PyMuPDF |
| Embeddings and LLM | Ollama, with `nomic-embed-text` and `llama3.1:8b` |
| Vector database | Chroma |
| Profile, tips and logs | SQLite |
| Web page | Streamlit |
| Email and schedule | smtplib and Windows Task Scheduler |
| Tests | pytest and GitHub Actions |

## Design choices

- **Chunks follow the manual's headings,** so a warning stays with its steps.
- **Chunk IDs are content hashes.** Preparing the manual again skips unchanged chunks and
  deletes stale ones.
- **Four checks can decline a question:** a topic the manual is known not to cover, a low
  search score, the LLM finding no answer, and missing or invalid citations.
- **Page numbers come from stored data, never from the LLM.** It cites passage numbers, and
  Python swaps in the pages.
- **An email is never sent twice in a day.** The job claims the date in SQLite before sending.
  If a failure is unclear, it skips that day rather than risk a duplicate.

## Results

I wrote 30 questions about a real owner's manual: 25 it answers and 5 it does not. Plain Python
scores them, with no LLM judging another LLM.

| Chunk size | Correct answers | Right page cited | Correctly declined |
|---|---|---|---|
| 400 tokens | 24/25, then 23/25 on a repeat | 24/25 | 5/5 |
| 200 tokens | 23/25 | 24/25 | 5/5 |

That difference is too small to mean anything, so I kept 400.

## Known limits

- **Search can miss the best passage.** For "when is the first oil change due?", the passage
  with the yearly limit ranked 7th, and only the top 5 reach the LLM.
- **The LLM sometimes says what the manual lacks,** although it sees only five passages and is
  told not to.
- **Valid citations do not prove an answer is right.** The sources are shown so you can check.
- **Drafted tips can drop a condition** such as "only if". That is why a person approves them.
- **Text extraction is tuned to one publisher's layout.** Other manuals need different rules.
- **Each question stands alone.** The chat does not remember earlier questions.

## Run it

You need Python 3.11 or later and [Ollama](https://ollama.com). The commands are for Windows
PowerShell. An invented sample manual is included, so you do not need a real one.

```powershell
ollama pull nomic-embed-text
ollama pull llama3.1:8b
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m car_manual.prepare --sample
.venv\Scripts\python -m streamlit run app.py
```

Open http://localhost:8501, choose **Sample manual** in the sidebar, and ask
"What is the tire pressure for the City?"

**To use your own manual,** put the PDF in `data/raw/`, and add `data/raw/manual.toml`
with one line saying what it covers:

```toml
covers = "2020 Example Car, gasoline models"
```

Then run `python -m car_manual.prepare` without `--sample`. Model names, chunk size, top-k and
the score threshold are all in `config.toml`.

**To email tips,** copy `.env.example` to `.env` and fill it in. For a daily schedule, see
`scripts/schedule_daily_tip.ps1`.

## Test it

```powershell
.venv\Scripts\python -m pytest -m "not ollama"
```

GitHub Actions runs these on every push. Without `-m "not ollama"`, pytest also runs the tests
that need the real models. The 30 questions in `evals/` need the original manual, which is
copyrighted and not included.

## Privacy

The manual, its text, the databases, `.env` and the car profile are ignored by Git and stay on
your laptop. Only an approved tip leaves it, by email, if you set that up.

## How it was built

I built this as a learning project with Claude Code as a coding assistant.
