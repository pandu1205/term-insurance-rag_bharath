# Mission 5 - RAG and Knowledge Agents

A language model knows nothing about your documents. Ask it about your company
handbook and it will either refuse, or invent a policy that sounds entirely
reasonable. The second one is the dangerous one.

RAG fixes this. You search your own documents for the relevant passage, paste
it into the prompt, and ask the model to answer from that. Three steps:

**Retrieve** the right text, **Augment** the prompt with it, **Generate** the answer.

By the end of this mission you will have built that by hand, then as a pipeline,
then over a real PDF with a web screen on top.

## Setup (do once)

```powershell
uv sync
```

Then open `.env` and put your two keys in it:

```text
DEEPSEEK_API_KEY=your_deepseek_key
OPENAI_API_KEY=your_openai_key
```

Both are needed. DeepSeek answers the questions. OpenAI turns text into numbers
so it can be searched by meaning, and DeepSeek does not offer that. If DeepSeek
is unreachable, the labs fall back to OpenAI for the answers on their own.

## Run the setup check FIRST

```powershell
uv run 00_setup_check.py
```

It checks Python, the packages, both keys, the PDF, and makes one real chat call
and one real embedding call. Do not start the labs until it prints ALL GOOD.

## The lessons (run in order)

| File | The one idea it teaches |
|---|---|
| `01_read_a_document.py` | Get text off the disk into a Document, with its source recorded. |
| `02_the_chunking_problem.py` | Split a long document into chunks, and why the overlap matters. |
| `03_what_is_an_embedding.py` | Turn a sentence into numbers that stand for its meaning. |
| `04_manual_search.py` | Search by meaning, written out by hand in a loop. |
| `05_introducing_faiss.py` | The same search in a vector database, built for scale. |
| `06_the_hallucination_problem.py` | Ask about a document it has never seen. Watch what happens. |
| `07_manual_context_injection.py` | RAG by hand: retrieve, paste into the prompt, ask. |
| `08_the_retriever_abstraction.py` | One standard way to ask for documents, whatever the database. |
| `09_lcel_rag_pipeline.py` | The same RAG as a single chain. |
| `10_legal_agent_project.py` | Project: a contract assistant that refuses when it should. |
| `11_hr_policy_chatbot_project.py` | Project: a chat over a real PDF, citing page numbers. |

## Run the capstone

```powershell
uv run 12_hr_policy_gradio_chatbot.py
```

The same assistant behind a browser screen, on port 7871. Notice that the RAG
chain did not change at all: it does not care whether it is called from a
terminal or a web page.

## Setup troubleshooting

**`uv` is not recognised.** Install it, then reopen the terminal: `pip install uv`

**`No pyproject.toml found`.** You are in the wrong folder. Open the folder that
holds these lab files and run `uv sync` there.

**Nothing works and the keys look fine.** Check that `.env` is in *this* folder,
next to the lab files. A `.env` one folder up will not be found.

**`missing_scope` in an OpenAI error.** Your key is a restricted key. Create a
new one with All permissions.

**`insufficient_quota` or 429.** That account is out of credit. Nothing to do
with your code.

**Labs 11 and 12 take a while to start.** They read a 35-page PDF and embed
every chunk. That happens once, at startup.

## What learners build

- A search that finds the right passage by meaning, with no keywords in common.
- The same search on a vector database instead of a Python loop.
- RAG written out by hand, so the acronym stops being mysterious.
- The same thing as a single chain you can reuse for any document.
- A contract assistant that answers three questions and correctly refuses a fourth.
- A chatbot over a real PDF that cites the page it answered from.
