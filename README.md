# 📚 PDF Knowledge Assistant

Chat with your PDFs. Upload documents, ask questions, and get answers with **page-level citations**. It uses RAG with **ChromaDB** and tool calling, and runs fully locally with Ollama, so it needs **no API keys**.

![Demo](demo.gif)

## Features

- **PDF ingestion**: extracts text page by page, splits it into overlapping chunks, and stores embeddings in ChromaDB
- **Persistent vector database**: ChromaDB `PersistentClient` keeps the index on disk, and re-uploading a file replaces its old chunks instead of duplicating them
- **Page-level citations**: every answer cites its source like `(policy.pdf, page 3)`
- **Metadata filtering**: search inside one specific file when the user names it
- **Agent with tool calling**: `search_documents` and `list_documents` tools, a capped agent loop, and chat memory
- **Relevance guardrail**: a similarity threshold and a strict system prompt, so the agent says "I could not find it" instead of making things up
- **Hinglish / Hindi support**: queries are rewritten to English before retrieval, because the embedding model works best in English
- **Streamlit chat UI** with PDF upload and a visible log of tool calls
- **Evaluation scripts** for retrieval hit rate and out-of-scope rejection

## How it works

```mermaid
flowchart TD
    subgraph Ingestion
    A[PDF files] --> B[pypdf: text per page]
    B --> C[Chunks: 800 chars, 150 overlap]
    C --> D[nomic-embed-text embeddings]
    D --> E[(ChromaDB<br/>text + vector + source + page)]
    end
    subgraph Query
    Q[User question] --> R[Rewrite to English]
    R --> S[Embed query]
    S --> E
    E --> T[Top 4 chunks above MIN_SCORE]
    T --> L[Llama 3.2 via Ollama]
    L --> Z[Answer with citations]
    end
```

1. **Ingest**: each page is chunked separately, so every chunk keeps its `source` and `page` metadata.
2. **Retrieve**: the question is embedded and ChromaDB returns the most similar chunks by cosine similarity. Chunks scoring below `MIN_SCORE` are dropped.
3. **Generate**: the agent passes the retrieved chunks to the model as a tool result, and the model answers only from them and cites `(file, page)`.
4. The agent loop is capped at 5 steps, with a fallback answer if the limit is reached.

## Tech stack

Python, ChromaDB, Ollama (`llama3.2:3b`, `nomic-embed-text`), OpenAI-compatible SDK, pypdf, Streamlit

## Project structure

```
pdf-knowledge-assistant/
├── agent.py            # system prompt, tools, agent loop
├── app.py              # Streamlit chat UI and PDF upload
├── db.py               # ChromaDB collection and embedding function
├── ingest.py           # PDF -> chunks -> embeddings -> ChromaDB
├── retrieve.py         # similarity search with threshold and filters
├── eval.py             # retrieval hit rate and negative tests
├── threshold_check.py  # score distribution for choosing MIN_SCORE
├── sample_data/        # sample PDFs for trying the app
└── requirements.txt
```

## Setup

1. Install [Ollama](https://ollama.com) and pull the models:
   ```bash
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
2. Clone the repo and install dependencies:
   ```bash
   git clone https://github.com/rkwebproject/pdf-knowledge-assistant.git
   cd pdf-knowledge-assistant
   python -m venv venv
   venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Index some PDFs (sample PDFs are included):
   ```bash
   python ingest.py sample_data/sample_company_policy.pdf sample_data/sample_resume_rahul.pdf
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```
   Or chat in the terminal with `python agent.py`.

In the app you can also upload your own PDFs from the sidebar. Click **Index karo** after uploading.

## Example questions

| Question | Expected behavior |
|---|---|
| "How many paid leaves do employees get?" | Answers from the leave policy and cites `sample_company_policy.pdf, page 1` |
| "What is the health insurance cover?" | Cites `sample_company_policy.pdf, page 3` |
| "What are Rahul's achievements?" | Cites `sample_resume_rahul.pdf, page 2` |
| "Notice period kitna hota hai?" | Hinglish query is rewritten to English, then answered with a citation |
| "What is the price of Bitcoin?" | Says it could not find this in the documents |

## Design decisions

- **ChromaDB instead of a hand-written NumPy index.** My earlier project ([customer-support-agent](https://github.com/rkwebproject/customer-support-agent)) used NumPy and a JSON file to learn the mechanics. Here I needed persistent storage, metadata filtering and incremental re-indexing, which ChromaDB provides.
- **Page-wise chunking with overlap.** Chunks never cross pages, so every citation points to a real page. The overlap keeps sentences from being cut off between chunks.
- **Cosine similarity.** The collection is created with `hnsw:space = cosine`, and the code converts distance to a score with `1 - distance`.
- **Document and query prefixes.** `nomic-embed-text` expects `search_document:` and `search_query:` prefixes, so `db.py` adds them.
- **Threshold chosen from data, not guessed.** See Evaluation below.

## Evaluation

`eval.py` checks whether the correct page appears in the top 3 retrieved chunks, and whether out-of-scope questions return nothing.

**Choosing `MIN_SCORE`.** I measured the top similarity score of known-good and known-bad questions on the sample PDFs:

| Group | Top scores | Range |
|---|---|---|
| English in-scope questions (6) | 0.697, 0.726, 0.721, 0.673, 0.849, 0.679 | min 0.673 |
| Out-of-scope questions (4) | 0.551, 0.544, 0.581, 0.503 | max 0.581 |
| Hinglish in-scope questions (2) | 0.592, 0.546 | overlaps with out-of-scope |

`nomic-embed-text` scores are compressed, so my first threshold of 0.4 let every out-of-scope question through. I set `MIN_SCORE = 0.63`, which separates the English groups. The Hinglish questions scored too low, so I added a query rewrite step that translates the question to English before searching.

| Setup | Retrieval hit rate (top 3) | Out-of-scope rejected |
|---|---|---|
| `MIN_SCORE` 0.4, no query rewrite | [x/8] | 0/4 |
| `MIN_SCORE` 0.63, no query rewrite | [x/8] | [x/4] |
| `MIN_SCORE` 0.63 + query rewrite | [x/8] | [x/4] |

*Fill in the bracketed values from your own `eval.py` runs.* The test set is small, so treat these numbers as indicative rather than conclusive.

## What I learned

- **Log tool errors.** A one-letter typo (`query_embedding` instead of `query_embeddings`) made the search tool crash. The error was passed to the model, which turned it into "I could not find any information", so it looked like a retrieval problem. Printing tool errors and testing each layer separately (embedding, retrieval, tool, agent) found it quickly.
- **Measure thresholds.** Similarity scores depend on the embedding model, and a threshold from a tutorial may do nothing for your data.
- **Embedding models have language limits.** Retrieval quality dropped for Hinglish, which led to the query rewrite step.

## Limitations

- Scanned PDFs are not supported because there is no OCR. Image-only pages produce no text.
- Tables and images inside PDFs are not parsed.
- The 3B model sometimes skips a tool call or forgets the citation format.
- Chunking is character-based, not semantic.
- The query rewrite adds one extra model call, which slows each answer on CPU.
- The evaluation set is small.

## Future improvements

- Hybrid search (vector + keyword) and a reranker[README.md](..%2Fresearch-agent%2FREADME.md)
- A multilingual embedding model for Hindi and Hinglish
- OCR for scanned PDFs
- LLM-based answer evaluation instead of keyword checks
- Streaming responses in the UI

## Privacy note

Your own PDFs go in the `data/` folder, which is listed in `.gitignore`, so they are never pushed to GitHub. Only the files in `sample_data/` are public.

## Author

Rahul Kumar · https://www.linkedin.com/in/rahul-kumar-9364a53b/ · rahulislucky007@gmail.com
