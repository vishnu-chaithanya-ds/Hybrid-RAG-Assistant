# Hybrid RAG Assistant: Invest Telangana Global Summit 2026

Ask questions about the *Invest Telangana Global Summit 2026 Report* (PDF). Answers come only from the report, with source pages shown.

## How it works
| Stage | Implementation |
|---|---|
| Ingestion | `PyPDFLoader` -> fixed chunking (`CharacterTextSplitter`, 800 chars, 150 overlap) -> Gemini embeddings -> FAISS. Chunks also saved as JSON for BM25. |
| Retrieval | `EnsembleRetriever` = BM25 (0.4) + FAISS (0.6) |
| Generation | LCEL chain: `prompt | ChatGoogleGenerativeAI | StrOutputParser` |
| UI | Streamlit: build index, ask, view sources |

## Structure
```
app.py            Streamlit UI
main.py           CLI (ingest / ask)
rag/config.py     settings, API key from env
rag/ingestion.py  load, chunk, embed, index, integrity check
rag/retrieval.py  hybrid retriever
rag/rag_chain.py  validation, prompt, chain
rag/exceptions.py custom errors
tests/            offline tests
```

## Setup
1. Free key: https://aistudio.google.com/apikey
2. `pip install -r requirements.txt`
3. `cp .env.example .env` and set `GOOGLE_API_KEY`
4. Download the PDF from https://github.com/list-tuple/Dec2026_Internship into `data/` (update `pdf_path` in `rag/config.py` if the name differs)
5. Build index: `python main.py ingest` (or use the sidebar button)
6. Run: `streamlit run app.py`

CLI: `python main.py ask "Which sectors signed MoUs?"`

## Security and error handling
- API key only from environment; `.env` is git-ignored.
- Questions are stripped of control characters and limited to 500 chars.
- Prompt tells the model to ignore instructions inside the context or question.
- FAISS uses a pickle file, so SHA-256 hashes are saved at build time and verified before loading.
- Source metadata stores only the file name, not local paths.
- Custom exceptions give clean UI messages; details go to logs. Embedding calls retry with backoff for free-tier limits.

## Tests
`pip install -r requirements-dev.txt && pytest`

## Troubleshooting
- `404 model not found`: set `LLM_MODEL` / `EMBEDDING_MODEL` in `.env` to a current Gemini model.
- `429`: free-tier quota; wait a minute.
