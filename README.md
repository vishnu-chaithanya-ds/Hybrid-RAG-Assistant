# Hybrid RAG Assistant: Invest Telangana Global Summit 2026

A question-answering assistant for the *Invest Telangana Global Summit 2026 Report* (PDF). It answers only from the report and shows the source pages it used.

Built with Python, LangChain, FAISS, BM25, Google Gemini and Streamlit.

## How it works

| Stage | Implementation |
|---|---|
| Ingestion | `PyPDFLoader` loads the PDF, then fixed chunking with `CharacterTextSplitter` (800 characters, 150 overlap), Gemini embeddings and a FAISS index. Chunks are also saved as JSON for BM25. |
| Retrieval | `EnsembleRetriever` combining BM25 keyword search (weight 0.4) and FAISS semantic search (weight 0.6) |
| Generation | LCEL chain: prompt, then `ChatGoogleGenerativeAI`, then `StrOutputParser` |
| UI | Streamlit app to build the index, ask questions and view sources |

Why hybrid? BM25 is good at exact terms such as names and figures. Vector search is good at meaning. Combining them gives better results than either alone.

## Project structure

```
app.py             Streamlit UI
main.py            Command line (ingest / ask)
rag/config.py      Settings, API key from environment
rag/ingestion.py   Load, chunk, embed, index, integrity check
rag/retrieval.py   Hybrid retriever
rag/rag_chain.py   Input validation, prompt, chain
rag/exceptions.py  Custom errors
tests/             Offline unit tests
data/              Put the PDF here
```

## Setup (Windows PowerShell)

1. Get a free Gemini API key: https://aistudio.google.com/apikey
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Create your `.env` file from the template and add your key:
   ```
   copy .env.example .env
   ```
   Then edit `.env`:
   ```
   GOOGLE_API_KEY=your-real-key
   LLM_MODEL=gemini-3.5-flash-lite
   ```
4. Download the report PDF from https://github.com/list-tuple/Dec2026_Internship and place it in the `data/` folder. If the filename differs, update `pdf_path` in `rag/config.py`.
5. Build the index:
   ```
   python main.py ingest
   ```
   (or use the **Build / Rebuild index** button in the app sidebar)
6. Run the app:
   ```
   streamlit run app.py
   ```

On macOS/Linux use `cp .env.example .env` for step 3.

## Command line

```
python main.py ask "Which sectors signed MoUs?"
```

## Example questions

- What was the total investment announced at the summit?
- Which sectors attracted the most MoUs?
- What are the key highlights of the report?

## Security and error handling

- The API key is read from environment variables only. `.env` is git-ignored and never uploaded.
- Questions have control characters removed and are limited to 500 characters.
- The prompt tells the model to ignore instructions found inside the context or question.
- FAISS stores a pickle file, so SHA-256 hashes are saved when the index is built and verified before it is loaded.
- Source metadata keeps only the file name, not local paths.
- Custom exceptions show clean messages in the UI while details go to logs. Embedding calls retry with backoff for free-tier rate limits.

## Tests

```
pip install -r requirements-dev.txt
pytest
```

## Troubleshooting

- **404 model not found:** model names change. Set `LLM_MODEL` (and, if needed, `EMBEDDING_MODEL`) in `.env` to a current Gemini model.
- **429 / quota error:** free-tier limit reached. Wait a minute and try again.
- **Index not found:** run `python main.py ingest` first.

## Author

Vishnu Chaithanya
