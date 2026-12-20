<div align="center">

# 📊 Hybrid RAG Assistant

### Invest Telangana Global Summit 2026

*Ask questions about the official report and get answers grounded in the source, with page references.*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## ✨ Features

- 📄 **Fixed-size chunking** of the PDF (800 characters, 150 overlap)
- 🔎 **Hybrid retrieval**: BM25 keyword search plus FAISS semantic search
- 🤖 **Grounded answers** from Gemini, using only the retrieved report text
- 📑 **Source pages** shown for every answer
- 🔐 **Secure by design**: no hard-coded keys, input validation, index integrity checks
- 🧱 **Modular code** with custom exceptions and unit tests

## 🧠 Architecture

```mermaid
flowchart LR
    A[📄 PDF Report] --> B[Fixed Chunking]
    B --> C[Gemini Embeddings]
    C --> D[(FAISS Index)]
    B --> E[(BM25 Chunks JSON)]
    Q[❓ User Question] --> F{Hybrid Retriever}
    D --> F
    E --> F
    F --> G[Top Chunks]
    G --> H[Gemini LLM]
    H --> I[✅ Answer + Sources]
```

**Why hybrid?** BM25 is strong at exact terms such as names and figures. Vector search is strong at meaning. Combining them (BM25 0.4, FAISS 0.6) beats either one alone.

## 🛠️ Tech stack

| Layer | Tool |
|---|---|
| Loading | `PyPDFLoader` |
| Chunking | `CharacterTextSplitter` |
| Embeddings | Google Gemini embeddings |
| Vector store | FAISS |
| Keyword search | BM25 (`rank-bm25`) |
| Retriever | LangChain `EnsembleRetriever` |
| Chain | LCEL: prompt, then `ChatGoogleGenerativeAI`, then `StrOutputParser` |
| UI | Streamlit |

## 📁 Project structure

```
├── app.py              # Streamlit UI
├── main.py             # CLI (ingest / ask)
├── rag/
│   ├── config.py       # Settings, API key from environment
│   ├── ingestion.py    # Load, chunk, embed, index, integrity check
│   ├── retrieval.py    # Hybrid retriever
│   ├── rag_chain.py    # Validation, prompt, chain
│   └── exceptions.py   # Custom errors
├── tests/              # Offline unit tests
└── data/               # Put the PDF here
```

## 🚀 Quick start

**1. Get a free Gemini key:** https://aistudio.google.com/apikey

**2. Install**
```bash
pip install -r requirements.txt
```

**3. Add your key**
```bash
copy .env.example .env      # Windows
cp .env.example .env        # macOS / Linux
```
Edit `.env`:
```
GOOGLE_API_KEY=your-real-key
LLM_MODEL=gemini-3.5-flash-lite
```

**4. Add the report** from [Dec2026_Internship](https://github.com/list-tuple/Dec2026_Internship) into the `data/` folder.

**5. Build the index**
```bash
python main.py ingest
```

**6. Run the app**
```bash
streamlit run app.py
```

## 💬 Example questions

- What was the total investment announced at the summit?
- Which sectors attracted the most MoUs?
- What are the key highlights of the report?

Command line:
```bash
python main.py ask "Which sectors signed MoUs?"
```

## 🔐 Security and error handling

| Area | What is done |
|---|---|
| Secrets | API key read from environment only; `.env` is git-ignored |
| Input | Control characters removed, 500-character limit |
| Prompt injection | Model told to ignore instructions inside context or question |
| Index safety | SHA-256 hashes checked before loading FAISS pickle |
| Privacy | Only file names stored, never local paths |
| Errors | Custom exceptions give clean UI messages; details go to logs |
| Rate limits | Embedding calls retry with exponential backoff |

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## 🩺 Troubleshooting

<details>
<summary><b>404 model not found</b></summary>

Model names change. Set `LLM_MODEL` (and, if needed, `EMBEDDING_MODEL`) in `.env` to a current Gemini model.
</details>

<details>
<summary><b>429 / quota error</b></summary>

Free-tier limit reached. Wait a minute and try again.
</details>

<details>
<summary><b>Index not found</b></summary>

Run `python main.py ingest` first, or use the **Build / Rebuild index** button in the app.
</details>

## 👤 Author

**Vishnu Chaithanya** · [GitHub](https://github.com/vishnu-chaithanya-ds)

---

<div align="center">Built for the Invest Telangana Global Summit 2026 internship project ⭐</div>
