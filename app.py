"""Streamlit frontend."""
import streamlit as st

from rag.config import Settings, setup_logging
from rag.exceptions import IndexIntegrityError, RagError
from rag.ingestion import build_index
from rag.rag_chain import RagAssistant

setup_logging()
settings = Settings()

st.set_page_config(page_title="Telangana Summit 2026 Assistant", page_icon="📊")
st.title("📊 Invest Telangana Global Summit 2026")
st.caption("Hybrid RAG (BM25 + FAISS) over the official report, powered by Gemini.")


@st.cache_resource(show_spinner="Loading retriever...")
def get_assistant() -> RagAssistant:
    return RagAssistant(settings)


with st.sidebar:
    st.header("Index")
    if st.button("Build / Rebuild index"):
        with st.spinner("Chunking and embedding the PDF (can take a few minutes)..."):
            try:
                n = build_index(settings)
                get_assistant.clear()
                st.success(f"Indexed {n} chunks.")
            except RagError as err:
                st.error(str(err))
    st.markdown(f"Chunks: **{settings.chunk_size}** chars, overlap **{settings.chunk_overlap}**")
    st.markdown(f"Weights: BM25 **{settings.bm25_weight}** / vector **{settings.vector_weight}**")

with st.form("ask"):
    question = st.text_input(
        "Ask a question about the report",
        max_chars=settings.max_question_length,
        placeholder="e.g. What was the total investment announced?",
    )
    submitted = st.form_submit_button("Ask")

if submitted:
    try:
        assistant = get_assistant()
        with st.spinner("Thinking..."):
            result = assistant.ask(question)
        st.subheader("Answer")
        st.write(result.text)
        if result.sources:
            with st.expander(f"Sources ({len(result.sources)} chunks)"):
                for doc in result.sources:
                    st.markdown(f"**Page {doc.metadata.get('page', '?')}**")
                    st.text(doc.page_content)
    except IndexIntegrityError as err:
        st.warning(f"{err}")
    except RagError as err:
        st.error(str(err))
    except Exception:
        st.error("Something went wrong. Check the terminal logs.")
        raise
