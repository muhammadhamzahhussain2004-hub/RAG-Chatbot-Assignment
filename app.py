import os
import streamlit as st
from dotenv import load_dotenv

from src.config import (
    APP_TITLE, EMBEDDING_MODEL, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K, MAX_UPLOAD_MB, GROQ_DEFAULT_MODEL
)
from src.document_loader import load_uploaded_file
from src.chunking import split_pages_into_chunks
from src.embeddings import get_embedding_model
from src.vector_store import VectorStore
from src.rag_chain import answer_question

load_dotenv()

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root { --accent: #4F46E5; }
.block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1440px; }
[data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,128,.18); }
.hero {
  padding: 1.35rem 1.5rem; border-radius: 18px;
  background: linear-gradient(120deg, rgba(79,70,229,.13), rgba(14,165,233,.08));
  border: 1px solid rgba(128,128,128,.18); margin-bottom: 1.2rem;
}
.hero h1 { margin: 0 0 .35rem 0; font-size: 1.85rem; letter-spacing: -.03em; }
.hero p { margin: 0; color: var(--text-color); opacity: .78; }
.small-muted { font-size: .85rem; opacity: .72; }
.source-card {
  border: 1px solid rgba(128,128,128,.22); border-radius: 12px;
  padding: .85rem 1rem; margin: .45rem 0;
}
.status-pill { display:inline-block; padding:.2rem .55rem; border-radius:999px;
  background:rgba(22,163,74,.12); color:#16a34a; font-size:.78rem; font-weight:600; }
div[data-testid="stMetric"] { border:1px solid rgba(128,128,128,.18); padding: .8rem; border-radius: 12px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def init_state():
    defaults = {
        "vector_store": VectorStore(),
        "documents": {},
        "messages": [],
        "processed_hashes": set(),
        "top_k": DEFAULT_TOP_K,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "groq_model": os.getenv("GROQ_MODEL", GROQ_DEFAULT_MODEL),
        "last_sources": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

def get_groq_key():
    key = os.getenv("GROQ_API_KEY", "").strip()
    try:
        if not key:
            key = st.secrets.get("GROQ_API_KEY", "").strip()
    except Exception:
        pass
    return key

def hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )

def process_files(uploaded_files):
    if not uploaded_files:
        return
    total_added = 0
    failures = []
    progress = st.progress(0, text="Preparing documents...")
    for i, uploaded in enumerate(uploaded_files):
        try:
            raw = uploaded.getvalue()
            if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
                raise ValueError(f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
            file_hash = __import__("hashlib").sha256(raw).hexdigest()
            if file_hash in st.session_state.processed_hashes:
                st.info(f"{uploaded.name}: already added; skipped.")
                progress.progress((i + 1) / len(uploaded_files), text=f"Checked {uploaded.name}")
                continue

            pages = load_uploaded_file(uploaded.name, raw)
            chunks = split_pages_into_chunks(
                pages,
                chunk_size=st.session_state.chunk_size,
                chunk_overlap=st.session_state.chunk_overlap,
                source_name=uploaded.name,
                source_hash=file_hash,
            )
            if not chunks:
                raise ValueError("No readable text was found in this file.")
            model = get_embedding_model()
            vectors = model.encode(
                [chunk["text"] for chunk in chunks],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            st.session_state.vector_store.add(vectors, chunks)
            st.session_state.processed_hashes.add(file_hash)
            st.session_state.documents[file_hash] = {
                "name": uploaded.name,
                "size": len(raw),
                "chunks": len(chunks),
                "pages": len(pages),
                "type": uploaded.name.rsplit(".", 1)[-1].upper(),
                "status": "Indexed",
            }
            total_added += 1
        except Exception as exc:
            failures.append(f"{uploaded.name}: {exc}")
        progress.progress((i + 1) / len(uploaded_files), text=f"Processed {uploaded.name}")
    progress.empty()
    if total_added:
        st.success(f"Successfully indexed {total_added} document(s). You can now ask questions.")
    for failure in failures:
        st.error(failure)

with st.sidebar:
    st.markdown("## 🧠 DocuMind")
    st.caption("Grounded answers from your own files")
    page = st.radio(
        "WORKSPACE",
        ["Dashboard", "AI Chat", "My Documents", "Knowledge Base", "Settings"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**Knowledge base status**")
    st.metric("Indexed documents", len(st.session_state.documents))
    st.metric("Indexed chunks", st.session_state.vector_store.size)
    if st.session_state.vector_store.size:
        st.markdown('<span class="status-pill">Ready for questions</span>', unsafe_allow_html=True)
    else:
        st.caption("Upload a PDF or TXT file to get started.")
    st.divider()
    st.caption("RAG pipeline · FAISS · Sentence Transformers · Groq")

if page == "Dashboard":
    hero("Your document intelligence workspace", "Upload knowledge, retrieve relevant passages, and ask grounded questions.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents", len(st.session_state.documents))
    col2.metric("Text chunks", st.session_state.vector_store.size)
    col3.metric("Conversations", 1 if st.session_state.messages else 0)
    col4.metric("Retrieval Top-K", st.session_state.top_k)
    st.subheader("Get started")
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        st.markdown("### Add your documents")
        st.write("Upload one or more PDF or TXT files. Text is extracted, split into chunks, embedded, and indexed in FAISS.")
        uploads = st.file_uploader(
            "Choose documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            help=f"PDF and TXT files. Maximum {MAX_UPLOAD_MB} MB per file.",
            key="dashboard_uploader",
        )
        if st.button("Process and index documents", type="primary", disabled=not uploads, use_container_width=True):
            process_files(uploads)
    with right:
        st.markdown("### How it works")
        steps = [
            ("01", "Upload", "Add PDF or TXT documents."),
            ("02", "Prepare", "Extract text and create meaningful chunks."),
            ("03", "Index", "Generate embeddings and store them in FAISS."),
            ("04", "Ask", "Retrieve relevant passages and generate grounded answers."),
        ]
        for n, title, desc in steps:
            st.markdown(f"**{n} · {title}**")
            st.caption(desc)
    st.divider()
    st.subheader("Recent documents")
    if st.session_state.documents:
        for item in list(st.session_state.documents.values())[-5:][::-1]:
            c1, c2, c3 = st.columns([3, 1, 1])
            c1.write(f"📄 **{item['name']}**")
            c2.caption(f"{item['chunks']} chunks")
            c3.markdown('<span class="status-pill">Indexed</span>', unsafe_allow_html=True)
    else:
        st.info("No documents indexed yet. Upload a PDF or TXT document to begin.")

elif page == "AI Chat":
    hero("Ask your documents", "Answers are generated using retrieved passages from your indexed documents.")
    if not st.session_state.documents:
        st.info("Your knowledge base is empty. Go to Dashboard or My Documents to upload a PDF or TXT file.")
    else:
        doc_names = ["All documents"] + [d["name"] for d in st.session_state.documents.values()]
        selected_doc = st.selectbox("Search within", doc_names, help="Choose a specific file or search across all indexed documents.")
        controls = st.columns([1, 1, 4])
        with controls[0]:
            if st.button("＋ New chat"):
                st.session_state.messages = []
                st.session_state.last_sources = []
                st.rerun()
        with controls[1]:
            if st.button("Clear chat"):
                st.session_state.messages = []
                st.session_state.last_sources = []
                st.rerun()

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander(f"Sources ({len(message['sources'])})"):
                        for source in message["sources"]:
                            st.markdown(
                                f"**{source['source']}** · "
                                + (f"Page {source['page']}" if source.get("page") else "Text file")
                            )
                            st.caption(source["text"])

        question = st.chat_input("Ask a question about your uploaded documents...")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                key = get_groq_key()
                if not key:
                    answer = "Groq API key is missing. Add GROQ_API_KEY to your .env file locally or to Streamlit Cloud → App settings → Secrets."
                    st.error(answer)
                    sources = []
                else:
                    with st.spinner("Searching your documents and preparing an answer..."):
                        try:
                            allowed_names = None if selected_doc == "All documents" else [selected_doc]
                            result = answer_question(
                                question=question,
                                vector_store=st.session_state.vector_store,
                                api_key=key,
                                model_name=st.session_state.groq_model,
                                top_k=st.session_state.top_k,
                                allowed_sources=allowed_names,
                            )
                            answer = result["answer"]
                            sources = result["sources"]
                            st.markdown(answer)
                            if sources:
                                with st.expander(f"View sources ({len(sources)})", expanded=False):
                                    for idx, source in enumerate(sources, 1):
                                        page_label = f"Page {source['page']}" if source.get("page") else "TXT"
                                        st.markdown(f"**{idx}. {source['source']} · {page_label}**")
                                        st.caption(source["text"])
                        except Exception as exc:
                            answer = f"Sorry, I couldn't complete the request. Details: {exc}"
                            sources = []
                            st.error(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

elif page == "My Documents":
    hero("My documents", "Manage the files that make up your searchable knowledge base.")
    uploads = st.file_uploader(
        "Upload PDF or TXT documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="documents_uploader",
    )
    if st.button("Upload and index", type="primary", disabled=not uploads):
        process_files(uploads)
    st.divider()
    if not st.session_state.documents:
        st.info("No documents yet.")
    else:
        for file_hash, doc in list(st.session_state.documents.items()):
            with st.container(border=True):
                c1, c2, c3 = st.columns([3, 1, 1])
                c1.markdown(f"**📄 {doc['name']}**")
                c1.caption(f"{doc['type']} · {doc['size'] / 1024:.1f} KB · {doc['pages']} page(s)")
                c2.metric("Chunks", doc["chunks"])
                c3.markdown('<span class="status-pill">Indexed</span>', unsafe_allow_html=True)
                if st.button("Remove from knowledge base", key=f"remove_{file_hash}"):
                    st.session_state.vector_store.remove_source(file_hash)
                    st.session_state.processed_hashes.discard(file_hash)
                    del st.session_state.documents[file_hash]
                    st.success(f"{doc['name']} removed.")
                    st.rerun()

elif page == "Knowledge Base":
    hero("Knowledge base", "Inspect indexing status and understand what the retrieval system has stored.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Indexed documents", len(st.session_state.documents))
    c2.metric("Stored vectors", st.session_state.vector_store.size)
    c3.metric("Embedding model", "MiniLM-L6-v2")
    st.subheader("Indexed files")
    if st.session_state.documents:
        for doc in st.session_state.documents.values():
            st.markdown(f"**{doc['name']}** · {doc['chunks']} chunks · {doc['status']}")
    else:
        st.info("Upload documents to populate the knowledge base.")
    st.caption("Vectors are held in the active Streamlit session. For a persistent multi-user production deployment, connect durable storage and user-level isolation.")

elif page == "Settings":
    hero("RAG settings", "Configure retrieval behavior and review the model setup.")
    st.subheader("Retrieval")
    st.session_state.top_k = st.slider("Number of relevant chunks (Top-K)", 1, 10, int(st.session_state.top_k))
    st.session_state.chunk_size = st.slider("Chunk size (characters)", 300, 1500, int(st.session_state.chunk_size), step=100)
    st.session_state.chunk_overlap = st.slider("Chunk overlap (characters)", 0, 300, int(st.session_state.chunk_overlap), step=25)
    st.caption("Chunk settings apply to newly uploaded documents. Re-upload a document after changing these settings to re-index it.")
    st.subheader("AI provider")
    st.text_input("Groq model", key="groq_model", help="Change this to a model currently available to your Groq account.")
    st.text_input("Groq API key status", value="Configured" if get_groq_key() else "Not configured", disabled=True)
    st.subheader("Pipeline components")
    st.markdown("""
    - **Document parsing:** pypdf for PDF, UTF-8 decoding for TXT
    - **Chunking:** LangChain RecursiveCharacterTextSplitter
    - **Embeddings:** Sentence Transformers `all-MiniLM-L6-v2`
    - **Vector index:** FAISS inner-product similarity over normalized vectors
    - **Generation:** Groq Chat Completions API
    """)
    st.warning("Never paste your API key into source code or commit your .env file to GitHub.")
