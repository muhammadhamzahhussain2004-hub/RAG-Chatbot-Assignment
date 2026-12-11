# DocuMind — Professional RAG Chatbot

A Streamlit-based Retrieval-Augmented Generation (RAG) application that answers questions using uploaded PDF and TXT documents.

## Assignment requirements covered

1. **Document upload:** PDF and TXT; supports multiple files.
2. **Text extraction:** `pypdf` for text-based PDFs and UTF-8/Latin-1 TXT decoding.
3. **Chunking:** LangChain `RecursiveCharacterTextSplitter`.
4. **Embeddings:** Sentence Transformers `all-MiniLM-L6-v2`.
5. **Vector database:** FAISS similarity index.
6. **Semantic search:** cosine-style similarity using normalized vectors and FAISS inner product.
7. **LLM integration:** Groq Chat Completions API, with retrieved passages included as context.
8. **Chatbot interface:** Streamlit chat interface with document selection and source passages.

Additional features: dashboard, multiple document upload, document management/removal, retrieval settings, source filenames and PDF page references, and a grounding instruction for questions not answered by the uploaded documents.

## 1. Requirements

- Python 3.10 or newer (Python 3.11 recommended)
- A Groq API key
- Internet access on first run to download the embedding model and call Groq

## 2. Install and run locally

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `your_groq_api_key_here` with your actual Groq API key.

Then run:

```powershell
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
cp .env.example .env
```

Add your Groq API key to `.env`, then:

```bash
streamlit run app.py
```

The application opens at the local URL shown in the terminal, usually `http://localhost:8501`.

## 3. Groq API key

Create/manage your key from the Groq developer console. Do not commit the key to GitHub.

For Streamlit Community Cloud:
1. Push the project to GitHub.
2. Create a new app in Streamlit Community Cloud.
3. Select this repository and `app.py`.
4. Open **App settings → Secrets**.
5. Add:

```toml
GROQ_API_KEY = "your_real_key"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

6. Deploy the app.

If the default model is unavailable for your Groq account, set `GROQ_MODEL` to a currently supported chat model in your Groq console.

## 4. How to use

1. Open **Dashboard**.
2. Upload one or more PDF/TXT documents.
3. Select **Process and index documents**.
4. Wait for the indexing success message.
5. Open **AI Chat**.
6. Select **All documents** or a specific document.
7. Ask a question based on the uploaded content.
8. Expand **View sources** to inspect retrieved passages and PDF page references.

## 5. Important limitations

- Scanned/image-only PDFs are not OCR processed in this version. The PDF must contain extractable text.
- The FAISS index and document metadata are held in the active Streamlit session's memory. They are not a durable shared database and may reset when the session/app restarts. This is suitable for a demonstration/assignment deployment; persistent multi-user use needs durable storage and user isolation.
- The embedding model is downloaded on first run and may take time or memory on a small hosting instance.
- Groq usage is subject to your account's model availability, rate limits, and quotas.
- PDF page references are based on the PDF's page order.
- This starter project does not provide login, multi-user access control, OCR, or permanent chat-history storage.

## 6. Project structure

```text
Professional_RAG_Chatbot/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── .streamlit/
│   └── config.toml
└── src/
    ├── __init__.py
    ├── config.py
    ├── document_loader.py
    ├── chunking.py
    ├── embeddings.py
    ├── vector_store.py
    └── rag_chain.py
```

## 7. Suggested assignment screenshots

Capture these after testing:
1. Dashboard before upload.
2. PDF/TXT upload and successful indexing.
3. My Documents showing indexed files and chunk counts.
4. AI Chat with a question and answer.
5. Expanded source passages showing source filename/page.
6. Knowledge Base showing indexed document/vector counts.

## 8. Troubleshooting

- **`GROQ_API_KEY` missing:** check `.env` locally or Streamlit Cloud Secrets.
- **Model not found/decommissioned:** update `GROQ_MODEL` to a model currently available to your Groq account.
- **FAISS install error on Windows:** use Python 3.11 64-bit in a virtual environment; if needed, install in WSL or deploy on Streamlit Cloud.
- **PDF has no text:** it may be scanned. OCR is not included; use a text-based PDF or OCR it before upload.
- **First launch is slow:** Sentence Transformers downloads the embedding model once and caches it.
