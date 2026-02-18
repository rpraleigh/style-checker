# Technical Writing Style Checker

A proof-of-concept application that uses a local LLM and retrieval-augmented generation (RAG) to analyze documents against custom style guides. Built for technical writers who want to explore how AI can enforce house style rules consistently and transparently.

---

## What It Does

The app walks you through three steps:

1. **Choose a model** — Select any LLM you have installed locally via [Ollama](https://ollama.com).
2. **Upload your style guides** — Provide one or more documents (PDF, DOCX, or TXT) that contain your style rules. The app chunks and embeds them into a local vector database.
3. **Analyze a document** — Upload the document you want to check. The app retrieves the most relevant style guide excerpts and asks the LLM to evaluate the document *strictly* against those rules — not general writing conventions.

Every analysis shows which style guide chunks were retrieved, so you can see exactly what context the model used.

---

## Key Design Decisions

- **Fully local** — No cloud services or API keys required. The LLM runs via Ollama, embeddings are generated with `nomic-embed-text`, and the vector store is persisted on disk with ChromaDB.
- **Strict RAG enforcement** — The prompt explicitly instructs the model to ignore general writing knowledge and only flag violations that are documented in the uploaded style guides.
- **Transparent retrieval** — After each analysis, the UI shows each retrieved chunk with its source file and similarity score, so you can audit what the model was working from.
- **Persistent vector store** — Style guide embeddings are saved between sessions. You only need to re-upload if your guides change.

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | [Streamlit](https://streamlit.io) |
| LLM | [Ollama](https://ollama.com) (local) |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector store | [ChromaDB](https://www.trychroma.com) (local, persistent) |
| Text splitting | LangChain `RecursiveCharacterTextSplitter` |
| Document parsing | pypdf, pdfplumber, python-docx |

---

## Requirements

- macOS, Linux, or Windows (WSL)
- Python 3.9 or later (tested on 3.11 and 3.13)
- [Ollama](https://ollama.com/download) installed and running

---

## Setup

### 1. Install Ollama and pull models

Download Ollama from [ollama.com/download](https://ollama.com/download), then pull the required models:

```bash
ollama pull nomic-embed-text   # embedding model (required)
ollama pull llama3.2           # or any other chat model
```

### 2. Clone the repo

```bash
git clone https://github.com/rpraleigh/style-checker.git
cd style-checker
```

### 3. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

---

## Usage

### Step 1 — Select a model
The dropdown lists all models you have pulled in Ollama. Choose one and click **Confirm Model**.

### Step 2 — Upload style guides
Upload one or more PDF, DOCX, or TXT files containing your style rules. Click **Process Style Guides**. The app will chunk the documents and embed them into the local vector database. This only needs to be done once per set of guides — the data persists between sessions.

### Step 3 — Analyze a document
Upload the document you want to evaluate. Click **Run Style Check**. The app will:
- Retrieve the most relevant style guide excerpts from the vector store
- Send them along with the document to your selected LLM
- Return a structured analysis with a summary, any violations found (with rule citations), and compliant areas

The retrieved chunks are displayed below the analysis for full transparency.

---

## Project Structure

```
style-checker/
├── app.py                  # Streamlit UI and session state management
├── requirements.txt
├── .streamlit/
│   └── config.toml         # Upload size limit and theme settings
└── src/
    ├── ollama_client.py    # Ollama API: model listing, embeddings, generation
    ├── document_parser.py  # PDF, DOCX, and TXT text extraction
    ├── chunker.py          # Text splitting logic
    ├── vector_store.py     # ChromaDB integration and embedding function
    └── rag_pipeline.py     # Prompt assembly and RAG orchestration
```

---

## Limitations

This is a proof of concept and has a few known constraints:

- **Context window** — Very long documents may exceed the model's context limit. The app currently sends the full document text; chunking the target document for analysis is a potential future improvement.
- **Embedding speed** — Large style guides with many chunks can take a minute to embed on first upload, since each chunk makes a separate request to Ollama.
- **Model quality** — Analysis quality varies by model. Larger, instruction-tuned models (e.g., Mistral, Llama 3.2) tend to follow the strict prompt instructions more reliably than smaller ones.
- **No authentication** — This app is intended for local, single-user use only.

---

## License

MIT
