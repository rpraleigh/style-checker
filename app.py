import streamlit as st

from src.chunker import chunk_text
from src.document_parser import parse_document
from src.ollama_client import check_ollama_connection, list_models
from src.rag_pipeline import run_analysis
from src.vector_store import clear_collection, init_vector_store, ingest_chunks

st.set_page_config(page_title="Style Checker", layout="wide")
st.title("Technical Writing Style Checker")
st.caption(
    "Analyze documents against your own style guides using a local LLM via Ollama."
)

# --- Session state initialization ---
defaults: dict = {
    "selected_model": None,
    "step1_complete": False,
    "style_guide_files_processed": [],
    "step2_complete": False,
    "analysis_result": None,
    "retrieved_chunks": [],
    "step3_complete": False,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# --- Sidebar ---
with st.sidebar:
    st.subheader("Session Status")
    model_display = st.session_state.selected_model or "Not selected"
    st.write(f"**Model:** {model_display}")

    guides = st.session_state.style_guide_files_processed
    if guides:
        st.write(f"**Style guides loaded:** {len(guides)}")
        for name in guides:
            st.write(f"  - {name}")
    else:
        st.write("**Style guides:** None loaded")

    st.divider()
    if st.button("Reset Everything", type="secondary"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ──────────────────────────────────────────────
# STEP 1: Select LLM Model
# ──────────────────────────────────────────────
step1_label = "Step 1: Select LLM Model"
if st.session_state.step1_complete:
    step1_label += f"  ✓ ({st.session_state.selected_model})"

with st.expander(step1_label, expanded=not st.session_state.step1_complete):
    if not check_ollama_connection():
        st.error(
            "Ollama is not reachable at http://localhost:11434. "
            "Start it with `ollama serve` or ensure it is running."
        )
        st.stop()

    models = list_models()
    if not models:
        st.warning(
            "No models found. Pull one first, e.g.: `ollama pull llama3.2`"
        )
        st.stop()

    chosen = st.selectbox("Available Ollama models", models, key="model_selectbox")

    if st.button("Confirm Model", key="confirm_model"):
        st.session_state.selected_model = chosen
        st.session_state.step1_complete = True
        # Reset downstream steps when model changes
        st.session_state.step2_complete = False
        st.session_state.step3_complete = False
        st.session_state.style_guide_files_processed = []
        st.session_state.analysis_result = None
        st.session_state.retrieved_chunks = []
        st.rerun()

# ──────────────────────────────────────────────
# STEP 2: Upload Style Guide Documents
# ──────────────────────────────────────────────
if st.session_state.step1_complete:
    step2_label = "Step 2: Upload Style Guide Documents"
    if st.session_state.step2_complete:
        guide_names = ", ".join(st.session_state.style_guide_files_processed)
        step2_label += f"  ✓ ({guide_names})"

    with st.expander(step2_label, expanded=not st.session_state.step2_complete):
        st.write(
            "Upload one or more documents that define your style rules. "
            "These will be stored in a local vector database and used as the "
            "sole reference for analysis."
        )
        uploaded_guides = st.file_uploader(
            "Style guide files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="style_guide_uploader",
        )

        if uploaded_guides and st.button("Process Style Guides", key="process_guides"):
            with st.spinner("Embedding style guide chunks with nomic-embed-text…"):
                vs = init_vector_store()
                clear_collection(vs)

                all_chunks: list[dict] = []
                progress_bar = st.progress(0)
                for idx, f in enumerate(uploaded_guides):
                    text = parse_document(f)
                    chunks = chunk_text(text, source_filename=f.name)
                    all_chunks.extend(chunks)
                    progress_bar.progress((idx + 1) / len(uploaded_guides))

                ingest_chunks(vs, all_chunks)

            st.session_state.style_guide_files_processed = [f.name for f in uploaded_guides]
            st.session_state.step2_complete = True
            # Reset step 3 when guides change
            st.session_state.step3_complete = False
            st.session_state.analysis_result = None
            st.session_state.retrieved_chunks = []

            st.success(
                f"Processed {len(all_chunks)} chunks from "
                f"{len(uploaded_guides)} file(s) and stored in the vector database."
            )
            st.rerun()

# ──────────────────────────────────────────────
# STEP 3: Analyze a Document
# ──────────────────────────────────────────────
if st.session_state.step2_complete:
    with st.expander("Step 3: Analyze Document", expanded=True):
        st.write(
            "Upload the document you want to check. "
            "It will be evaluated **strictly** against your uploaded style guides only."
        )
        doc_to_check = st.file_uploader(
            "Document to analyze",
            type=["pdf", "docx", "txt"],
            key="doc_uploader",
        )

        if doc_to_check and st.button("Run Style Check", key="run_check", type="primary"):
            with st.spinner(
                f"Retrieving relevant style rules and running analysis with "
                f"{st.session_state.selected_model}…"
            ):
                vs = init_vector_store()
                doc_text = parse_document(doc_to_check)

                result, chunks = run_analysis(
                    model=st.session_state.selected_model,
                    vector_store=vs,
                    document_text=doc_text,
                )

            st.session_state.analysis_result = result
            st.session_state.retrieved_chunks = chunks
            st.session_state.step3_complete = True
            st.rerun()

        if st.session_state.step3_complete and st.session_state.analysis_result:
            st.divider()
            st.subheader("Analysis Result")
            st.markdown(st.session_state.analysis_result)

            st.divider()
            st.subheader("Style Guide Chunks Retrieved (RAG Transparency)")
            st.caption(
                f"{len(st.session_state.retrieved_chunks)} chunks retrieved from the "
                "vector store and used as context for this analysis."
            )
            for i, chunk in enumerate(st.session_state.retrieved_chunks):
                similarity = 1 - chunk["distance"]
                label = (
                    f"Chunk {i + 1} — {chunk['source']} "
                    f"(similarity: {similarity:.2f})"
                )
                with st.expander(label):
                    st.text(chunk["text"])
